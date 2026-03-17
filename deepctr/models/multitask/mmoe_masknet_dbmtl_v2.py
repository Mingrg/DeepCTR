"""
Author:
    Mingrui Gang

Reference:
    [1] Ma J, Zhao Z, Yi X, et al. MMoE, 2018.
    [2] Wang Z, She Q, Zhang J. MaskNet, DLP-KDD 2021.
    [3] EasyRec DBMTL docs: https://easyrec.readthedocs.io/en/latest/models/dbmtl.html
"""

import tensorflow as tf
from tensorflow.python.keras.layers import Dense, Lambda
from tensorflow.python.keras.models import Model

from ...feature_column import build_input_features, input_from_feature_columns
from ...layers.core import PredictionLayer, DNN
from ...layers.normalization import LayerNormalization
from ...layers.utils import combined_dnn_input, reduce_sum, concat_func


def MMOE_MASKNET_DBMTL_V2(dnn_feature_columns, num_experts=3, expert_dnn_hidden_units=(256, 128),
                          tower_dnn_hidden_units=(64,), relation_dnn_hidden_units=(32,),
                          mask_block_num=2, mask_block_hidden_size=256, mask_reduction_ratio=4,
                          gate_dnn_hidden_units=(), l2_reg_embedding=0.00001, l2_reg_dnn=0,
                          seed=1024, dnn_dropout=0, dnn_activation='relu', dnn_use_bn=False,
                          task_types=('binary', 'binary', 'binary'),
                          task_names=('ctr', 'ctcvr', 'ctavr')):
    """MMOE + MaskNet + DBMTL 多任务模型（V2）。"""
    num_tasks = len(task_names)
    if num_tasks <= 1:
        raise ValueError("num_tasks must be greater than 1")
    if len(task_types) != num_tasks:
        raise ValueError("num_tasks must be equal to the length of task_types")
    if num_experts <= 1:
        raise ValueError("num_experts must be greater than 1")
    if mask_block_num <= 0:
        raise ValueError("mask_block_num must be greater than 0")

    for task_type in task_types:
        if task_type != 'binary':
            raise ValueError("task must be binary in MMOE_MASKNET_DBMTL_V2, {} is illegal".format(task_type))

    features = build_input_features(dnn_feature_columns)
    inputs_list = list(features.values())

    sparse_embedding_list, dense_value_list = input_from_feature_columns(features, dnn_feature_columns,
                                                                         l2_reg_embedding, seed)
    dnn_input = combined_dnn_input(sparse_embedding_list, dense_value_list)

    # MaskNet: mask 输入来自原始 embedding 表征（instance-guided mask）。
    def mask_block(mask_source, block_input, block_name):
        input_dim = int(block_input.shape[-1])
        if input_dim is None:
            raise ValueError("the last dimension of block_input must be defined")
        agg_dim = max(input_dim * mask_reduction_ratio, input_dim)

        mask = Dense(agg_dim, activation='relu', name=block_name + '_mask_agg')(mask_source)
        mask = Dense(input_dim, name=block_name + '_mask_proj')(mask)
        masked = Lambda(lambda x: x[0] * x[1], name=block_name + '_mask_mul')([block_input, mask])

        hidden = Dense(mask_block_hidden_size, name=block_name + '_ffn')(masked)
        hidden = LayerNormalization(name=block_name + '_ln')(hidden)
        hidden = Lambda(lambda x: tf.nn.relu(x), name=block_name + '_relu')(hidden)
        return hidden

    mask_source = LayerNormalization(name='masknet_input_ln')(dnn_input)
    masknet_out = mask_block(mask_source, mask_source, 'mask_block_0')
    for i in range(1, mask_block_num):
        masknet_out = mask_block(mask_source, masknet_out, 'mask_block_' + str(i))

    # V2 关键改动：保留原始 emb，拼接 maskout 后再送入 expert。
    expert_input = concat_func([dnn_input, masknet_out], axis=-1)

    # MMOE experts
    expert_outs = []
    for i in range(num_experts):
        expert_network = DNN(expert_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn, seed=seed,
                             name='expert_' + str(i))(expert_input)
        expert_outs.append(expert_network)
    expert_concat = Lambda(lambda x: tf.stack(x, axis=1))(expert_outs)

    # MMOE gates
    mmoe_outs = []
    for i in range(num_tasks):
        gate_input = DNN(gate_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn, seed=seed,
                         name='gate_' + task_names[i])(dnn_input)
        gate_out = Dense(num_experts, use_bias=False, activation='softmax',
                         name='gate_softmax_' + task_names[i])(gate_input)
        gate_out = Lambda(lambda x: tf.expand_dims(x, axis=-1))(gate_out)
        gate_mul_expert = Lambda(lambda x: reduce_sum(x[0] * x[1], axis=1, keep_dims=False),
                                 name='gate_mul_expert_' + task_names[i])([expert_concat, gate_out])
        mmoe_outs.append(gate_mul_expert)

    # 每个任务融合 [tower_output, masknet_out]。
    tower_fused_features = []
    for task_name, mmoe_out in zip(task_names, mmoe_outs):
        tower_output = DNN(tower_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn, seed=seed,
                           name='tower_' + task_name)(mmoe_out)
        fused_feature = concat_func([tower_output, masknet_out])
        tower_fused_features.append(fused_feature)

    # DBMTL relation 层：后置任务依赖前置任务 relation feature。
    relation_features = []
    task_outs = []
    for i, (task_type, task_name, task_fused_feature) in enumerate(zip(task_types, task_names, tower_fused_features)):
        relation_inputs = [task_fused_feature]
        if i > 0:
            relation_inputs.append(relation_features[i - 1])

        relation_input = concat_func(relation_inputs, axis=-1)
        relation_fea = DNN(relation_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn,
                           seed=seed, name='relation_' + task_name)(relation_input)
        relation_features.append(relation_fea)

        output_logit = Dense(1, use_bias=False, name='logits_' + task_name)(relation_fea)
        output = PredictionLayer(task_type, name=task_name)(output_logit)
        task_outs.append(output)

    model = Model(inputs=inputs_list, outputs=task_outs)
    return model
