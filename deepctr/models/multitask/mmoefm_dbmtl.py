"""
Author:
    Mingrui Gang

Reference:
    [1] Ma J, Zhao Z, Yi X, et al. MMoE, 2018.
    [2] Guo H, Tang R, Ye Y, et al. DeepFM, 2017.
"""

from itertools import chain

import tensorflow as tf
from tensorflow.python.keras.layers import Dense, Lambda
from tensorflow.python.keras.models import Model

from ...feature_column import build_input_features, get_linear_logit, DEFAULT_GROUP_NAME, input_from_feature_columns
from ...layers.core import PredictionLayer, DNN
from ...layers.interaction import FM
from ...layers.utils import combined_dnn_input, reduce_sum, concat_func, add_func


def MMOEFM_DBMTL(linear_feature_columns, dnn_feature_columns, fm_group=(DEFAULT_GROUP_NAME,),
                 num_experts=3, expert_dnn_hidden_units=(256, 128), tower_dnn_hidden_units=(64,),
                 relation_dnn_hidden_units=(32,),
                 gate_dnn_hidden_units=(), l2_reg_linear=0.00001, l2_reg_embedding=0.00001, l2_reg_dnn=0,
                 seed=1024, dnn_dropout=0, dnn_activation='relu', dnn_use_bn=False,
                 task_types=('binary', 'binary', 'binary'),
                 task_names=('ctr', 'ctcvr', 'ctavr')):
    """MMOE + FM + DBMTL 风格多任务模型。

    默认三目标级联关系：
    - 第1目标：由本任务塔直接预测
    - 第2目标：concat(第2任务塔特征, 第1目标relation特征) 后预测
    - 第3目标：concat(第3任务塔特征, 第2目标relation特征) 后预测
    """
    if len(task_names) != 3:
        raise ValueError("the length of task_names must be equal to 3")
    if len(task_types) != 3:
        raise ValueError("the length of task_types must be equal to 3")
    if num_experts <= 1:
        raise ValueError("num_experts must be greater than 1")

    for task_type in task_types:
        if task_type != 'binary':
            raise ValueError("task must be binary in MMOEFM_DBMTL, {} is illegal".format(task_type))

    num_tasks = len(task_names)

    # 构建统一输入，供 linear/FM/MMOE 三个分支共享。
    features = build_input_features(linear_feature_columns + dnn_feature_columns)
    inputs_list = list(features.values())

    # FM 一阶项。
    linear_logit = get_linear_logit(features, linear_feature_columns, seed=seed, prefix='linear', l2_reg=l2_reg_linear)

    # FM 二阶交叉项（支持按 fm_group 分组）。
    group_embedding_dict, dense_value_list = input_from_feature_columns(features, dnn_feature_columns, l2_reg_embedding,
                                                                        seed, support_group=True)
    fm_logit = add_func([FM()(concat_func(v, axis=1)) for k, v in group_embedding_dict.items() if k in fm_group])

    # MMOE 的 expert 和 gate 共享同一份 DNN 输入。
    dnn_input = combined_dnn_input(list(chain.from_iterable(group_embedding_dict.values())), dense_value_list)

    # 构建跨任务共享的 experts。
    expert_outs = []
    for i in range(num_experts):
        expert_network = DNN(expert_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn, seed=seed,
                             name='expert_' + str(i))(dnn_input)
        expert_outs.append(expert_network)
    expert_concat = Lambda(lambda x: tf.stack(x, axis=1))(expert_outs)

    mmoe_outs = []
    for i in range(num_tasks):
        # 每个任务的 gate 学习对 experts 的加权系数。
        gate_input = DNN(gate_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn, seed=seed,
                         name='gate_' + task_names[i])(dnn_input)
        gate_out = Dense(num_experts, use_bias=False, activation='softmax',
                         name='gate_softmax_' + task_names[i])(gate_input)
        gate_out = Lambda(lambda x: tf.expand_dims(x, axis=-1))(gate_out)

        gate_mul_expert = Lambda(lambda x: reduce_sum(x[0] * x[1], axis=1, keep_dims=False),
                                 name='gate_mul_expert_' + task_names[i])([expert_concat, gate_out])
        mmoe_outs.append(gate_mul_expert)

    # 先做 FM+MMOE 融合：tower_output 与 FM 一二阶拼接，得到任务基础特征。
    tower_fused_features = []
    for task_name, mmoe_out in zip(task_names, mmoe_outs):
        # 任务塔输出任务特定表征。
        tower_output = DNN(tower_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn, seed=seed,
                           name='tower_' + task_name)(mmoe_out)

        # 融合 [tower_output, FM一阶, FM二阶]。
        fused_feature = concat_func([tower_output, linear_logit, fm_logit])
        tower_fused_features.append(fused_feature)

    # DBMTL 关系层：relation_dnn 显式建模目标依赖。
    relation_features = []
    task_outs = []
    for i, (task_type, task_name, task_fused_feature) in enumerate(zip(task_types, task_names, tower_fused_features)):
        relation_inputs = [task_fused_feature]
        if i > 0:
            # 简化链式依赖：当前目标依赖前一个目标的 relation 特征。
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
