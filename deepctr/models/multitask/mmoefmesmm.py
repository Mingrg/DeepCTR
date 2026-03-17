"""
Author:
    Mingrui Gang

Reference:
    [1] Ma J, Zhao Z, Yi X, et al. MMoE, 2018.
    [2] Ma X, Zhao L, Huang G, et al. ESMM, 2018.
    [3] Guo H, Tang R, Ye Y, et al. DeepFM, 2017.
"""

from itertools import chain

import tensorflow as tf
from tensorflow.python.keras.layers import Dense, Lambda, Multiply
from tensorflow.python.keras.models import Model

from ...feature_column import build_input_features, get_linear_logit, DEFAULT_GROUP_NAME, input_from_feature_columns
from ...layers.core import PredictionLayer, DNN
from ...layers.interaction import FM
from ...layers.utils import combined_dnn_input, reduce_sum, concat_func, add_func


def MMOEFMESMM(linear_feature_columns, dnn_feature_columns, fm_group=(DEFAULT_GROUP_NAME,),
               num_experts=3, expert_dnn_hidden_units=(256, 128), tower_dnn_hidden_units=(64,),
               gate_dnn_hidden_units=(), l2_reg_linear=0.00001, l2_reg_embedding=0.00001, l2_reg_dnn=0,
               seed=1024, dnn_dropout=0, dnn_activation='relu', dnn_use_bn=False,
               task_types=('binary', 'binary'), task_names=('ctr', 'ctcvr')):
    """MMOE + FM + ESMM 多任务模型。

    - 2目标输出：['ctr', 'ctcvr']
    - 3目标输出：['ctr', 'ctcvr_duration', 'ctcvr_retention']
    """
    if len(task_names) not in (2, 3):
        raise ValueError("the length of task_names must be equal to 2 or 3")
    if len(task_types) != len(task_names):
        raise ValueError("the length of task_types must be equal to task_names")
    if num_experts <= 1:
        raise ValueError("num_experts must be greater than 1")

    for task_type in task_types:
        if task_type != 'binary':
            raise ValueError("task must be binary in MMOEFMESMM, {} is illegal".format(task_type))

    # ESMM 内部塔：ctr + cvr(+cvr2)
    tower_task_names = ('ctr', 'cvr') if len(task_names) == 2 else ('ctr', 'cvr_duration', 'cvr_retention')
    num_tasks = len(tower_task_names)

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
                         name='gate_' + tower_task_names[i])(dnn_input)
        gate_out = Dense(num_experts, use_bias=False, activation='softmax',
                         name='gate_softmax_' + tower_task_names[i])(gate_input)
        gate_out = Lambda(lambda x: tf.expand_dims(x, axis=-1))(gate_out)

        gate_mul_expert = Lambda(lambda x: reduce_sum(x[0] * x[1], axis=1, keep_dims=False),
                                 name='gate_mul_expert_' + tower_task_names[i])([expert_concat, gate_out])
        mmoe_outs.append(gate_mul_expert)

    # 先做 FM+MMOE 融合：tower_output 与 FM 一二阶拼接得到各塔 logit。
    fused_logits = []
    for tower_task_name, mmoe_out in zip(tower_task_names, mmoe_outs):
        # 任务塔输出任务特定表征。
        tower_output = DNN(tower_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn, seed=seed,
                           name='tower_' + tower_task_name)(mmoe_out)

        # 融合 [tower_output, FM一阶, FM二阶]，再映射到该塔最终 logit。
        fused_logit_input = concat_func([tower_output, linear_logit, fm_logit])
        final_logit = Dense(1, use_bias=False, name='fused_' + tower_task_name + '_logit')(fused_logit_input)
        fused_logits.append(final_logit)

    # ESMM 思想：CTCVR = CTR * CVR（扩展到第三个目标同理）。
    ctr_pred = PredictionLayer('binary', name=task_names[0])(fused_logits[0])
    cvr_pred = PredictionLayer('binary', name='cvr_pred')(fused_logits[1])
    ctcvr_pred = Multiply(name=task_names[1])([ctr_pred, cvr_pred])

    outputs = [ctr_pred, ctcvr_pred]
    if len(task_names) == 3:
        cvr2_pred = PredictionLayer('binary', name='cvr2_pred')(fused_logits[2])
        ctcvr2_pred = Multiply(name=task_names[2])([ctr_pred, cvr2_pred])
        outputs.append(ctcvr2_pred)

    model = Model(inputs=inputs_list, outputs=outputs)
    return model
