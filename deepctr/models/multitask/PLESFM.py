"""
Author:
    Mingrui Gang

Reference:
    [1] Tang H, Liu J, Zhao M, et al. Progressive layered extraction (PLE), 2020.
    [2] Ma X, Zhao L, Huang G, et al. Entire space multi-task model (ESMM), 2018.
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


def PLESFM(linear_feature_columns, dnn_feature_columns, fm_group=(DEFAULT_GROUP_NAME,),
           shared_expert_num=1, specific_expert_num=1, num_levels=2,
           expert_dnn_hidden_units=(256,), tower_dnn_hidden_units=(64,), gate_dnn_hidden_units=(),
           l2_reg_linear=0.00001, l2_reg_embedding=0.00001, l2_reg_dnn=0,
           seed=1024, dnn_dropout=0, dnn_activation='relu', dnn_use_bn=False,
           task_types=('binary', 'binary', 'binary'),
           task_names=('ctr', 'ctcvr_duration', 'ctcvr_retention')):
    """PLE + FM + ESMM style 3-label multitask model.

    Outputs are [ctr, ctcvr_duration, ctcvr_retention], where
    ctcvr_duration = ctr * cvr_duration, and
    ctcvr_retention = ctr * cvr_retention.
    """
    if len(task_names) != 3:
        raise ValueError("the length of task_names must be equal to 3")

    if len(task_types) != 3:
        raise ValueError("the length of task_types must be equal to 3")

    for task_type in task_types:
        if task_type != 'binary':
            raise ValueError("task must be binary in PLESFM, {} is illegal".format(task_type))

    # PLE has three internal task towers: ctr, cvr_duration, cvr_retention.
    tower_task_names = ('ctr', 'cvr_duration', 'cvr_retention')
    num_tasks = len(tower_task_names)

    features = build_input_features(linear_feature_columns + dnn_feature_columns)
    inputs_list = list(features.values())

    linear_logit = get_linear_logit(features, linear_feature_columns, seed=seed, prefix='linear', l2_reg=l2_reg_linear)

    group_embedding_dict, dense_value_list = input_from_feature_columns(features, dnn_feature_columns, l2_reg_embedding,
                                                                        seed, support_group=True)
    fm_logit = add_func([FM()(concat_func(v, axis=1)) for k, v in group_embedding_dict.items() if k in fm_group])

    dnn_input = combined_dnn_input(list(chain.from_iterable(group_embedding_dict.values())), dense_value_list)

    # single Extraction Layer
    def cgc_net(inputs, level_name, is_last=False):
        # inputs: [task1, task2, ... taskn, shared task]
        specific_expert_outputs = []
        for i in range(num_tasks):
            for j in range(specific_expert_num):
                expert_network = DNN(expert_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn,
                                     seed=seed,
                                     name=level_name + 'task_' + tower_task_names[i] + '_expert_specific_' + str(j))(
                    inputs[i])
                specific_expert_outputs.append(expert_network)

        shared_expert_outputs = []
        for k in range(shared_expert_num):
            expert_network = DNN(expert_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn,
                                 seed=seed,
                                 name=level_name + 'expert_shared_' + str(k))(inputs[-1])
            shared_expert_outputs.append(expert_network)

        cgc_outs = []
        for i in range(num_tasks):
            cur_expert_num = specific_expert_num + shared_expert_num
            cur_experts = specific_expert_outputs[i * specific_expert_num:(i + 1) * specific_expert_num] + shared_expert_outputs

            expert_concat = Lambda(lambda x: tf.stack(x, axis=1))(cur_experts)

            gate_input = DNN(gate_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn,
                             seed=seed,
                             name=level_name + 'gate_specific_' + tower_task_names[i])(
                inputs[i])
            gate_out = Dense(cur_expert_num, use_bias=False, activation='softmax',
                             name=level_name + 'gate_softmax_specific_' + tower_task_names[i])(gate_input)
            gate_out = Lambda(lambda x: tf.expand_dims(x, axis=-1))(gate_out)

            gate_mul_expert = Lambda(lambda x: reduce_sum(x[0] * x[1], axis=1, keep_dims=False),
                                     name=level_name + 'gate_mul_expert_specific_' + tower_task_names[i])(
                [expert_concat, gate_out])
            cgc_outs.append(gate_mul_expert)

        if not is_last:
            cur_expert_num = num_tasks * specific_expert_num + shared_expert_num
            cur_experts = specific_expert_outputs + shared_expert_outputs
            expert_concat = Lambda(lambda x: tf.stack(x, axis=1))(cur_experts)

            gate_input = DNN(gate_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn,
                             seed=seed, name=level_name + 'gate_shared')(inputs[-1])
            gate_out = Dense(cur_expert_num, use_bias=False, activation='softmax',
                             name=level_name + 'gate_softmax_shared')(gate_input)
            gate_out = Lambda(lambda x: tf.expand_dims(x, axis=-1))(gate_out)

            gate_mul_expert = Lambda(lambda x: reduce_sum(x[0] * x[1], axis=1, keep_dims=False),
                                     name=level_name + 'gate_mul_expert_shared')([expert_concat, gate_out])
            cgc_outs.append(gate_mul_expert)

        return cgc_outs

    ple_inputs = [dnn_input] * (num_tasks + 1)
    ple_outputs = []
    for i in range(num_levels):
        if i == num_levels - 1:
            ple_outputs = cgc_net(inputs=ple_inputs, level_name='level_' + str(i) + '_', is_last=True)
        else:
            ple_outputs = cgc_net(inputs=ple_inputs, level_name='level_' + str(i) + '_', is_last=False)
            ple_inputs = ple_outputs

    # Tower + FM fusion, then ESMM-style multiplication.
    tower_logits = []
    for tower_name, ple_out in zip(tower_task_names, ple_outputs):
        tower_output = DNN(tower_dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn,
                           seed=seed, name='tower_' + tower_name)(ple_out)
        fused_input = concat_func([tower_output, linear_logit, fm_logit])
        logit = Dense(1, use_bias=False, name='tower_' + tower_name + '_logit')(fused_input)
        tower_logits.append(logit)

    ctr_pred = PredictionLayer('binary', name=task_names[0])(tower_logits[0])
    cvr_duration_pred = PredictionLayer('binary', name='cvr_duration')(tower_logits[1])
    cvr_retention_pred = PredictionLayer('binary', name='cvr_retention')(tower_logits[2])

    ctcvr_duration_pred = Multiply(name=task_names[1])([ctr_pred, cvr_duration_pred])
    ctcvr_retention_pred = Multiply(name=task_names[2])([ctr_pred, cvr_retention_pred])

    model = Model(inputs=inputs_list, outputs=[ctr_pred, ctcvr_duration_pred, ctcvr_retention_pred])
    return model
