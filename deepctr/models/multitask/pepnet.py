"""
Author:
    Mingrui Gang

Reference:
    [1] Wang Z, She Q, Zhang J, et al. PEPNet, KDD 2023.
"""

import tensorflow as tf
from tensorflow.python.keras.layers import Dense, Lambda, Multiply
from tensorflow.python.keras.models import Model

from ...feature_column import build_input_features, input_from_feature_columns
from ...layers.core import PredictionLayer
from ...layers.utils import combined_dnn_input, concat_func


def _gate_nu(gate_input, output_dim, hidden_units=64, gamma=2.0, name='gate_nu'):
    x = Dense(hidden_units, activation='relu', name=name + '_fc1')(gate_input)
    x = Dense(output_dim, activation='sigmoid', name=name + '_fc2')(x)
    if gamma != 1.0:
        x = Lambda(lambda t: t * gamma, name=name + '_scale')(x)
    return x


def PEPNet(dnn_feature_columns, epnet_prior_feature_columns=None, ppnet_prior_feature_columns=None,
           tower_dnn_hidden_units=(128, 64), gate_hidden_units=64, gamma=2.0,
           l2_reg_embedding=0.00001, seed=1024,
           task_types=('binary', 'binary'), task_names=('ctr', 'ctcvr')):
    """PEPNet: EPNet + PPNet 多任务模型。"""
    num_tasks = len(task_names)
    if num_tasks <= 1:
        raise ValueError("num_tasks must be greater than 1")
    if len(task_types) != num_tasks:
        raise ValueError("num_tasks must be equal to the length of task_types")

    for task_type in task_types:
        if task_type not in ['binary', 'regression']:
            raise ValueError("task must be binary or regression, {} is illegal".format(task_type))

    if epnet_prior_feature_columns is None:
        epnet_prior_feature_columns = dnn_feature_columns
    if ppnet_prior_feature_columns is None:
        ppnet_prior_feature_columns = dnn_feature_columns

    all_columns = dnn_feature_columns + epnet_prior_feature_columns + ppnet_prior_feature_columns
    features = build_input_features(all_columns)
    inputs_list = list(features.values())

    sparse_embedding_list, dense_value_list = input_from_feature_columns(features, dnn_feature_columns,
                                                                         l2_reg_embedding, seed)
    dnn_input = combined_dnn_input(sparse_embedding_list, dense_value_list)

    # EPNet: 对底层 embedding 表征做个性化门控。
    ep_sparse_embedding_list, ep_dense_value_list = input_from_feature_columns(features, epnet_prior_feature_columns,
                                                                               l2_reg_embedding, seed)
    ep_prior_input = combined_dnn_input(ep_sparse_embedding_list, ep_dense_value_list)
    ep_gate = _gate_nu(ep_prior_input, int(dnn_input.shape[-1]), hidden_units=gate_hidden_units,
                       gamma=gamma, name='ep_gate')
    ep_output = Multiply(name='ep_mul')([dnn_input, ep_gate])

    # PPNet 输入：个性化先验 + stop_gradient(ep_output)。
    pp_sparse_embedding_list, pp_dense_value_list = input_from_feature_columns(features, ppnet_prior_feature_columns,
                                                                               l2_reg_embedding, seed)
    pp_prior_input = combined_dnn_input(pp_sparse_embedding_list, pp_dense_value_list)
    ep_output_stop = Lambda(lambda x: tf.stop_gradient(x), name='ep_output_stopgrad')(ep_output)
    pp_gate_input = concat_func([pp_prior_input, ep_output_stop], axis=-1)

    task_outs = []
    for task_type, task_name in zip(task_types, task_names):
        h = ep_output
        for layer_idx, units in enumerate(tower_dnn_hidden_units):
            gate = _gate_nu(pp_gate_input, int(h.shape[-1]), hidden_units=gate_hidden_units,
                            gamma=gamma, name='pp_gate_' + task_name + '_' + str(layer_idx))
            h = Multiply(name='pp_mul_' + task_name + '_' + str(layer_idx))([h, gate])
            h = Dense(units, activation='relu', name='tower_' + task_name + '_dnn_' + str(layer_idx))(h)

        logit = Dense(1, use_bias=False, name='tower_' + task_name + '_logit')(h)
        output = PredictionLayer(task_type, name=task_name)(logit)
        task_outs.append(output)

    model = Model(inputs=inputs_list, outputs=task_outs)
    return model
