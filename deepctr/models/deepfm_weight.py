# -*- coding:utf-8 -*-
"""
Author:
    Mingrui Gang

Reference:
    [1] Guo H, Tang R, Ye Y, et al. DeepFM, 2017.
    [2] Covington P, Adams J, Sargin E. Deep Neural Networks for YouTube Recommendations, 2016.
"""

from itertools import chain

import tensorflow as tf
from tensorflow.python.keras import backend as K
from tensorflow.python.keras.layers import Dense
from tensorflow.python.keras.models import Model

from ..feature_column import build_input_features, get_linear_logit, DEFAULT_GROUP_NAME, input_from_feature_columns
from ..layers.core import PredictionLayer, DNN
from ..layers.interaction import FM
from ..layers.utils import concat_func, add_func, combined_dnn_input


def get_duration_weighted_binary_crossentropy(weight_power=0.5, min_weight=1.0, max_weight=10.0):
    """时长加权的二分类交叉熵（weighted logistic）。

    训练标签 y_true 形状为 (batch, 2)：
      - y_true[:, 0]：点击标签 y∈{0,1}
      - y_true[:, 1]：观看时长 t>=0

    加权方式（核心）：
      w(t) = clip(log(1+t)^p + min_weight, min_weight, max_weight)
      loss = mean( w(t) * BCE(y, p_click) )

    说明：这里使用 BCE（logistic loss）并按时长加权，等价于论文里常说的 weighted logistic 思路。
    """

    def _loss(y_true, y_pred):
        click_label = y_true[:, 0:1]
        duration = y_true[:, 1:2]

        # 时长转权重：先 log1p 压缩长尾，再幂次调节，再做上下限截断。
        duration_weight = tf.pow(tf.math.log1p(tf.maximum(duration, 0.0)), weight_power)
        duration_weight = tf.clip_by_value(duration_weight + min_weight, min_weight, max_weight)

        # weighted logistic: w(t) * BCE(y, p_click)
        bce = K.binary_crossentropy(click_label, y_pred)
        weighted_bce = bce * duration_weight
        return tf.reduce_mean(weighted_bce)

    return _loss


def DeepFMWeight(linear_feature_columns, dnn_feature_columns, fm_group=(DEFAULT_GROUP_NAME,),
                 dnn_hidden_units=(256, 128, 64), l2_reg_linear=0.00001, l2_reg_embedding=0.00001, l2_reg_dnn=0,
                 seed=1024, dnn_dropout=0, dnn_activation='relu', dnn_use_bn=False, task='binary'):
    """DeepFM 的时长加权训练版本。

    模型结构与 DeepFM 完全一致，只在训练损失中使用时长加权：
    `loss=get_duration_weighted_binary_crossentropy(...)`。
    """

    features = build_input_features(linear_feature_columns + dnn_feature_columns)
    inputs_list = list(features.values())

    linear_logit = get_linear_logit(features, linear_feature_columns, seed=seed, prefix='linear',
                                    l2_reg=l2_reg_linear)

    group_embedding_dict, dense_value_list = input_from_feature_columns(features, dnn_feature_columns, l2_reg_embedding,
                                                                        seed, support_group=True)

    fm_logit = add_func([FM()(concat_func(v, axis=1))
                         for k, v in group_embedding_dict.items() if k in fm_group])

    dnn_input = combined_dnn_input(list(chain.from_iterable(group_embedding_dict.values())), dense_value_list)
    dnn_output = DNN(dnn_hidden_units, dnn_activation, l2_reg_dnn, dnn_dropout, dnn_use_bn, seed=seed)(dnn_input)
    dnn_logit = Dense(1, use_bias=False)(dnn_output)

    # DeepFM 主干：一阶 + 二阶 + DNN 三部分 logit 相加。
    final_logit = add_func([linear_logit, fm_logit, dnn_logit])
    output = PredictionLayer(task)(final_logit)
    model = Model(inputs=inputs_list, outputs=output)
    # 额外挂一个 raw logit 预测模型，便于按 e^(wx+b) 或 logit 做排序打分。
    model.logit_model = Model(inputs=inputs_list, outputs=final_logit)
    return model


def predict_logit(model, model_input, batch_size=256):
    """返回 sigmoid 前的原始 logit 分数。"""
    if not hasattr(model, 'logit_model'):
        raise ValueError("model has no logit_model, please build model by DeepFMWeight first")
    return model.logit_model.predict(model_input, batch_size=batch_size)
# 具体使用
# from deepctr.models import DeepFMWeight, get_duration_weighted_binary_crossentropy

# model = DeepFMWeight(linear_feature_columns, dnn_feature_columns, task='binary')

# loss_fn = get_duration_weighted_binary_crossentropy(
#     weight_power=0.5,
#     min_weight=1.0,
#     max_weight=10.0
# )

# model.compile(optimizer='adam', loss=loss_fn)

"""
不是自动的，要你在喂 fit 时把 y_true 按约定拼成两列。

你这个样本有 age/height/click_label/duration，做法是：

X 只放特征：age/height
y 放两列标签：[click_label, duration]
loss 函数会自动从 y[:,0] 和 y[:,1] 取值（就是你刚问的那两行）
示例（pandas/numpy）：

import numpy as np
from deepctr.models import DeepFMWeight, get_duration_weighted_binary_crossentropy
# 1) 模型输入特征
train_model_input = {
    "age": train["age"].values,
    "height": train["height"].values,
}
# 2) 组装 y_true: [click_label, duration]
y_train = np.stack(
    [train["click_label"].values, train["duration"].values],
    axis=1
).astype("float32")
model = DeepFMWeight(linear_feature_columns, dnn_feature_columns, task="binary")
loss_fn = get_duration_weighted_binary_crossentropy(
    weight_power=0.5, min_weight=1.0, max_weight=10.0
)
model.compile("adam", loss=loss_fn)
model.fit(train_model_input, y_train, batch_size=256, epochs=5)
所以总结一句：不是自动识别字段名，而是你要把 y_true 的第 1 列放点击、第 2 列放时长，loss 才能正确工作。
"""