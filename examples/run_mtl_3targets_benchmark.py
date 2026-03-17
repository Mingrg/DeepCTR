import random

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.python.distribute import input_lib
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from deepctr.feature_column import SparseFeat, DenseFeat, get_feature_names
from deepctr.models.multitask import MMOE, PLE, PLESFM

if not hasattr(input_lib, "DistributedDatasetInterface") and hasattr(input_lib, "DistributedDatasetSpec"):
    input_lib.DistributedDatasetInterface = input_lib.DistributedDatasetSpec


def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_dataset(path):
    column_names = [
        'age', 'class_worker', 'det_ind_code', 'det_occ_code', 'education', 'wage_per_hour', 'hs_college',
        'marital_stat', 'major_ind_code', 'major_occ_code', 'race', 'hisp_origin', 'sex', 'union_member',
        'unemp_reason', 'full_or_part_emp', 'capital_gains', 'capital_losses', 'stock_dividends',
        'tax_filer_stat', 'region_prev_res', 'state_prev_res', 'det_hh_fam_stat', 'det_hh_summ',
        'instance_weight', 'mig_chg_msa', 'mig_chg_reg', 'mig_move_reg', 'mig_same', 'mig_prev_sunbelt',
        'num_emp', 'fam_under_18', 'country_father', 'country_mother', 'country_self', 'citizenship',
        'own_or_self', 'vet_question', 'vet_benefits', 'weeks_worked', 'year', 'income_50k'
    ]
    data = pd.read_csv(path, header=None, names=column_names)

    # ctr label
    data['label_ctr'] = data['income_50k'].map({' - 50000.': 0, ' 50000+.': 1}).astype(int)

    # two post-click objectives
    data['label_post_duration'] = data['marital_stat'].apply(lambda x: 1 if x == ' Never married' else 0).astype(int)
    data['label_post_retention'] = (data['capital_gains'] > 0).astype(int)

    # two unbiased full-space targets for ESMM-style training
    data['label_ctcvr_duration'] = (data['label_ctr'] * data['label_post_duration']).astype(int)
    data['label_ctcvr_retention'] = (data['label_ctr'] * data['label_post_retention']).astype(int)

    data.drop(labels=['income_50k'], axis=1, inplace=True)

    sparse_features = [
        'class_worker', 'det_ind_code', 'det_occ_code', 'education', 'hs_college', 'major_ind_code',
        'major_occ_code', 'race', 'hisp_origin', 'sex', 'union_member', 'unemp_reason',
        'full_or_part_emp', 'tax_filer_stat', 'region_prev_res', 'state_prev_res', 'det_hh_fam_stat',
        'det_hh_summ', 'mig_chg_msa', 'mig_chg_reg', 'mig_move_reg', 'mig_same', 'mig_prev_sunbelt',
        'fam_under_18', 'country_father', 'country_mother', 'country_self', 'citizenship',
        'vet_question', 'marital_stat'
    ]
    dense_features = [
        col for col in data.columns.values.tolist() if col not in sparse_features and col not in [
            'label_ctr', 'label_post_duration', 'label_post_retention', 'label_ctcvr_duration', 'label_ctcvr_retention'
        ]
    ]

    data[sparse_features] = data[sparse_features].fillna('-1')
    data[dense_features] = data[dense_features].fillna(0)
    mms = MinMaxScaler(feature_range=(0, 1))
    data[dense_features] = mms.fit_transform(data[dense_features])

    for feat in sparse_features:
        lbe = LabelEncoder()
        data[feat] = lbe.fit_transform(data[feat])

    fixlen_feature_columns = [SparseFeat(feat, data[feat].max() + 1, embedding_dim=8) for feat in sparse_features] + \
                             [DenseFeat(feat, 1) for feat in dense_features]
    dnn_feature_columns = fixlen_feature_columns
    linear_feature_columns = fixlen_feature_columns
    feature_names = get_feature_names(linear_feature_columns + dnn_feature_columns)

    train, test = train_test_split(data, test_size=0.2, random_state=2026, stratify=data['label_ctr'])
    train_model_input = {name: train[name] for name in feature_names}
    test_model_input = {name: test[name] for name in feature_names}

    train_labels = [
        train['label_ctr'].values,
        train['label_ctcvr_duration'].values,
        train['label_ctcvr_retention'].values
    ]
    test_labels = [
        test['label_ctr'].values,
        test['label_ctcvr_duration'].values,
        test['label_ctcvr_retention'].values
    ]

    return linear_feature_columns, dnn_feature_columns, train_model_input, test_model_input, train_labels, test_labels


def evaluate_model(model_name, model, train_input, test_input, train_labels, test_labels):
    model.compile(
        optimizer='adam',
        loss=['binary_crossentropy', 'binary_crossentropy', 'binary_crossentropy']
    )
    model.fit(
        train_input, train_labels,
        batch_size=256,
        epochs=3,
        verbose=2,
        validation_split=0.2
    )
    pred = model.predict(test_input, batch_size=2048)

    metrics = {}
    target_names = ['ctr', 'ctcvr_duration', 'ctcvr_retention']
    for i, target_name in enumerate(target_names):
        y_true = test_labels[i]
        y_pred = pred[i].reshape(-1)
        unique_labels = np.unique(y_true)
        auc_value = float(roc_auc_score(y_true, y_pred)) if len(unique_labels) > 1 else float("nan")
        metrics[target_name] = {
            'auc': auc_value,
            'logloss': float(log_loss(y_true, y_pred, labels=[0, 1]))
        }

    print("\n===== {} =====".format(model_name))
    for k, v in metrics.items():
        print("{}: AUC={:.5f}, LogLoss={:.5f}".format(k, v['auc'], v['logloss']))
    return metrics


if __name__ == "__main__":
    set_seed(2026)
    linear_cols, dnn_cols, train_x, test_x, train_y, test_y = build_dataset("./examples/census-income.sample")

    models = {
        "PLESFM": PLESFM(
            linear_feature_columns=linear_cols,
            dnn_feature_columns=dnn_cols,
            task_types=('binary', 'binary', 'binary'),
            task_names=('ctr', 'ctcvr_duration', 'ctcvr_retention')
        ),
        "MMOE": MMOE(
            dnn_feature_columns=dnn_cols,
            task_types=('binary', 'binary', 'binary'),
            task_names=('ctr', 'ctcvr_duration', 'ctcvr_retention')
        ),
        "PLE": PLE(
            dnn_feature_columns=dnn_cols,
            task_types=('binary', 'binary', 'binary'),
            task_names=('ctr', 'ctcvr_duration', 'ctcvr_retention')
        )
    }

    all_metrics = {}
    for name, model in models.items():
        all_metrics[name] = evaluate_model(name, model, train_x, test_x, train_y, test_y)

    print("\n===== Summary =====")
    for model_name, model_metrics in all_metrics.items():
        print(model_name, model_metrics)
