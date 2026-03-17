import random

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.python.distribute import input_lib
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from deepctr.feature_column import SparseFeat, DenseFeat, get_feature_names
from deepctr.models import AutoInt, DCN, DeepFM
from deepctr.models.multitask import MMOE, PLE

# TF2.15 + python package compatibility patch
if not hasattr(input_lib, "DistributedDatasetInterface") and hasattr(input_lib, "DistributedDatasetSpec"):
    input_lib.DistributedDatasetInterface = input_lib.DistributedDatasetSpec


def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_ctr_data(path):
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
    data["label_ctr"] = data["income_50k"].map({' - 50000.': 0, ' 50000+.': 1}).astype(int)
    data.drop(labels=["income_50k"], axis=1, inplace=True)

    sparse_features = [
        'class_worker', 'det_ind_code', 'det_occ_code', 'education', 'hs_college', 'major_ind_code',
        'major_occ_code', 'race', 'hisp_origin', 'sex', 'union_member', 'unemp_reason',
        'full_or_part_emp', 'tax_filer_stat', 'region_prev_res', 'state_prev_res', 'det_hh_fam_stat',
        'det_hh_summ', 'mig_chg_msa', 'mig_chg_reg', 'mig_move_reg', 'mig_same', 'mig_prev_sunbelt',
        'fam_under_18', 'country_father', 'country_mother', 'country_self', 'citizenship',
        'vet_question', 'marital_stat'
    ]
    dense_features = [col for col in data.columns.values.tolist() if col not in sparse_features and col != "label_ctr"]

    data[sparse_features] = data[sparse_features].fillna('-1')
    data[dense_features] = data[dense_features].fillna(0)
    data[dense_features] = MinMaxScaler(feature_range=(0, 1)).fit_transform(data[dense_features])

    for feat in sparse_features:
        lbe = LabelEncoder()
        data[feat] = lbe.fit_transform(data[feat])

    fixlen_feature_columns = [SparseFeat(feat, data[feat].max() + 1, embedding_dim=8) for feat in sparse_features] + \
                             [DenseFeat(feat, 1) for feat in dense_features]

    dnn_feature_columns = fixlen_feature_columns
    linear_feature_columns = fixlen_feature_columns
    feature_names = get_feature_names(linear_feature_columns + dnn_feature_columns)

    train, test = train_test_split(data, test_size=0.2, random_state=2026, stratify=data["label_ctr"])
    train_x = {name: train[name] for name in feature_names}
    test_x = {name: test[name] for name in feature_names}
    y_train = train["label_ctr"].values
    y_test = test["label_ctr"].values
    return linear_feature_columns, dnn_feature_columns, train_x, test_x, y_train, y_test


def train_and_eval_single(model, train_x, test_x, y_train, y_test, epochs=5):
    model.compile("adam", loss="binary_crossentropy")
    model.fit(train_x, y_train, batch_size=256, epochs=epochs, verbose=0, validation_split=0.2)
    pred = model.predict(test_x, batch_size=2048).reshape(-1)
    return float(roc_auc_score(y_test, pred)), float(log_loss(y_test, pred, labels=[0, 1]))


def train_and_eval_mtl(model, train_x, test_x, y_train, y_test, epochs=5):
    # MMOE/PLE must have >1 task; use an auxiliary task sharing the same CTR label.
    model.compile("adam", loss=["binary_crossentropy", "binary_crossentropy"])
    model.fit(train_x, [y_train, y_train], batch_size=256, epochs=epochs, verbose=0, validation_split=0.2)
    pred = model.predict(test_x, batch_size=2048)[0].reshape(-1)
    return float(roc_auc_score(y_test, pred)), float(log_loss(y_test, pred, labels=[0, 1]))


if __name__ == "__main__":
    set_seed(2026)
    linear_cols, dnn_cols, train_x, test_x, y_train, y_test = load_ctr_data("./examples/census-income.sample")

    models = {
        "DeepFM": DeepFM(linear_cols, dnn_cols, task="binary"),
        "DCN": DCN(linear_cols, dnn_cols, task="binary"),
        "AutoInt": AutoInt(linear_cols, dnn_cols, task="binary"),
        "MMOE": MMOE(
            dnn_feature_columns=dnn_cols,
            task_types=("binary", "binary"),
            task_names=("ctr", "aux_ctr")
        ),
        "PLE": PLE(
            dnn_feature_columns=dnn_cols,
            task_types=("binary", "binary"),
            task_names=("ctr", "aux_ctr")
        )
    }

    results = []
    for name, model in models.items():
        if name in ("MMOE", "PLE"):
            auc, ll = train_and_eval_mtl(model, train_x, test_x, y_train, y_test, epochs=5)
        else:
            auc, ll = train_and_eval_single(model, train_x, test_x, y_train, y_test, epochs=5)
        results.append((name, auc, ll))
        print("{}: AUC={:.6f}, LogLoss={:.6f}".format(name, auc, ll))

    results = sorted(results, key=lambda x: x[1], reverse=True)
    print("\n=== Ranking by CTR AUC ===")
    for rank, item in enumerate(results, start=1):
        print("{}. {}  AUC={:.6f}, LogLoss={:.6f}".format(rank, item[0], item[1], item[2]))
