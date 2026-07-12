"""LightGBM 学習: StratifiedKFold で CV し、OOF/テスト予測と提出ファイルを生成する。

実行方法:
    cd src && python train.py <exp_name>
    (例: python train.py exp002_more_trees)
"""

import argparse

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from config import (
    CLASSES,
    N_FOLDS,
    ORIGINAL_CSV,
    OUTPUT_DIR,
    SEED,
    SUBMISSION_DIR,
    TARGET,
    TEST_CSV,
    TRAIN_CSV,
)
from features import add_rule_features, add_rule_label, preprocess

BASE_PARAMS = {
    "objective": "multiclass",
    "num_class": len(CLASSES),
    "learning_rate": 0.05,
    "n_estimators": 2000,
    "num_leaves": 63,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "subsample_freq": 1,
    "class_weight": "balanced",
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}

# 実験定義: ベースパラメータへの差分と特徴量フラグだけを書く
DEFAULT_FLAGS = {"rule_features": False, "rule_label": False, "use_original": False}
EXPERIMENTS = {
    "exp001_lgbm_baseline": {"params": {}},
    "exp002_more_trees": {"params": {"n_estimators": 8000}},
    "exp003_rule_features": {
        "params": {"n_estimators": 8000},
        "rule_features": True,
    },
    "exp005_orig_data": {
        "params": {"n_estimators": 8000},
        "use_original": True,
    },
    "exp006_rule_label": {
        "params": {"n_estimators": 8000},
        "use_original": True,
        "rule_label": True,
    },
}


def build_features(df: pd.DataFrame, exp: dict) -> pd.DataFrame:
    df = preprocess(df)
    if exp["rule_features"]:
        df = add_rule_features(df)
    if exp["rule_label"]:
        df = add_rule_label(df)
    return df


def run_experiment(exp_name: str) -> None:
    exp = {**DEFAULT_FLAGS, **EXPERIMENTS[exp_name]}
    params = {**BASE_PARAMS, **exp["params"]}

    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)

    label_to_index = {label: i for i, label in enumerate(CLASSES)}
    y = train[TARGET].map(label_to_index).to_numpy()

    feature_cols = [c for c in train.columns if c not in ("id", TARGET)]
    X = build_features(train[feature_cols], exp)
    X_test = build_features(test[feature_cols], exp)

    # 元データは各 fold の学習側にのみ連結する(検証は競技データのみで行い、
    # CV スコアの実験間比較を保つ)
    X_orig, y_orig = None, None
    if exp["use_original"]:
        original = pd.read_csv(ORIGINAL_CSV)
        X_orig = build_features(original[feature_cols], exp)
        y_orig = original[TARGET].map(label_to_index).to_numpy()

    print(f"{exp_name}: {X.shape[1]} features, params diff: {exp['params']}, "
          f"original={'+' + str(len(X_orig)) if X_orig is not None else 'no'}")

    oof_proba = np.zeros((len(train), len(CLASSES)))
    test_proba = np.zeros((len(test), len(CLASSES)))

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[train_idx], y[train_idx]
        if X_orig is not None:
            X_tr = pd.concat([X_tr, X_orig], ignore_index=True)
            y_tr = np.concatenate([y_tr, y_orig])

        model = LGBMClassifier(**params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X.iloc[valid_idx], y[valid_idx])],
            callbacks=[early_stopping(200, verbose=False), log_evaluation(0)],
        )

        oof_proba[valid_idx] = model.predict_proba(X.iloc[valid_idx])
        test_proba += model.predict_proba(X_test) / N_FOLDS

        fold_score = balanced_accuracy_score(
            y[valid_idx], oof_proba[valid_idx].argmax(axis=1)
        )
        print(f"fold {fold}: balanced_acc={fold_score:.5f} "
              f"(best_iter={model.best_iteration_})")

    cv_score = balanced_accuracy_score(y, oof_proba.argmax(axis=1))
    print(f"\nCV balanced_acc: {cv_score:.5f}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    SUBMISSION_DIR.mkdir(exist_ok=True)

    # OOF 予測を保存(閾値最適化やアンサンブルに使う)
    np.save(OUTPUT_DIR / f"{exp_name}_oof_proba.npy", oof_proba)
    np.save(OUTPUT_DIR / f"{exp_name}_test_proba.npy", test_proba)

    submission = pd.DataFrame({
        "id": test["id"],
        TARGET: [CLASSES[i] for i in test_proba.argmax(axis=1)],
    })
    submission_path = SUBMISSION_DIR / f"{exp_name}.csv"
    submission.to_csv(submission_path, index=False)
    print(f"saved: {submission_path}")
    print(submission[TARGET].value_counts(normalize=True).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_name", choices=EXPERIMENTS.keys())
    args = parser.parse_args()
    run_experiment(args.exp_name)
