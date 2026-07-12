"""exp007: 複数実験の OOF/テスト確率を平均し、クラス係数最適化まで通す。

実行方法:
    cd src && python blend.py exp002_more_trees exp003_rule_features ...
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from config import CLASSES, OUTPUT_DIR, SUBMISSION_DIR, TARGET, TEST_CSV, TRAIN_CSV
from postprocess import optimize_weights


def main(exp_names: list[str]) -> None:
    oof = np.mean(
        [np.load(OUTPUT_DIR / f"{e}_oof_proba.npy") for e in exp_names], axis=0
    )
    test_proba = np.mean(
        [np.load(OUTPUT_DIR / f"{e}_test_proba.npy") for e in exp_names], axis=0
    )

    train = pd.read_csv(TRAIN_CSV, usecols=[TARGET])
    y = train[TARGET].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

    print(f"blend of {len(exp_names)}: {exp_names}")
    print(f"raw argmax CV: {balanced_accuracy_score(y, oof.argmax(axis=1)):.5f}")

    w = optimize_weights(oof, y)
    tuned = balanced_accuracy_score(y, (oof * w).argmax(axis=1))
    print(f"weights {np.round(w, 3)} -> CV: {tuned:.5f}")

    test = pd.read_csv(TEST_CSV, usecols=["id"])
    pred = (test_proba * w).argmax(axis=1)
    submission = pd.DataFrame({
        "id": test["id"],
        TARGET: [CLASSES[i] for i in pred],
    })
    path = SUBMISSION_DIR / f"exp007_blend{len(exp_names)}.csv"
    submission.to_csv(path, index=False)
    print(f"saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_names", nargs="+")
    args = parser.parse_args()
    main(args.exp_names)
