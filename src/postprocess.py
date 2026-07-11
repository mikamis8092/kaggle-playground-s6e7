"""exp004: OOF 確率に対するクラス別係数の最適化(Balanced Accuracy 向け後処理)。

argmax(proba * w) の w を OOF で直接最適化する。Balanced Accuracy は
少数クラスの Recall を等しく重視するため、確率をそのまま argmax するより
少数クラスを優遇する係数を掛けたほうがスコアが上がることが多い。

実行方法:
    cd src && python postprocess.py <base_exp_name>
    (例: python postprocess.py exp003_rule_features)
"""

import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from config import CLASSES, OUTPUT_DIR, SUBMISSION_DIR, TARGET, TEST_CSV, TRAIN_CSV


def optimize_weights(oof_proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """クラス0の係数を1に固定し、残り2クラスの係数をグリッドサーチする。
    粗いグリッド -> 最良点の周辺を細かく、の2段階。"""
    best_w, best_score = np.ones(3), 0.0

    def search(grid1, grid2):
        nonlocal best_w, best_score
        for w1, w2 in itertools.product(grid1, grid2):
            w = np.array([1.0, w1, w2])
            score = balanced_accuracy_score(y, (oof_proba * w).argmax(axis=1))
            if score > best_score:
                best_score, best_w = score, w

    coarse = np.arange(1.0, 40.01, 1.0)
    search(coarse, coarse)
    fine1 = np.arange(best_w[1] - 0.5, best_w[1] + 0.51, 0.05)
    fine2 = np.arange(best_w[2] - 0.5, best_w[2] + 0.51, 0.05)
    search(fine1, fine2)

    return best_w


def main(base_exp: str) -> None:
    oof_proba = np.load(OUTPUT_DIR / f"{base_exp}_oof_proba.npy")
    test_proba = np.load(OUTPUT_DIR / f"{base_exp}_test_proba.npy")

    train = pd.read_csv(TRAIN_CSV, usecols=[TARGET])
    y = train[TARGET].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

    base_score = balanced_accuracy_score(y, oof_proba.argmax(axis=1))
    print(f"base ({base_exp}) CV: {base_score:.5f}")

    w = optimize_weights(oof_proba, y)
    tuned_score = balanced_accuracy_score(y, (oof_proba * w).argmax(axis=1))
    print(f"weights {np.round(w, 3)} -> CV: {tuned_score:.5f} "
          f"(+{tuned_score - base_score:.5f})")

    test = pd.read_csv(TEST_CSV, usecols=["id"])
    pred = (test_proba * w).argmax(axis=1)
    submission = pd.DataFrame({
        "id": test["id"],
        TARGET: [CLASSES[i] for i in pred],
    })
    exp_name = f"exp004_weighted_{base_exp}"
    submission_path = SUBMISSION_DIR / f"{exp_name}.csv"
    submission.to_csv(submission_path, index=False)
    print(f"saved: {submission_path}")
    print(submission[TARGET].value_counts(normalize=True).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_exp")
    args = parser.parse_args()
    main(args.base_exp)
