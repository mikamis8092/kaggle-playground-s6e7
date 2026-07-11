# %% [markdown]
# # EDA: Playground S6E7 — Predicting Student Health Risk
#
# 目的:
# 1. 数値特徴量のクラス別分布 — どの特徴が3クラスを分離するか
# 2. カテゴリ×ターゲットの条件付き確率
# 3. 欠損パターン — 欠損フラグ特徴量に価値があるか
# 4. train/test の分布ズレ
# 5. feature importance

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from config import (  # noqa: E402
    CLASSES,
    NOMINAL_FEATURES,
    ORDINAL_FEATURES,
    OUTPUT_DIR,
    TARGET,
    TEST_CSV,
    TRAIN_CSV,
)

FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)

NUMERIC = [
    "sleep_duration", "heart_rate", "bmi", "calorie_expenditure",
    "step_count", "exercise_duration", "water_intake",
]
CATEGORICAL = list(ORDINAL_FEATURES) + NOMINAL_FEATURES

# %% [markdown]
# ## 1. 数値特徴量のクラス別分布

# %%
print("=== 数値特徴量のクラス別平均 ===")
print(train.groupby(TARGET)[NUMERIC].mean().round(2).loc[CLASSES])

fig, axes = plt.subplots(3, 3, figsize=(15, 10))
for ax, col in zip(axes.flat, NUMERIC):
    for cls in CLASSES:
        subset = train.loc[train[TARGET] == cls, col].dropna()
        ax.hist(subset, bins=50, alpha=0.5, label=cls, density=True)
    ax.set_title(col)
    ax.legend(fontsize=8)
for ax in axes.flat[len(NUMERIC):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig(FIG_DIR / "numeric_by_class.png", dpi=100)

# %% [markdown]
# ## 2. カテゴリ×ターゲット: P(class | category value)

# %%
for col in CATEGORICAL:
    ct = pd.crosstab(train[col], train[TARGET], normalize="index")[CLASSES]
    print(f"\n=== {col} ===")
    print(ct.round(3))

# %% [markdown]
# ## 3. 欠損パターン: 欠損とターゲットの関係

# %%
print("=== P(class | 欠損) vs P(class | 非欠損) ===")
features = NUMERIC + CATEGORICAL
rows = []
for col in features:
    miss = train[col].isna()
    for cls in CLASSES:
        rows.append({
            "feature": col,
            "class": cls,
            "p_when_missing": (train.loc[miss, TARGET] == cls).mean(),
            "p_when_present": (train.loc[~miss, TARGET] == cls).mean(),
        })
miss_df = pd.DataFrame(rows)
miss_df["diff"] = miss_df["p_when_missing"] - miss_df["p_when_present"]
print(miss_df.sort_values("diff", key=abs, ascending=False).head(12).round(4))

# 行あたり欠損数とターゲット
train["n_missing"] = train[features].isna().sum(axis=1)
print("\n=== 行あたり欠損数ごとのクラス分布 ===")
print(pd.crosstab(train["n_missing"], train[TARGET], normalize="index")[CLASSES].round(3))
print(train["n_missing"].value_counts().sort_index())

# %% [markdown]
# ## 4. train/test の分布ズレ

# %%
print("=== 数値: train vs test の平均・標準偏差 ===")
comp = pd.DataFrame({
    "train_mean": train[NUMERIC].mean(),
    "test_mean": test[NUMERIC].mean(),
    "train_std": train[NUMERIC].std(),
    "test_std": test[NUMERIC].std(),
})
print(comp.round(3))

print("\n=== カテゴリ: train vs test の頻度差(最大絶対差) ===")
for col in CATEGORICAL:
    tr = train[col].value_counts(normalize=True, dropna=False)
    te = test[col].value_counts(normalize=True, dropna=False)
    print(f"{col:25s} max_diff={float((tr - te).abs().max()):.4f}")

# %% [markdown]
# ## 5. Feature importance(ベースラインの1fold相当を軽く学習)

# %%
from lightgbm import LGBMClassifier  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from features import preprocess  # noqa: E402

sample = train.sample(200_000, random_state=0)
X = preprocess(sample[features].drop(columns=["n_missing"], errors="ignore"))
y = sample[TARGET].map({c: i for i, c in enumerate(CLASSES)})
model = LGBMClassifier(
    objective="multiclass", num_class=3, n_estimators=300,
    learning_rate=0.1, class_weight="balanced", random_state=0, verbose=-1,
)
model.fit(X, y)
imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
print(imp)

fig, ax = plt.subplots(figsize=(8, 5))
imp.plot.barh(ax=ax)
ax.set_title("LightGBM feature importance (split count)")
fig.tight_layout()
fig.savefig(FIG_DIR / "feature_importance.png", dpi=100)
print(f"\nfigures saved to {FIG_DIR}")
