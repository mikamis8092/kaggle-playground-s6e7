# Kaggle Playground S6E7 — Predicting Student Health Risk

Claude Code を使った Kaggle Playground コンペの練習リポジトリ。

- コンペURL: https://www.kaggle.com/competitions/playground-series-s6e7
- タスク: 学生の健康リスク予測(3クラス分類: `at-risk` / `unhealthy` / `fit`)
- 目的変数: `health_condition`
- 評価指標: **Balanced Accuracy**(各クラスの Recall の平均)
- 締切: 2026-07-31 23:59 UTC

## セットアップ

```bash
# 依存パッケージ
pip install -r requirements.txt

# Kaggle API トークンを配置(kaggle.com → Settings → Create New Token)
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# データのダウンロード
kaggle competitions download -c playground-series-s6e7 -p data/
unzip -o data/playground-series-s6e7.zip -d data/
```

## フォルダ構成

```
├── data/                # コンペデータ(git管理外)
├── notebooks/           # EDA・実験ノートブック(01_eda.ipynb など番号順)
├── src/                 # 再利用する Python コード
│   ├── config.py        # パス・定数・CV設定の一元管理
│   ├── features.py      # 特徴量エンジニアリング
│   └── train.py         # 学習・CV・提出ファイル生成
├── output/              # モデル・OOF予測・ログ(git管理外)
└── submission/          # 提出CSV(git管理外)
```

## 提出

```bash
kaggle competitions submit -c playground-series-s6e7 \
  -f submission/<file>.csv -m "<message>"
```

## 実験ログ

| Exp | 日付 | 内容 | CV (Balanced Acc) | LB |
|-----|------|------|-------------------|-----|
| exp001 | 2026-07-11 | LightGBM baseline(class_weight=balanced, 5-fold) | 0.93547 | 0.93556 |
| exp002 | 2026-07-11 | n_estimators 8000 + early stopping(logloss基準) | 0.92200 | — |
| exp003 | 2026-07-11 | exp002 + ルール特徴量(しきい値フラグ・条件充足数) | 0.92291 | — |
| exp004 | 2026-07-11 | exp002 + クラス別係数の argmax 最適化 w=[1, 10.2, 20.0] | 0.94848 | 0.94882 |

メモ: early stopping は multi_logloss 基準なので Balanced Accuracy の argmax とはズレる。
確率の質を上げてから(exp002)、後処理でクラス係数を最適化する(exp004)のが有効だった。
