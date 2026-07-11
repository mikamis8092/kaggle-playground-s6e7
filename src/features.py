"""特徴量エンジニアリング。train/test に同じ変換を適用する。"""

import pandas as pd

from config import NOMINAL_FEATURES, ORDINAL_FEATURES


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """カテゴリ変数をモデルに渡せる形に変換する。欠損は NaN のまま残す
    (LightGBM が欠損をネイティブに扱えるため)。"""
    df = df.copy()

    for col, order in ORDINAL_FEATURES.items():
        mapping = {value: i for i, value in enumerate(order)}
        df[col] = df[col].map(mapping)

    for col in NOMINAL_FEATURES:
        df[col] = df[col].astype("category")

    return df


def add_rule_features(df: pd.DataFrame) -> pd.DataFrame:
    """EDA で見つけたしきい値ルールを明示的な特徴量にする。

    ターゲットは「sleep_duration の 6h/7h 境界」「bmi の高低」「stress_level」
    「physical_activity_level」などの AND 条件で生成されていると推測されるため、
    単体フラグに加えて条件の充足数(カウント)を与える。
    preprocess() 適用後の DataFrame を前提とする(順序カテゴリは数値化済み)。
    """
    df = df.copy()

    # 単体のしきい値フラグ(NaN は False 扱いになるが、元の連続値も残っているので
    # 欠損の情報は LightGBM が元カラム側で拾える)
    df["sleep_lt6"] = (df["sleep_duration"] < 6).astype("int8")
    df["sleep_ge7"] = (df["sleep_duration"] >= 7).astype("int8")
    df["bmi_high"] = (df["bmi"] >= 25.5).astype("int8")
    df["bmi_low"] = (df["bmi"] < 18.5).astype("int8")
    df["exercise_zero"] = (df["exercise_duration"] == 0).astype("int8")
    df["step_ge12k"] = (df["step_count"] >= 12_000).astype("int8")

    # fit 条件の充足数: 低ストレス × active × 睡眠7h+ × 高活動量
    df["fit_score"] = (
        (df["stress_level"] == 0).astype("int8")          # low
        + (df["physical_activity_level"] == 2).astype("int8")  # active
        + df["sleep_ge7"]
        + df["step_ge12k"]
        + (df["bmi"] < 25).astype("int8")
    )

    # unhealthy 条件の充足数: 高ストレス × 睡眠不足 × 高BMI × 運動なし × 喫煙飲酒
    df["unhealthy_score"] = (
        (df["stress_level"] == 2).astype("int8")          # high
        + df["sleep_lt6"]
        + df["bmi_high"]
        + df["exercise_zero"]
        + (df["smoking_alcohol"] == 2).astype("int8")     # yes
    )

    return df
