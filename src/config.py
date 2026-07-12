"""プロジェクト全体で共有するパス・定数・CV設定。"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
SUBMISSION_DIR = PROJECT_ROOT / "submission"

TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
# 競技データの元になった実データ(欠損なし・同一スキーマ + student_id/timestamp)
ORIGINAL_CSV = DATA_DIR / "original" / "student_health_dataset_50k.csv"

TARGET = "health_condition"
# ラベルを固定順で数値化する(fold間・実験間で順序がぶれないように)
CLASSES = ["at-risk", "unhealthy", "fit"]

SEED = 42
N_FOLDS = 5

# 順序に意味があるカテゴリ変数: 値 -> 整数のマッピング
ORDINAL_FEATURES = {
    "stress_level": ["low", "medium", "high"],
    "sleep_quality": ["poor", "average", "good"],
    "physical_activity_level": ["sedentary", "moderate", "active"],
    "smoking_alcohol": ["no", "occasional", "yes"],
}

# 順序のないカテゴリ変数(LightGBM の category 型として扱う)
NOMINAL_FEATURES = ["diet_type", "gender"]
