"""Central configuration for Password Strength Classification (AI-ML-085)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data.csv"

SOURCE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SOURCE_DIR / "outputs"
EDA_DIR = OUTPUT_DIR / "eda"
MODEL_DIR = OUTPUT_DIR / "models"

ENCODINGS_TO_TRY = ("utf-8", "latin-1", "cp1252")

LABEL_MAP = {
    0: "Weak",
    1: "Medium",
    2: "Strong",
}
LABEL_ORDER = ["Weak", "Medium", "Strong"]
LABEL_COLORS = {
    "Weak": "#E74C3C",
    "Medium": "#F39C12",
    "Strong": "#27AE60",
}

CORE_FEATURES = [
    "length",
    "special",
    "digit",
    "uppercase",
    "lowercase",
]

ENRICHED_FEATURES = CORE_FEATURES + [
    "char_class_count",
    "unique_chars",
    "unique_ratio",
    "shannon_entropy",
    "total_entropy_bits",
    "digit_ratio",
    "special_ratio",
    "upper_ratio",
    "lower_ratio",
    "has_upper",
    "has_lower",
    "has_digit",
    "has_special",
    "max_repeat_run",
    "digit_transitions",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
