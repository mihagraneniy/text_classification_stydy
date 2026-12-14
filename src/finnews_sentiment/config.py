"""Общие настройки проекта: пути и параметры, одинаковые для всех этапов."""
from pathlib import Path

# Корень репозитория: src/finnews_sentiment/config.py -> ../../
ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
PREDICTIONS_DIR = REPORTS_DIR / "predictions"

DATASET_CONFIG = "sentences_allagree"
RAW_CSV = DATA_RAW / "phrasebank_allagree.csv"
PROCESSED_CSV = DATA_PROCESSED / "phrasebank_clean.csv"

# Один и тот же split для дней 3–5: менять только осознанно
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
