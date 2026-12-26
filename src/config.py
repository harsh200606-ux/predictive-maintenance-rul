"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

DATA_FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]

SETTING_COLS = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit_id", "cycle"] + SETTING_COLS + SENSOR_COLS

RUL_CAP = 125
WARNING_RUL = 45
CRITICAL_RUL = 20
RANDOM_STATE = 42