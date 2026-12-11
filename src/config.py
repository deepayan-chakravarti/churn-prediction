import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

with open(ARTIFACTS_DIR / "feature_config.json") as f:
    _cnfg = json.load(f)



ID_COL = _cnfg["id"]
TARGET = _cnfg["target"]
SEGMENT_COL = _cnfg["segment"]   

LOG_COLS = _cnfg["log_cols"]
NUM_COLS = _cnfg["num_cols"]
FLAG_COLS = _cnfg["flag_cols"]
CAT_COLS = _cnfg["cat_cols"]

FEATURES = NUM_COLS + LOG_COLS + FLAG_COLS + CAT_COLS