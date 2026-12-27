from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
START = date(2022, 1, 1)
CUTOFF = date(2026, 12, 26)
TARGET = date(2026, 12, 27)
TEAM_A, TEAM_B, VENUE = "India", "Sri Lanka", "Pune"
TRAIN_START = date(2023, 1, 1)
VALID_START = date(2026, 1, 1)
TEST_START = date(2026, 7, 1)
SEED = 42
MATCHES = PROCESSED / "matches.csv"
BUNDLE = ARTIFACTS / "model.joblib"
