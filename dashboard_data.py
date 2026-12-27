"""Fast, read-only serving path for the hosted dashboard."""
import hashlib
import json

import numpy as np
import pandas as pd

from config import ARTIFACTS, MATCHES, TARGET, TEAM_A, TEAM_B, VENUE

NATIVE_MODEL = ARTIFACTS / "model.ubj"

def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_dashboard_data():
    """Load only small, verified CSV/JSON artifacts; no ML imports or training."""
    report = json.loads((ARTIFACTS / "report.json").read_text(encoding="utf-8"))
    if file_digest(MATCHES) != report["data_sha256"]:
        raise ValueError("The match dataset has changed since training. Retrain and export before deploying.")
    matches = pd.read_csv(MATCHES, dtype=str, keep_default_na=False)
    matches["date"] = pd.to_datetime(matches.date, format="%Y-%m-%d").dt.date
    if len(matches) != report["match_count"]:
        raise ValueError("Dataset row count does not match the training report.")
    if (matches.date >= TARGET).any():
        raise ValueError("The dataset includes results on or after the prediction date.")
    forecast = json.loads((ARTIFACTS / "prediction.json").read_text(encoding="utf-8"))
    if (forecast.get("team_a"), forecast.get("team_b"), forecast.get("venue"), forecast.get("date")) != (TEAM_A, TEAM_B, VENUE, str(TARGET)):
        raise ValueError("The saved forecast does not match the configured fixture.")
    if forecast.get("data_sha256") != report["data_sha256"] or forecast.get("selected_model") != report["selected_model"]:
        raise ValueError("The saved forecast does not match the training report. Regenerate the forecast.")
    if not (0 <= forecast["probability_a"] <= 1 and 0 <= forecast["probability_b"] <= 1 and abs(forecast["probability_a"] + forecast["probability_b"] - 1) < 1e-7):
        raise ValueError("Invalid saved forecast probabilities.")
    return {
        "report": report, "forecast": forecast, "matches": matches,
        "metrics": pd.read_csv(ARTIFACTS / "metrics.csv"),
        "importance": pd.read_csv(ARTIFACTS / "importance.csv"),
        "test_predictions": pd.read_csv(ARTIFACTS / "test_predictions.csv"),
    }

class NativeXGB:
    def __init__(self, model_path):
        import xgboost as xgb
        self.booster = xgb.Booster(params={"nthread": 1})
        self.booster.load_model(str(model_path))
        self.booster.set_param({"nthread": 1, "device": "cpu"})

    def predict_proba(self, features):
        p = self.booster.inplace_predict(features)
        return np.column_stack((1-p,p))

def load_scenario_model(report):
    """Use the native XGBoost artifact, not a pickled sklearn object on Cloud."""
    if report["selected_model"] == "XGBoost":
        if not NATIVE_MODEL.exists() or file_digest(NATIVE_MODEL) != report.get("native_model_sha256"):
            raise ValueError("Native model missing or does not match its training report.")
        return NativeXGB(NATIVE_MODEL)
    # Other candidates are supported by the offline training dependencies.
    from predict import load
    bundle, _ = load()
    return bundle["model"]
