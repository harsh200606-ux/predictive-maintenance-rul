"""Prediction code shared by training and the app."""
import numpy as np
import pandas as pd

from src.config import RUL_CAP


def predict_rul(model, features: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Predict with a fixed column order and keep RUL in a valid range."""
    return np.clip(model.predict(features[columns]), 0, RUL_CAP)

def load_artifacts():
    """Load the saved model and its metadata."""
    import json

    import joblib

    from src.config import MODELS_DIR

    model = joblib.load(MODELS_DIR / "model.joblib")
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    return model, metadata