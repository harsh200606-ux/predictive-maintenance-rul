"""Causal, per-engine time-series features."""
import pandas as pd

from src.config import SENSOR_COLS

WINDOWS = [5, 15, 30]
LAGS = [5, 15]
BASELINE_CYCLES = 10
MIN_SENSOR_STD = 0.01  # chosen for FD001's sensor scales


def select_sensors(train: pd.DataFrame) -> list[str]:
    """Pick informative sensors. Call this on training data only."""
    return [c for c in SENSOR_COLS if train[c].std() > MIN_SENSOR_STD]


def build_features(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Build features using only current and past rows of the same engine."""
    df = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    grouped = df.groupby("unit_id")[sensors]
    parts = [df[["unit_id", "cycle"] + sensors]]

    for window in WINDOWS:
        rolling = grouped.rolling(window, min_periods=1)
        mean = rolling.mean().reset_index(level=0, drop=True)
        std = rolling.std().reset_index(level=0, drop=True).fillna(0)
        parts.append(mean.add_suffix(f"_mean_{window}"))
        parts.append(std.add_suffix(f"_std_{window}"))

    first = grouped.transform("first")
    for lag in LAGS:
        lagged = grouped.shift(lag).fillna(first)
        parts.append((df[sensors] - lagged).add_suffix(f"_diff_{lag}"))

    # Early-life baseline: expands until cycle 10, then stays frozen
    early = df[sensors].where(df.groupby("unit_id").cumcount() < BASELINE_CYCLES)
    baseline = early.groupby(df["unit_id"]).expanding().mean()
    baseline = baseline.reset_index(level=0, drop=True).sort_index()
    parts.append((df[sensors] - baseline).add_suffix("_from_baseline"))

    return pd.concat(parts, axis=1)


def feature_columns(features: pd.DataFrame) -> list[str]:
    """Columns the model is allowed to see."""
    return [c for c in features.columns if c not in ("unit_id", "cycle")]


if __name__ == "__main__":
    from src.data_loader import load_train

    train = load_train()
    sensors = select_sensors(train)
    print("Sensors kept:", sensors)
    print("Feature table:", build_features(train, sensors).shape)