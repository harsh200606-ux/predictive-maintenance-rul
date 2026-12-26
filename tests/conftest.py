"""Small fake engine data so tests run without the NASA files."""
import numpy as np
import pandas as pd
import pytest

from src.config import COLUMNS


@pytest.fixture
def fake_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = []
    for unit in (1, 2, 3):
        df = pd.DataFrame(rng.normal(size=(40, len(COLUMNS))), columns=COLUMNS)
        df["unit_id"] = unit
        df["cycle"] = np.arange(1, 41)
        df["sensor_1"] = 518.67  # constant sensor
        frames.append(df)
    return pd.concat(frames, ignore_index=True)