"""Leakage, shape and RUL checks."""
import pandas as pd

from src.data_loader import add_rul
from src.features import build_features, select_sensors


def test_rul_bounds(fake_data):
    out = add_rul(fake_data, cap=25)
    assert out["RUL"].between(0, 25).all()
    assert (out.groupby("unit_id")["RUL"].last() == 0).all()


def test_constant_sensor_dropped(fake_data):
    assert "sensor_1" not in select_sensors(fake_data)


def test_no_future_leakage(fake_data):
    sensors = select_sensors(fake_data)
    full = build_features(fake_data, sensors)
    for cutoff in (1, 7, 20):
        past = build_features(fake_data[fake_data["cycle"] <= cutoff], sensors)
        expected = full[full["cycle"] <= cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(past, expected)


def test_engines_are_independent(fake_data):
    sensors = select_sensors(fake_data)
    full = build_features(fake_data, sensors)
    alone = build_features(fake_data[fake_data["unit_id"] == 2], sensors)
    expected = full[full["unit_id"] == 2].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, expected)


def test_shape_and_no_missing_values(fake_data):
    sensors = select_sensors(fake_data)
    out = build_features(fake_data, sensors)
    assert out.shape == (len(fake_data), 2 + 10 * len(sensors))
    assert not out.isna().any().any()