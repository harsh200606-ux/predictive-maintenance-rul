"""SHAP explanations, grouped by sensor."""
import sys

import numpy as np
import pandas as pd
import shap


def sensor_of(column: str) -> str:
    """'sensor_11_mean_15' -> 'sensor_11'."""
    return "_".join(column.split("_")[:2])


def shap_table(explainer, features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One SHAP column per sensor, summed over its engineered features."""
    values = pd.DataFrame(explainer.shap_values(features[columns]),
                          columns=columns, index=features.index)
    return values.T.groupby(sensor_of).sum().T


def top_drivers(explainer, row: pd.DataFrame, columns: list[str], n: int = 5) -> pd.Series:
    """Sensors pushing one prediction down the most, in cycles."""
    impact = shap_table(explainer, row, columns).iloc[0]
    return impact[impact < 0].sort_values().head(n)


def global_importance(explainer, features: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Average absolute impact of each sensor across many rows."""
    table = shap_table(explainer, features, columns)
    return table.abs().mean().sort_values(ascending=False)


def main() -> None:
    from src.data_loader import load_test
    from src.features import build_features
    from src.predict import load_artifacts, predict_rul

    unit = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    model, meta = load_artifacts()
    test, _ = load_test()
    features = build_features(test[test["unit_id"] == unit], meta["sensors"])
    if features.empty:
        sys.exit(f"No engine {unit}")

    row = features.tail(1)
    explainer = shap.TreeExplainer(model)
    rul = predict_rul(model, row, meta["features"])[0]
    average = np.ravel(explainer.expected_value)[0]

    print(f"Engine {unit}, cycle {int(row['cycle'].iloc[0])}")
    print(f"Predicted RUL: {rul:.1f} (model average: {average:.1f})")
    for sensor, value in top_drivers(explainer, row, meta["features"]).items():
        print(f"  {sensor} lowered the estimate by {-value:.1f} cycles")


if __name__ == "__main__":
    main()