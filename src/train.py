"""Compare models with grouped cross-validation and save the best."""
import json

import joblib
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import (CRITICAL_RUL, MODELS_DIR, RANDOM_STATE, RUL_CAP,
                        WARNING_RUL)
from src.data_loader import load_test, load_train
from src.evaluate import evaluate
from src.features import build_features, feature_columns, select_sensors
from src.predict import predict_rul

XGB_GRID = [
    {"max_depth": 3, "learning_rate": 0.05},
    {"max_depth": 5, "learning_rate": 0.05},
    {"max_depth": 3, "learning_rate": 0.02},
    {"max_depth": 5, "learning_rate": 0.02},
]


def make_xgb(params: dict, **extra) -> XGBRegressor:
    return XGBRegressor(subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                        random_state=RANDOM_STATE, n_jobs=-1, **params, **extra)


def make_baselines() -> dict:
    return {
        "dummy": DummyRegressor(),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=5, max_features=0.3,
            random_state=RANDOM_STATE, n_jobs=-1),
    }


def fold_data(train, fit_idx, val_idx):
    """Choose sensors on the fitting engines only, then build features."""
    fit, val = train.iloc[fit_idx], train.iloc[val_idx]
    sensors = select_sensors(fit)
    x_fit = build_features(fit, sensors)
    x_val = build_features(val, sensors)
    cols = feature_columns(x_fit)
    return fit, val, x_fit, x_val, cols


def fit_xgb_early_stop(params, x, y, groups):
    """Early stopping uses its own engines, not the scoring fold."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15,
                                 random_state=RANDOM_STATE)
    a, b = next(splitter.split(x, y, groups))
    model = make_xgb(params, n_estimators=3000, early_stopping_rounds=50)
    model.fit(x.iloc[a], y.iloc[a], eval_set=[(x.iloc[b], y.iloc[b])],
              verbose=False)
    return model


def cross_validate(train):
    names = list(make_baselines()) + [f"xgb_{i}" for i in range(len(XGB_GRID))]
    oof = {name: np.zeros(len(train)) for name in names}
    rounds = {i: [] for i in range(len(XGB_GRID))}
    folds = GroupKFold(n_splits=5).split(train, groups=train["unit_id"])

    for number, (fit_idx, val_idx) in enumerate(folds, 1):
        print(f"Fold {number}/5")
        fit, val, x_fit, x_val, cols = fold_data(train, fit_idx, val_idx)
        for name, model in make_baselines().items():
            model.fit(x_fit[cols], fit["RUL"])
            oof[name][val_idx] = predict_rul(model, x_val, cols)
        for i, params in enumerate(XGB_GRID):
            model = fit_xgb_early_stop(params, x_fit[cols],
                                       fit["RUL"].reset_index(drop=True),
                                       x_fit["unit_id"])
            rounds[i].append(model.best_iteration + 1)
            oof[f"xgb_{i}"][val_idx] = predict_rul(model, x_val, cols)

    scores = {n: evaluate(train["RUL"], p) for n, p in oof.items()}
    return scores, rounds


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    train = load_train()
    cv, rounds = cross_validate(train)

    best_i = min(range(len(XGB_GRID)), key=lambda i: cv[f"xgb_{i}"]["rmse"])
    cv_scores = {n: cv[n] for n in make_baselines()}
    cv_scores["xgboost"] = cv[f"xgb_{best_i}"]

    sensors = select_sensors(train)
    x_train = build_features(train, sensors)
    cols = feature_columns(x_train)
    models = make_baselines()
    models["xgboost"] = make_xgb(
        XGB_GRID[best_i], n_estimators=int(np.median(rounds[best_i])))

    test, final_rul = load_test()
    last = build_features(test, sensors).groupby("unit_id").tail(1)
    truth = final_rul.loc[last["unit_id"]].to_numpy()

    results, predictions = {}, {}
    for name, model in models.items():
        model.fit(x_train[cols], train["RUL"])
        predictions[name] = predict_rul(model, last, cols)
        results[name] = {
            "cv": cv_scores[name],
            "test_uncapped": evaluate(truth, predictions[name]),
            "test_capped": evaluate(truth.clip(max=RUL_CAP), predictions[name]),
        }

    # Choose by CV only; tree models so SHAP's TreeExplainer works
    best = min(["random_forest", "xgboost"], key=lambda n: cv_scores[n]["rmse"])

    joblib.dump(models[best], MODELS_DIR / "model.joblib", compress=3)
    metadata = {"model": best, "sensors": sensors, "features": cols,
                "rul_cap": RUL_CAP, "warning": WARNING_RUL,
                "critical": CRITICAL_RUL}
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (MODELS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    out = last[["unit_id", "cycle"]].assign(actual=truth,
                                            predicted=predictions[best])
    out.to_csv(MODELS_DIR / "test_predictions.csv", index=False)

    print(f"\n{'model':15}{'CV RMSE':>10}{'Test RMSE':>11}{'Test NASA':>11}")
    for name, r in results.items():
        print(f"{name:15}{r['cv']['rmse']:10.2f}"
              f"{r['test_capped']['rmse']:11.2f}"
              f"{r['test_capped']['nasa_score']:11.0f}")
    print("Saved model:", best)


if __name__ == "__main__":
    main()