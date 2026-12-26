"""Load C-MAPSS FD001 and build the RUL target."""
import pandas as pd

from src.config import COLUMNS, RAW_DIR, RUL_CAP


def load_raw(filename: str) -> pd.DataFrame:
    """Read a space-separated C-MAPSS file, sorted by engine and cycle."""
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src.download_data first.")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)


def add_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Add capped RUL to run-to-failure (training) data."""
    out = df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    out["RUL"] = (max_cycle - out["cycle"]).clip(upper=cap)
    return out


def load_train() -> pd.DataFrame:
    return add_rul(load_raw("train_FD001.txt"))


def load_test() -> tuple[pd.DataFrame, pd.Series]:
    """Return test telemetry and the true final RUL indexed by unit_id."""
    test = load_raw("test_FD001.txt")
    rul = pd.read_csv(RAW_DIR / "RUL_FD001.txt", sep=r"\s+", header=None)[0]
    units = sorted(test["unit_id"].unique())
    if len(units) != len(rul):
        raise ValueError("RUL file does not match the number of test engines.")
    rul.index = pd.Index(units, name="unit_id")
    return test, rul.rename("RUL")


if __name__ == "__main__":
    train = load_train()
    test, final_rul = load_test()
    print("Train:", train.shape, "engines:", train["unit_id"].nunique())
    print("Test:", test.shape, "engines:", test["unit_id"].nunique())