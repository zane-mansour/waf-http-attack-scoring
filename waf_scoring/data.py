from pathlib import Path

import pandas as pd

LABEL_NAMES = ["normal", "sqli", "xss", "ssrf", "ssti", "lfi", "traversal"]
REQUIRED_COLUMNS = {"request", "label"}


def load_split(data_dir: str | Path, split: str) -> pd.DataFrame:
    """Load one provided parquet split and validate its schema."""
    path = Path(data_dir) / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run download_data.py first.")
    df = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df["request"].isna().any():
        raise ValueError("request column contains nulls")
    if not df["label"].between(0, len(LABEL_NAMES) - 1).all():
        raise ValueError("label outside known class range")
    return df


def add_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with y=0 for normal requests and y=1 for attacks."""
    out = df.copy()
    out["y"] = (out["label"] != 0).astype(int)
    return out
