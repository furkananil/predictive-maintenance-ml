"""Source schema and quality validation, kept separate from model inputs."""
import pandas as pd
from .config import BASE_FEATURES, FAILURE_MODES, NUMERIC_FEATURES, TARGET

def validate_schema(frame: pd.DataFrame, expected_rows: int | None = None) -> None:
    required = set(BASE_FEATURES + [TARGET])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows; received {len(frame)}")
    if frame[TARGET].isna().any() or not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must be non-null and binary (0/1).")

def summarize_quality(frame: pd.DataFrame) -> dict:
    numeric = frame[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
    iqr = q3 - q1
    mode_or = frame[FAILURE_MODES].max(axis=1) if set(FAILURE_MODES).issubset(frame.columns) else None
    return {
        "rows": int(len(frame)), "raw_columns": list(frame.columns),
        "missing_cells": int(frame.isna().sum().sum()), "duplicate_full_rows": int(frame.duplicated().sum()),
        "duplicate_predictor_rows": int(frame[BASE_FEATURES].duplicated().sum()),
        "class_counts": {str(k): int(v) for k, v in frame[TARGET].value_counts().sort_index().items()},
        "failure_percent": float(frame[TARGET].mean() * 100),
        "nonpositive_speed": int((numeric["Rotational speed [rpm]"] <= 0).sum()),
        "negative_torque": int((numeric["Torque [Nm]"] < 0).sum()),
        "negative_wear": int((numeric["Tool wear [min]"] < 0).sum()),
        "iqr_outlier_counts": {k: int(v) for k, v in ((numeric < q1 - 1.5*iqr) | (numeric > q3 + 1.5*iqr)).sum().items()},
        "failure_mode_or_disagrees_with_target": int((mode_or != frame[TARGET]).sum()) if mode_or is not None else None,
        "target_positive_without_mode": int(((frame[TARGET] == 1) & (mode_or == 0)).sum()) if mode_or is not None else None,
        "target_negative_with_mode": int(((frame[TARGET] == 0) & (mode_or == 1)).sum()) if mode_or is not None else None,
    }
