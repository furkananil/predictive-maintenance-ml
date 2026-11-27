"""Deterministic per-row feature transformations."""
import numpy as np
import pandas as pd
from .config import ENGINEERED_FEATURES, NUMERIC_FEATURES

def engineer_features(X: pd.DataFrame, enabled: bool = True) -> pd.DataFrame:
    result = X.copy()
    if enabled:
        result[ENGINEERED_FEATURES[0]] = result["Process temperature [K]"] - result["Air temperature [K]"]
        result[ENGINEERED_FEATURES[1]] = result["Torque [Nm]"] * result["Rotational speed [rpm]"] * 2 * np.pi / 60
    return result
