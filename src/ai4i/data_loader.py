"""Load the supplied CSV, verify its identity, and prepare model columns."""
import hashlib
from pathlib import Path
import pandas as pd
from .config import BASE_FEATURES, DEFAULT_DATA, SOURCE_PAGE, SOURCE_SHA256, SOURCE_URL, TARGET
from .data_validation import summarize_quality, validate_schema

def load_data(path: str | Path = DEFAULT_DATA, verify_hash: bool = True):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}. See README for the official UCI source.")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if verify_hash and digest != SOURCE_SHA256:
        raise ValueError("CSV SHA-256 does not match the referenced AI4I source file.")
    frame = pd.read_csv(path)
    validate_schema(frame, expected_rows=10000 if verify_hash else None)
    metadata = summarize_quality(frame)
    metadata.update({"source_url": SOURCE_URL, "source_page": SOURCE_PAGE, "sha256_csv": digest})
    return frame, metadata

def prepare_data(frame: pd.DataFrame):
    """Whitelist predictors; identifiers, target and failure modes are excluded."""
    validate_schema(frame)
    X = frame[BASE_FEATURES].copy()
    for column in BASE_FEATURES[1:]:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    X["Type"] = X["Type"].astype(object)
    return X, frame[TARGET].astype(int).copy()
