"""Shared, explicit project configuration."""
from pathlib import Path

SEED = 42
N_JOBS = 2
TARGET = "Machine failure"
SOURCE_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
SOURCE_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
NUMERIC_FEATURES = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
BASE_FEATURES = ["Type", *NUMERIC_FEATURES]
ENGINEERED_FEATURES = ["Sicaklik farki [K]", "Mekanik guc [W]"]
FORBIDDEN_FEATURES = {"UDI", "UID", "Product ID", TARGET, "TWF", "HDF", "PWF", "OSF", "RNF"}
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
PRETTY_NAMES = {
    "Air temperature [K]": "Hava sıcaklığı (K)", "Process temperature [K]": "İşlem sıcaklığı (K)",
    "Rotational speed [rpm]": "Devir (rpm)", "Torque [Nm]": "Tork (Nm)",
    "Tool wear [min]": "Takım aşınması (dk)", "Type": "Ürün tipi",
    "Sicaklik farki [K]": "Sıcaklık farkı (K)", "Mekanik guc [W]": "Mekanik güç (W)",
    "Machine failure": "Failure",
}
FEATURE_UNITS = {
    "Air temperature [K]": "K", "Process temperature [K]": "K",
    "Rotational speed [rpm]": "rpm", "Torque [Nm]": "Nm",
    "Tool wear [min]": "min", "Sicaklik farki [K]": "K",
    "Mekanik guc [W]": "W",
}
DEFAULT_DATA = Path("data/raw/ai4i2020.csv")
OUTPUT_DIR = Path("outputs")
