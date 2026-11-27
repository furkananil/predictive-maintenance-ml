"""Leakage-safe preprocessing and imbalanced-learn model pipeline."""
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from .config import ENGINEERED_FEATURES, NUMERIC_FEATURES, SEED
from .feature_engineering import engineer_features

def make_pipeline(estimator, balance: bool = True, engineering: bool = True):
    numeric = NUMERIC_FEATURES + (ENGINEERED_FEATURES if engineering else [])
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ["Type"]),
    ], remainder="drop")
    return Pipeline([
        ("features", FunctionTransformer(engineer_features, kw_args={"enabled": engineering}, validate=False)),
        ("preprocess", preprocessing),
        ("sample", RandomOverSampler(random_state=SEED) if balance else "passthrough"),
        ("model", estimator),
    ])
