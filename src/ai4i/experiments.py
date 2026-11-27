"""Predeclared feature/balancing ablation and ordered hold-out sensitivity."""
from pathlib import Path
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from joblib import parallel_config
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate
from threadpoolctl import threadpool_limits
from .config import N_JOBS, SEED
from .evaluation import calculate_metrics
from .preprocessing import make_pipeline
from .training import cv_scheme

def run_controlled_experiments(context, X, y, output_dir):
    out = Path(output_dir); rows = []
    estimator = clone(context["models"][context["winner"]].named_steps["model"])
    settings = [("Ham özellikler / dengeleme yok", False, False),
                ("Yeni özellikler / dengeleme yok", True, False),
                ("Yeni özellikler / dengeleme var", True, True)]
    for label, engineering, balance in settings:
        pipe = make_pipeline(clone(estimator), balance=balance, engineering=engineering)
        with parallel_config(backend="threading"), threadpool_limits(limits=1):
            cv = cross_validate(pipe, context["X_train"], context["y_train"], cv=cv_scheme(), n_jobs=N_JOBS,
                scoring={"F1": "f1", "Recall": "recall", "AP": "average_precision"}, error_score="raise")
        rows.append({"Experiment": label, "Model": context["winner"], "CV_F1": cv["test_F1"].mean(),
            "CV_F1_std": cv["test_F1"].std(), "CV_Recall": cv["test_Recall"].mean(), "CV_AP": cv["test_AP"].mean()})
    ablation = pd.DataFrame(rows); ablation.to_csv(out / "controlled_experiments.csv", index=False)
    ordered = make_pipeline(RandomForestClassifier(n_estimators=150, max_depth=None, min_samples_leaf=1,
        random_state=SEED, n_jobs=1), balance=False)
    with threadpool_limits(limits=1):
        ordered.fit(X.iloc[:8000], y.iloc[:8000])
    result = calculate_metrics(y.iloc[8000:], ordered.predict(X.iloc[8000:]), ordered.predict_proba(X.iloc[8000:])[:,1])
    result.update({"train_rows": "first 8000", "test_rows": "last 2000", "tuned": False,
        "train_failures": int(y.iloc[:8000].sum()), "test_failures": int(y.iloc[8000:].sum()),
        "purpose": "Order-dependence sensitivity; not a real time-series forecast"})
    pd.Series(result).to_json(out / "ordered_holdout.json", force_ascii=False, indent=2)
    return ablation, result
