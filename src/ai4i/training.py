"""Train/test split, stratified CV, model search, and artifact recording."""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
from .config import N_JOBS, SEED
from .evaluation import calculate_metrics
from .models import model_specs

def cv_scheme():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def split_data(X, y):
    tr, te = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    return {"X_train": X.iloc[tr], "X_test": X.iloc[te], "y_train": y.iloc[tr], "y_test": y.iloc[te],
            "train_idx": tr, "test_idx": te,
            "split_meta": {"seed": SEED, "train_n": len(tr), "test_n": len(te), "shared_indices": len(set(tr)&set(te)),
                "train_counts": {str(k): int(v) for k,v in y.iloc[tr].value_counts().items()},
                "test_counts": {str(k): int(v) for k,v in y.iloc[te].value_counts().items()},
                "split": "Stratified hold-out 80/20; training-only StratifiedKFold 5",
                "feature_lag1_correlations": {c: float(X[c].autocorr(lag=1)) for c in X.select_dtypes(include=np.number)}}}

def tune_models(context, output_dir: str | Path):
    from imblearn.over_sampling import RandomOverSampler
    from .preprocessing import make_pipeline
    out = Path(output_dir); (out / "search_logs").mkdir(parents=True, exist_ok=True)
    Xtr, Xte, ytr, yte = (context[k] for k in ["X_train", "X_test", "y_train", "y_test"])
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    context["dummy_metrics"] = calculate_metrics(yte, dummy.predict(Xte), np.zeros(len(yte)))
    models, rows, configs = {}, [], {}
    for name, (estimator, grid) in model_specs().items():
        pipe = make_pipeline(clone(estimator), balance=False, engineering=True)
        params = dict(grid); params["sample"] = ["passthrough", RandomOverSampler(random_state=SEED)]
        search = GridSearchCV(pipe, params, scoring="f1", cv=cv_scheme(), n_jobs=N_JOBS,
                              return_train_score=True, refit=True, error_score="raise")
        start = time.perf_counter()
        with parallel_config(backend="threading"), threadpool_limits(limits=1):
            search.fit(Xtr, ytr)
        elapsed = time.perf_counter() - start
        best = search.best_estimator_; pred = best.predict(Xte); scores = best.predict_proba(Xte)[:, 1]
        rows.append({"Model": name, "CV_F1": float(search.best_score_),
            "CV_Std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "Train_F1": float(__import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(ytr, best.predict(Xtr))),
            "CV_Train_F1": float(search.cv_results_["mean_train_score"][search.best_index_]),
            "Sampling": "RandomOverSampler" if best.named_steps["sample"] != "passthrough" else "Yok",
            "Search_seconds": elapsed, "Candidates": len(search.cv_results_["params"]), **calculate_metrics(yte, pred, scores)})
        models[name] = best
        configs[name] = {k: ("RandomOverSampler" if isinstance(v, RandomOverSampler) else v) for k,v in search.best_params_.items()}
        cv_frame = pd.DataFrame(search.cv_results_); cv_frame["params"] = cv_frame["params"].map(str)
        cv_frame.to_csv(out / "search_logs" / f"{name.lower().replace(' ', '_')}.csv", index=False)
    table = pd.DataFrame(rows).sort_values(["CV_F1", "Model"], ascending=[False, True]).reset_index(drop=True)
    table.to_csv(out / "model_comparison.csv", index=False)
    (out / "best_parameters.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    context.update({"models": models, "comparison": table, "winner": table.iloc[0]["Model"], "best_configs": configs})
    return table
