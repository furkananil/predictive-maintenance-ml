"""Top-level project orchestration and reproducibility metadata."""
import json, platform
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from .config import BASE_FEATURES, DEFAULT_DATA, FORBIDDEN_FEATURES, OUTPUT_DIR, SEED
from .data_loader import load_data, prepare_data
from .evaluation import bootstrap_intervals, calculate_metrics
from .experiments import run_controlled_experiments
from .explainability import explain_models
from .training import split_data, tune_models
from .visualization import generate_report_figures

def run_project(data_path=DEFAULT_DATA, output_dir=OUTPUT_DIR, verify_hash=True):
    out = Path(output_dir); figs = out / "figures"; out.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    data, metadata = load_data(data_path, verify_hash=verify_hash)
    X, y = prepare_data(data)
    metadata["input_rows"] = len(data)
    (out / "data_quality.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    context = split_data(X, y)
    forbidden_overlap = sorted(set(context["X_train"].columns) & FORBIDDEN_FEATURES)
    assert not forbidden_overlap, f"Forbidden inputs reached model matrix: {forbidden_overlap}"
    assert context["split_meta"]["shared_indices"] == 0, "Train and test indices overlap"
    assert len(context["X_train"]) == 8000 and len(context["X_test"]) == 2000
    (out / "split_summary.json").write_text(json.dumps(context["split_meta"], indent=2, ensure_ascii=False), encoding="utf-8")
    tune_models(context, out)
    assert context["winner"] == context["comparison"].sort_values("CV_F1", ascending=False).iloc[0]["Model"]
    assert set(context["models"]) == {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "KNN"}
    ablation, ordered = run_controlled_experiments(context, X, y, out)
    (out / "ordered_holdout.json").write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    winner = context["models"][context["winner"]]
    pred = winner.predict(context["X_test"])
    confidence = bootstrap_intervals(context["y_test"], pred, seed=SEED)
    (out / "confidence_intervals.json").write_text(json.dumps(confidence, indent=2), encoding="utf-8")
    subgroup=[]
    for kind in sorted(context["X_test"]["Type"].unique()):
        mask = context["X_test"]["Type"] == kind
        subgroup.append({"Type": kind, "Support": int(mask.sum()), "Failures": int(context["y_test"][mask].sum()),
            **calculate_metrics(context["y_test"][mask], pred[mask], winner.predict_proba(context["X_test"][mask])[:,1])})
    pd.DataFrame(subgroup).to_csv(out / "product_type_metrics.csv", index=False)
    xai = explain_models(context, out, shap_sample_size=300)
    versions = {}
    from importlib.metadata import version
    for package in ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "shap", "matplotlib", "seaborn"]:
        try: versions[package] = version(package)
        except Exception: versions[package] = "not-installed"
    run = {"python": platform.python_version(), "versions": versions, "seed": SEED,
        "winner_by_training_cv": context["winner"], "selection_metric": "positive-class F1",
        "prediction_threshold": 0.5, "test_used_for_selection": False, "source_sha256": metadata["sha256_csv"],
        "rows": len(data), "five_fold_cv": True, "sampling_inside_cv": True,
        "forbidden_feature_overlap": sorted(set(BASE_FEATURES) & FORBIDDEN_FEATURES),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "xai_explanation_model": xai["primary_model"]}
    (out / "run_metadata.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    validation = {"forbidden_feature_overlap": forbidden_overlap,
        "train_test_indices_disjoint": context["split_meta"]["shared_indices"] == 0,
        "train_rows": len(context["X_train"]), "test_rows": len(context["X_test"]),
        "model_selected_by_training_cv_f1": context["winner"], "test_used_for_selection": False,
        "preprocessing_and_oversampling_inside_estimator_pipeline": all(
            list(model.named_steps) == ["features", "preprocess", "sample", "model"] for model in context["models"].values()),
        "target_rebuilt_from_failure_subtypes": False,
        "engineered_features_deterministic_rowwise": True,
        "shap_explained_n": xai["explained_n"], "shap_background_n": xai["background_n"]}
    assert validation["preprocessing_and_oversampling_inside_estimator_pipeline"]
    (out / "validation_summary.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8")
    captions = generate_report_figures(data, context, out, ablation, ordered, pd.DataFrame(subgroup))
    return {"context": context, "data_metadata": metadata, "ablation": ablation,
            "ordered_holdout": ordered, "confidence_intervals": confidence, "xai": xai,
            "run_metadata": run, "validation": validation, "figure_captions": captions}
