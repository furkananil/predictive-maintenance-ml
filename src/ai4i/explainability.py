"""Permutation importance and model-agnostic SHAP explanations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import parallel_config
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from .config import BASE_FEATURES, ENGINEERED_FEATURES, N_JOBS, NUMERIC_FEATURES, PRETTY_NAMES, SEED

def select_explanation_sample_indices(y, sample_size=300, seed=SEED):
    """Return exactly sample_size stratified positions (when the test set permits)."""
    size = min(int(sample_size), len(y))
    if size >= len(y):
        return np.arange(len(y))
    selected, _ = train_test_split(np.arange(len(y)), train_size=size, stratify=y, random_state=seed)
    return np.asarray(selected, dtype=int)

def _permutation_importance(model, X_test, y_test, name, output_dir):
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        result = permutation_importance(model, X_test, y_test, scoring="f1", n_repeats=10,
            random_state=SEED, n_jobs=N_JOBS)
    table = pd.DataFrame({"Feature": BASE_FEATURES, "Importance": result.importances_mean,
        "Std": result.importances_std}).sort_values("Importance", ascending=True)
    table.to_csv(output_dir / f"permutation_importance_{name}.csv", index=False)
    figures = output_dir / "figures"; figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.7))
    ax.barh(table["Feature"].map(lambda x: PRETTY_NAMES.get(x, x)), table["Importance"],
        xerr=table["Std"], color="#275D7A", capsize=3)
    ax.axvline(0, color="#555555", linewidth=.8)
    ax.set_xlabel("F1 decrease after feature permutation")
    ax.set_title(f"Permutation importance — {name.replace('_', ' ')}")
    fig.text(.01, .01, "Computed on the untouched test partition; importance is not causal.", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(figures / f"permutation_importance_{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return table

def _transformed(model, X):
    return model.named_steps["preprocess"].transform(
        model.named_steps["features"].transform(X))

def _display_features(model, X, selected):
    engineered = X.iloc[selected].copy()
    engineered[ENGINEERED_FEATURES[0]] = engineered["Process temperature [K]"] - engineered["Air temperature [K]"]
    engineered[ENGINEERED_FEATURES[1]] = engineered["Torque [Nm]"] * engineered["Rotational speed [rpm]"] * 2*np.pi/60
    numeric = engineered[NUMERIC_FEATURES + ENGINEERED_FEATURES].to_numpy()
    cat = model.named_steps["preprocess"].named_transformers_["categorical"].named_steps["onehot"]
    categories = cat.categories_[0]
    categorical = np.column_stack([(engineered["Type"] == value).astype(float) for value in categories])
    raw_names = NUMERIC_FEATURES + ENGINEERED_FEATURES + [f"Type_{value}" for value in categories]
    names = [PRETTY_NAMES.get(name, f"Product type {name.partition('_')[2]}" if name.startswith("Type_") else name)
        for name in raw_names]
    return np.column_stack([numeric, categorical]), names

def _shap_for_model(name, model, context, selected, background, transformed_test, output_dir):
    import shap
    feature_names = [v.split("__", 1)[-1] for v in model.named_steps["preprocess"].get_feature_names_out()]
    explainer = shap.PermutationExplainer(model.named_steps["model"].predict_proba,
        background, feature_names=feature_names, seed=SEED)
    with threadpool_limits(limits=1):
        explanation = explainer(transformed_test[selected],
            max_evals=5*(2*transformed_test.shape[1]+1), silent=True)
    values = explanation.values[:, :, 1] if explanation.values.ndim == 3 else explanation.values
    bases = explanation.base_values[:, 1] if explanation.base_values.ndim == 2 else explanation.base_values
    predictions = model.named_steps["model"].predict_proba(transformed_test[selected])[:, 1]
    error = float(np.max(np.abs(bases + values.sum(axis=1) - predictions)))
    if error > 1e-5:
        raise AssertionError(f"{name} SHAP additivity error exceeded tolerance: {error}")
    display_data, readable_names = _display_features(model, context["X_test"], selected)
    summary = shap.Explanation(values=values, base_values=bases, data=display_data,
        feature_names=readable_names)
    shap.plots.beeswarm(summary, max_display=min(12, len(readable_names)), show=False, plot_size=(10, 6))
    plt.title(f"SHAP summary — {name.replace('_', ' ')}\ncontribution to predicted failure score", fontsize=12)
    plt.xlabel("SHAP value (positive values raise the predicted failure score)")
    plt.savefig((output_dir / "figures") / f"shap_summary_{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    table = pd.DataFrame({"Feature": readable_names, "Mean_abs_SHAP": np.abs(values).mean(axis=0)})
    table.sort_values("Mean_abs_SHAP", ascending=False).to_csv(output_dir / f"shap_importance_{name}.csv", index=False)
    return {"model": name.replace("_", " "), "explained_n": int(len(selected)),
        "background_n": int(len(background)), "explainer": "PermutationExplainer on class probability; 5 forward/reverse rounds",
        "max_additivity_error": error, "summary_plot": f"figures/shap_summary_{name}.png"}

def explain_models(context, output_dir, shap_sample_size=300):
    """Explain Random Forest (preserved source choice) and the CV-selected model."""
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    models = {"random_forest": context["models"]["Random Forest"]}
    winner = context["winner"]
    models.setdefault(winner.lower().replace(" ", "_"), context["models"][winner])
    importance = {}
    for name, model in models.items():
        importance[name] = _permutation_importance(model, context["X_test"], context["y_test"], name, out)
    rf_table = importance["random_forest"].sort_values("Importance", ascending=False)
    rf_table.to_csv(out / "permutation_importance.csv", index=False)
    selected = select_explanation_sample_indices(context["y_test"], shap_sample_size, SEED)
    rf = models["random_forest"]
    transformed_train = _transformed(rf, context["X_train"])
    rng = np.random.default_rng(SEED)
    background_idx = rng.choice(len(transformed_train), size=min(100, len(transformed_train)), replace=False)
    background = transformed_train[background_idx]
    summaries = {}
    for name, model in models.items():
        transformed_test = _transformed(model, context["X_test"])
        summaries[name] = _shap_for_model(name, model, context, selected, background, transformed_test, out)
    shap_primary_key = winner.lower().replace(" ", "_")
    payload = {"explanation_models": summaries, "primary_model": winner,
        "preserved_reference_model": "Random Forest", "sample_size_requested": int(shap_sample_size),
        "explained_n": int(len(selected)), "background_n": int(len(background)),
        "note": "SHAP contributions describe model score behavior and are not causal. Random Forest analysis is retained for source continuity; primary SHAP follows the CV-selected model."}
    if payload["explained_n"] != min(shap_sample_size, len(context["y_test"])):
        raise AssertionError("SHAP metadata sample count does not match selected rows")
    (out / "shap_metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # Compatibility aliases retain the earlier RF filenames used by the first refactor.
    if shap_primary_key != "random_forest":
        import shutil
        shutil.copyfile(out / "figures" / "shap_summary_random_forest.png", out / "figures" / "shap_summary.png")
        importance["random_forest"].sort_values("Importance", ascending=False).to_csv(out / "shap_importance.csv", index=False)
    return payload
