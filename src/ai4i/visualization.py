"""Academic report plots built only from source data and recorded run outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (average_precision_score, precision_recall_curve,
    roc_auc_score, roc_curve)
from .config import ENGINEERED_FEATURES, FEATURE_UNITS, NUMERIC_FEATURES, PRETTY_NAMES, TARGET, SEED
from .evaluation import calculate_metrics
from .feature_engineering import engineer_features

PALETTE = {"Normal": "#397B93", "Failure": "#D76541", "No Failure": "#397B93",
    "Gradient Boosting": "#D76541", "Random Forest": "#275D7A"}

def _save(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=300)
    plt.close(fig)

def _label(column):
    name = PRETTY_NAMES.get(column, column)
    unit = FEATURE_UNITS.get(column)
    return f"{name} ({unit})" if unit and f"({unit})" not in name else name

def _theme():
    sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans", font_scale=.95)
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False})

def _save_captioned(fig, figures, captions, filename, question, source, section):
    _save(fig, figures / filename)
    captions[filename] = {"caption": question, "data": source, "report_section": section,
        "resolution_dpi": 300}

def _target_plot(data, figures, captions):
    counts = data[TARGET].value_counts().reindex([0, 1], fill_value=0)
    names = ["Normal", "Failure"]; total = counts.sum()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(names, counts.values, color=[PALETTE["Normal"], PALETTE["Failure"]], width=.6)
    ax.set_ylabel("Records"); ax.set_title("Target distribution and class imbalance")
    ax.set_ylim(0, max(counts.values)*1.18)
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
            f"{count:,}\n{count/total:.2%}", ha="center", va="bottom", fontsize=10)
    _save_captioned(fig, figures, captions, "target_distribution.png",
        f"The dataset contains {counts.iloc[1]:,} failures ({counts.iloc[1]/total:.2%}) and {counts.iloc[0]:,} normal records, highlighting the class imbalance.",
        "Full source CSV; descriptive class counts only.", "Data and class balance")

def _class_feature_plots(data, context, figures, captions):
    train = context["X_train"].copy(); train["Class"] = context["y_train"].map({0:"Normal", 1:"Failure"})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    for ax, col in zip(axes.flat, NUMERIC_FEATURES):
        sns.histplot(data=train, x=col, hue="Class", stat="density", common_norm=False,
            element="step", fill=False, bins=28, palette=PALETTE, ax=ax)
        ax.set_title(_label(col)); ax.set_xlabel(_label(col)); ax.set_ylabel("Density")
    axes.flat[-1].remove(); fig.suptitle("Sensor distributions by class (training partition)", y=1.01)
    _save_captioned(fig, figures, captions, "classwise_feature_distributions.png",
        "Density distributions compare failure and normal training records for all five measured numeric inputs.",
        "Stratified training split only; no test records used to fit or tune models.", "Exploratory analysis")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, col in zip(axes.flat, NUMERIC_FEATURES):
        sns.boxplot(data=train, x="Class", y=col, hue="Class", order=["Normal", "Failure"],
            hue_order=["Normal", "Failure"], dodge=False, legend=False, palette=PALETTE, showfliers=True, flierprops={"markersize":2.2,"alpha":.35}, ax=ax)
        ax.set_title(_label(col)); ax.set_xlabel(""); ax.set_ylabel(_label(col))
    axes.flat[-1].remove(); fig.suptitle("Class-wise sensor range and outliers (training partition)", y=1.01)
    _save_captioned(fig, figures, captions, "classwise_feature_boxplots.png",
        "Boxplots compare medians, spread, and observed outliers by target class; outliers are displayed rather than removed.",
        "Stratified training split; raw sensor measurements.", "Exploratory analysis")

def _engineered_and_correlation(context, figures, captions):
    Xeng = engineer_features(context["X_train"])
    Xeng["Class"] = context["y_train"].map({0:"Normal",1:"Failure"})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, col in zip(axes, ENGINEERED_FEATURES):
        sns.histplot(data=Xeng, x=col, hue="Class", stat="density", common_norm=False,
            element="step", fill=False, bins=28, palette=PALETTE, ax=ax)
        ax.set_title(_label(col)); ax.set_xlabel(_label(col)); ax.set_ylabel("Density")
    fig.suptitle("Engineered feature distributions by class")
    _save_captioned(fig, figures, captions, "engineered_feature_distributions.png",
        "Temperature difference and mechanical power distributions are compared by target class.",
        "Deterministic features computed from training partition sensor values.", "Feature engineering")

    corr = Xeng.drop(columns="Class").select_dtypes(include="number").copy()
    corr["Machine failure"] = context["y_train"]
    labels = ["Temperature (K)", "Process temperature (K)", "Speed (rpm)", "Torque (Nm)",
        "Wear (min)", "Temperature difference (K)", "Mechanical power (W)", "Failure target"]
    corr.columns = labels
    fig, ax = plt.subplots(figsize=(10.4, 8.3))
    sns.heatmap(corr.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1,
        square=True, linewidths=.35, cbar_kws={"label":"Pearson correlation"}, annot_kws={"size":8}, ax=ax)
    ax.set_title("Correlations among training predictors, engineered features, and target")
    _save_captioned(fig, figures, captions, "correlation_heatmap.png",
        "The training-only heatmap includes both deterministic engineered features and the failure target; high correlations indicate redundancy, not causality.",
        "Training partition only.", "Exploratory analysis and feature engineering")

def _sampling_plot(context, figures, captions):
    from imblearn.over_sampling import RandomOverSampler
    _, balanced = RandomOverSampler(random_state=SEED).fit_resample(context["X_train"], context["y_train"])
    before = context["y_train"].value_counts().reindex([0,1],fill_value=0)
    after = pd.Series(balanced).value_counts().reindex([0,1],fill_value=0)
    fig, ax = plt.subplots(figsize=(7.5,4.2)); x=np.arange(2); width=.34
    ax.bar(x-width/2,before.values,width,label="Original training fold",color="#397B93")
    ax.bar(x+width/2,after.values,width,label="After resampling",color="#D76541")
    ax.set_xticks(x,["Normal","Failure"]); ax.set_ylabel("Training examples")
    ax.set_title("Training-only RandomOverSampler illustration"); ax.legend()
    _save_captioned(fig, figures, captions, "training_class_balance.png",
        "The chart illustrates the source balancing option on the training partition; the test set remains untouched and resampling occurs within CV training folds.",
        "Training labels; descriptive illustration of the candidate sampler.", "Preprocessing")

def _model_eval_plots(context, figures, captions):
    table=context["comparison"].copy(); models=context["models"]
    fig, axes=plt.subplots(1,2,figsize=(12,4.8))
    fpr_ax,pr_ax=axes
    for name,model in models.items():
        score=model.predict_proba(context["X_test"])[:,1]
        fpr,tpr,_=roc_curve(context["y_test"],score); auc=roc_auc_score(context["y_test"],score)
        fpr_ax.plot(fpr,tpr,label=f"{name} (AUC={auc:.3f})",linewidth=1.8)
        precision,recall,_=precision_recall_curve(context["y_test"],score)
        ap=average_precision_score(context["y_test"],score)
        pr_ax.plot(recall,precision,label=f"{name} (AP={ap:.3f})",linewidth=1.8)
    fpr_ax.plot([0,1],[0,1],"--",color="#777777",label="Chance")
    fpr_ax.set(xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1.02),title="ROC curves")
    fpr_ax.legend(fontsize=7.7,loc="lower right")
    pr_ax.axhline(context["y_test"].mean(),linestyle="--",color="#777777",label=f"Failure prevalence={context['y_test'].mean():.3f}")
    pr_ax.set(xlabel="Recall",ylabel="Precision",xlim=(0,1.02),ylim=(0,1.04),title="Precision–recall curves")
    pr_ax.legend(fontsize=7.7,loc="lower left")
    _save_captioned(fig,figures,captions,"roc_pr_curves.png",
        "ROC AUC and average precision are shown for the same independent test split. The PR panel includes the 3.4% failure-prevalence baseline, making minority-class performance visible.",
        "Predicted probabilities from the five tuned models on the untouched stratified test partition.","Model evaluation")

    metrics=[("Accuracy","Accuracy"),("Precision","Precision"),("Recall","Recall"),("F1","F1"),("AP","Average precision")]
    fig,axes=plt.subplots(1,2,figsize=(13,5),gridspec_kw={"width_ratios":[1.65,1]})
    left=table.set_index("Model")[["Accuracy","Precision","Recall","F1"]]
    left.plot.bar(ax=axes[0],color=["#A9C4CE","#397B93","#D76541","#275D7A"])
    axes[0].set_ylim(0,1.07);axes[0].set_ylabel("Score");axes[0].set_xlabel("");axes[0].set_title("Classification at fixed threshold 0.5")
    right=table.set_index("Model")[["AP","ROC_AUC"]].rename(columns={"AP":"Average precision","ROC_AUC":"ROC AUC"})
    right.plot.bar(ax=axes[1],color=["#D76541","#73A297"])
    axes[1].set_ylim(0,1.07);axes[1].set_ylabel("Score");axes[1].set_xlabel("");axes[1].set_title("Probability ranking metrics")
    axes[1].legend(fontsize=8)
    _save_captioned(fig,figures,captions,"model_performance_comparison.png",
        "Threshold-based classification metrics and ranking metrics are separated into panels to distinguish their interpretations.",
        "Model comparison table from the independent holdout.","Model evaluation")

    fig,ax=plt.subplots(figsize=(11,5)); x=np.arange(len(table));width=.2
    for i,(col,label,color) in enumerate([("Train_F1","Training F1","#A9C4CE"),("CV_Train_F1","Mean CV training F1","#73A297"),("CV_F1","CV validation F1","#275D7A"),("F1","Test F1","#D76541")]):
        yerr=table["CV_Std"] if col=="CV_F1" else None
        ax.bar(x+(i-1.5)*width,table[col],width,label=label,color=color,yerr=yerr,capsize=3)
    ax.set_xticks(x,table["Model"],rotation=15,ha="right");ax.set_ylim(0,1.12);ax.set_ylabel("Failure-class F1")
    ax.set_title("Training, cross-validation, and independent test F1");ax.legend(ncol=2,fontsize=8)
    _save_captioned(fig,figures,captions,"cv_train_test_f1.png",
        "Train, mean fold-training, mean validation, and holdout F1 differences help assess generalization; this plot alone does not establish overfitting.",
        "Tuning search CV results and independent test metrics.","Model evaluation")

    from sklearn.metrics import confusion_matrix
    fig,axes=plt.subplots(1,len(models),figsize=(3.4*len(models),3.7),squeeze=False)
    for ax,(name,model) in zip(axes[0],models.items()):
        matrix=confusion_matrix(context["y_test"],model.predict(context["X_test"]),labels=[0,1])
        sns.heatmap(matrix,annot=True,fmt="d",cmap="Blues",cbar=False,square=True,
            xticklabels=["Normal","Failure"],yticklabels=["Normal","Failure"],annot_kws={"size":10},ax=ax)
        ax.set_title(name,fontsize=9);ax.set_xlabel("Predicted");ax.set_ylabel("Actual")
        ax.text(.5,-.32,f"TN {matrix[0,0]}   FP {matrix[0,1]}\nFN {matrix[1,0]}   TP {matrix[1,1]}",
            transform=ax.transAxes,ha="center",va="top",fontsize=8)
    fig.subplots_adjust(bottom=.28,wspace=.3)
    _save_captioned(fig,figures,captions,"confusion_matrices.png",
        "Five model confusion matrices show all TN, FP, FN, and TP counts; false negatives are missed failures.",
        "Predictions at the fixed 0.5 threshold on the independent holdout.","Model evaluation")

def _feature_comparison(ablation,figures,captions):
    if ablation is None or not len(ablation): return
    frame=ablation.copy()
    frame["Short"]=["Raw features\nno sampling","Engineered features\nno sampling","Engineered features\nwith sampling"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    colors=["#A9C4CE","#275D7A","#D76541"]
    for ax,col,title in [(axes[0],"CV_F1","CV F1"),(axes[1],"CV_Recall","CV recall")]:
        ax.bar(frame["Short"],frame[col],color=colors)
        if col=="CV_F1" and "CV_F1_std" in frame:
            ax.errorbar(np.arange(len(frame)),frame[col],yerr=frame["CV_F1_std"],fmt="none",ecolor="#333333",capsize=4)
        ax.set_ylim(0,1.05);ax.set_ylabel("Score");ax.set_title(title);ax.tick_params(axis="x",labelsize=8)
    fig.suptitle(f"Feature engineering and resampling comparison ({frame['Model'].iloc[0]})")
    _save_captioned(fig,figures,captions,"feature_engineering_comparison.png",
        "Training-only CV results compare raw inputs, engineered inputs, and engineered inputs with oversampling; these ablations are not independently retuned.",
        "controlled_experiments.csv; five-fold CV on training partition.","Feature engineering and experiments")

def _tuning_plot(output_dir,figures,captions):
    folder=Path(output_dir)/"search_logs"; summaries=[]; top=[]
    for file in sorted(folder.glob("*.csv")):
        log=pd.read_csv(file)
        if "rank_test_score" not in log or "mean_test_score" not in log: continue
        log=log.sort_values(["rank_test_score","mean_test_score"],ascending=[True,False])
        best=log.iloc[0]
        summaries.append({"Model":file.stem.replace("_"," ").title(),"Best_CV_F1":float(best["mean_test_score"]),
            "CV_Std":float(best.get("std_test_score",np.nan)),"Candidates":int(len(log)),"Best_Params":str(best.get("params",""))})
        for rank,(_,row) in enumerate(log.head(3).iterrows(),start=1):
            top.append({"Model":file.stem.replace("_"," ").title(),"Top_rank":rank,
                "CV_F1":float(row["mean_test_score"]),"Params":str(row.get("params",""))})
    if not summaries:return None
    summary=pd.DataFrame(summaries).sort_values("Best_CV_F1",ascending=True)
    summary.to_csv(Path(output_dir)/"tuning_summary.csv",index=False)
    pd.DataFrame(top).to_csv(Path(output_dir)/"tuning_top_candidates.csv",index=False)
    fig,ax=plt.subplots(figsize=(10,5.5));bars=ax.barh(summary["Model"],summary["Best_CV_F1"],xerr=summary["CV_Std"],color="#275D7A",capsize=3)
    for bar,(_,row) in zip(bars,summary.iterrows()):
        ax.text(row.Best_CV_F1+.012,bar.get_y()+bar.get_height()/2,
            f"F1={row.Best_CV_F1:.3f} | {row.Candidates} candidates",va="center",fontsize=8)
    ax.set_xlim(0,max(.5,summary["Best_CV_F1"].max()+.2));ax.set_xlabel("Best mean CV F1")
    ax.set_title("Hyperparameter search summary")
    _save_captioned(fig,figures,captions,"hyperparameter_search_summary.png",
        "Each bar gives the best mean CV F1 among the recorded grid candidates; exact selected parameters and top candidates are saved in adjacent CSV summaries.",
        "Per-model GridSearchCV logs in search_logs/.","Model selection")
    return summary

def _error_plot(context,figures,captions,output_dir):
    name=context["winner"];model=context["models"][name];X=context["X_test"]
    pred=model.predict(X);score=model.predict_proba(X)[:,1];y=np.asarray(context["y_test"])
    kind=np.where((y==1)&(pred==0),"False negative — missed failure",
        np.where((y==0)&(pred==1),"False positive — false alarm",
        np.where((y==1)&(pred==1),"True positive","True negative")))
    report=X.copy();report["Actual"] = y;report["Predicted"] = pred;report["Failure_score"] = score;report["Case"] = kind
    report["Source_row"] = context["test_idx"]+1
    errors=report[report["Actual"]!=report["Predicted"]].sort_values(["Case","Failure_score"])
    errors.to_csv(Path(output_dir)/"error_analysis_cases.csv",index=False)
    order=["False negative — missed failure","False positive — false alarm"]
    counts=errors.groupby(["Type","Case"]).size().unstack(fill_value=0).reindex(columns=order,fill_value=0)
    fig,axes=plt.subplots(1,2,figsize=(12,5),gridspec_kw={"width_ratios":[1,1.5]})
    counts.plot.bar(ax=axes[0],color=["#B3261E","#E3A037"])
    axes[0].set_title("Misclassifications by product type");axes[0].set_ylabel("Test records");axes[0].set_xlabel("Type");axes[0].legend(fontsize=7)
    colors={"True negative":"#AABFC5","True positive":"#397B93","False positive — false alarm":"#E3A037","False negative — missed failure":"#B3261E"}
    for case in ["True negative","True positive",*order]:
        m=kind==case
        if np.any(m): axes[1].scatter(X.loc[m,"Tool wear [min]"],score[m],s=25 if "False" in case else 10,
            alpha=.85 if "False" in case else .2,label=case,c=colors[case],marker="X" if "False negative" in case else "o")
    axes[1].axhline(.5,color="#555555",linestyle="--",linewidth=1,label="Threshold 0.5")
    axes[1].set(xlabel="Tool wear (min)",ylabel="Predicted failure score",ylim=(-.03,1.03),title=f"Test errors and scores — {name}")
    axes[1].legend(fontsize=7,loc="best")
    fig.suptitle("Error analysis; missed failures are highlighted in red")
    _save_captioned(fig,figures,captions,"error_analysis.png",
        f"False negatives (red X) are missed failures and receive emphasis; the companion CSV lists all {len(errors)} false-positive and false-negative records.",
        "CV-selected model predictions and features from the untouched test partition.","Error analysis")

def _ordered_plot(context,ordered,figures,captions):
    random=context["comparison"].set_index("Model").loc["Random Forest"]
    metrics=["F1","Recall","Precision","AP","ROC_AUC"]
    vals=[random[m] for m in metrics]+[ordered[m] for m in metrics]
    labels=["F1","Recall","Precision","AP","ROC AUC"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    axes[0].bar(labels,vals[:5],color="#275D7A");axes[1].bar(labels,vals[5:],color="#D76541")
    axes[0].set_title("Random stratified holdout\nRF, n=2,000");axes[1].set_title("Ordered sensitivity holdout\nRF, last 2,000 rows")
    for ax in axes:ax.set_ylim(0,1.05);ax.tick_params(axis="x",rotation=25);ax.set_ylabel("Score")
    fig.suptitle("Row-order sensitivity analysis (not a time-series forecast)")
    _save_captioned(fig,figures,captions,"ordered_holdout_comparison.png",
        "Random and ordered holdout metrics for the same fixed Random Forest settings illustrate possible row-order sensitivity; ordered holdout is not a temporal forecast.",
        "Random-holdout model_comparison.csv and ordered_holdout.json.","Robustness and limitations")

def _product_type_plot(product_type_metrics,context,figures,captions):
    if product_type_metrics is None or not len(product_type_metrics):return
    counts=context["X_test"]["Type"].value_counts().sort_index();failures=context["y_test"].groupby(context["X_test"]["Type"]).sum().reindex(counts.index)
    frame=product_type_metrics.set_index("Type").reindex(counts.index)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.8),gridspec_kw={"width_ratios":[1,1.35]})
    axes[0].bar(counts.index,counts.values,color="#397B93",label="All test records")
    axes[0].bar(counts.index,failures.values,color="#D76541",label="Failures",width=.48)
    for x,(n,f) in enumerate(zip(counts.values,failures.values)):
        axes[0].text(x,n+8,f"n={n}\nfailures={int(f)}",ha="center",fontsize=8)
    axes[0].set_title("Test support and failure counts");axes[0].set_ylabel("Records");axes[0].legend(fontsize=8)
    frame[["Precision","Recall","F1"]].plot.bar(ax=axes[1],color=["#397B93","#D76541","#275D7A"])
    axes[1].set_ylim(0,1.08);axes[1].set_title(f"{context['winner']} performance by type");axes[1].set_ylabel("Score");axes[1].set_xlabel("")
    axes[1].set_xticklabels([f"{t}\nfailures={int(failures[t])}" for t in counts.index],rotation=0,fontsize=8)
    axes[1].legend(fontsize=8)
    _save_captioned(fig,figures,captions,"product_type_analysis.png",
        "Support and failure counts accompany per-type metrics. Low positive support (especially type H) is explicitly shown; subgroup scores should not be generalized from a few failures.",
        "product_type_metrics.csv and the independent holdout labels.","Subgroup evaluation")

def generate_report_figures(data,context,output_dir,ablation=None,ordered=None,product_type_metrics=None):
    """Generate the complete requested figure set without altering model outputs."""
    output=Path(output_dir);figures=output/"figures";figures.mkdir(parents=True,exist_ok=True)
    _theme();captions={}
    _target_plot(data,figures,captions)
    _class_feature_plots(data,context,figures,captions)
    _engineered_and_correlation(context,figures,captions)
    _sampling_plot(context,figures,captions)
    _model_eval_plots(context,figures,captions)
    _feature_comparison(ablation,figures,captions)
    _tuning_plot(output,figures,captions)
    _error_plot(context,figures,captions,output)
    if ordered is not None:_ordered_plot(context,ordered,figures,captions)
    _product_type_plot(product_type_metrics,context,figures,captions)
    for filename, model, method in [("permutation_importance_random_forest.png", "Random Forest", "Permutation importance"), ("permutation_importance_gradient_boosting.png", "Gradient Boosting", "Permutation importance"), ("shap_summary_random_forest.png", "Random Forest", "SHAP beeswarm"), ("shap_summary_gradient_boosting.png", "Gradient Boosting", "SHAP beeswarm")]:
        if (figures / filename).exists():
            captions[filename] = {"caption": f"{method} for {model}; contributions describe model behavior, not causality.", "data": "Untouched test partition; SHAP uses 300 stratified rows and a 100-row training background.", "report_section": "Explainability", "resolution_dpi": 300}
    (output/"figure_captions.json").write_text(json.dumps(captions,indent=2,ensure_ascii=False),encoding="utf-8")
    return captions
