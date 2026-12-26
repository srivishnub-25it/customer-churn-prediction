from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _downsample_roc(fpr: np.ndarray, tpr: np.ndarray, thresholds: np.ndarray, max_points: int = 80) -> List[Dict[str, float]]:
    if len(fpr) <= max_points:
        indices = np.arange(len(fpr))
    else:
        indices = np.unique(np.linspace(0, len(fpr) - 1, max_points, dtype=int))
    points = []
    for idx in indices:
        thr = float(thresholds[idx]) if idx < len(thresholds) and np.isfinite(thresholds[idx]) else 1.0
        points.append(
            {
                "fpr": round(float(fpr[idx]), 4),
                "tpr": round(float(tpr[idx]), 4),
                "threshold": round(thr, 4),
            }
        )
    return points


def evaluate_model(pipeline: Any, X_test: Any, y_test: Any, model_name: str) -> Dict[str, Any]:
    """Compute comprehensive evaluation metrics on the held-out stratified test set."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "roc_curve": _downsample_roc(fpr, tpr, thresholds),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Stay", "Churn"], output_dict=True, zero_division=0
        ),
    }


def extract_feature_importance(pipeline: Any, top_n: int = 15) -> List[Dict[str, Any]]:
    """Extract readable top feature importances/coefficients from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    raw_names = preprocessor.get_feature_names_out()

    def clean_name(name: str) -> str:
        name = name.replace("num__", "").replace("bin__", "").replace("cat__", "")
        return name.replace("_", " = ", 1) if any(
            name.startswith(prefix + "_")
            for prefix in [
                "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
                "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
                "PaperlessBilling", "PaymentMethod",
            ]
        ) else name

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        items = [
            {
                "feature": clean_name(str(n)),
                "raw_feature": str(n),
                "importance": round(float(val), 4),
                "direction": "impact",
            }
            for n, val in zip(raw_names, importances)
        ]
        items.sort(key=lambda x: x["importance"], reverse=True)
        return items[:top_n]

    if hasattr(classifier, "coef_"):
        coefs = classifier.coef_[0]
        items = [
            {
                "feature": clean_name(str(n)),
                "raw_feature": str(n),
                "importance": round(float(abs(val)), 4),
                "coefficient": round(float(val), 4),
                "direction": "increases_churn" if val >= 0 else "reduces_churn",
            }
            for n, val in zip(raw_names, coefs)
        ]
        items.sort(key=lambda x: x["importance"], reverse=True)
        return items[:top_n]

    return []


def save_evaluation_plots(model_results: List[Dict[str, Any]], feature_importances: List[Dict[str, Any]], selected_name: str, output_dir: Path) -> List[str]:
    """Generate Matplotlib/Seaborn evaluation plots and save PNG files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[str] = []

    sns.set_theme(style="whitegrid")

    # 1. Confusion Matrix Comparison
    fig, axes = plt.subplots(1, len(model_results), figsize=(6 * len(model_results), 4.8))
    if len(model_results) == 1:
        axes = [axes]
    for ax, res in zip(axes, model_results):
        mat = np.array(res["confusion_matrix"]["matrix"])
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Stay", "Pred Churn"],
            yticklabels=["Actual Stay", "Actual Churn"],
            ax=ax,
        )
        badge = " (Selected)" if res["model_name"] == selected_name else ""
        ax.set_title(f"{res['model_name']}{badge}\nF1={res['f1_score']:.3f} | AUC={res['roc_auc']:.3f}")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix_comparison.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    saved_files.append(str(cm_path))

    # 2. ROC Curve Comparison
    fig, ax = plt.subplots(figsize=(7, 5.2))
    palette = ["#4f46e5", "#0ea5e9", "#10b981"]
    for idx, res in enumerate(model_results):
        fpr = [p["fpr"] for p in res["roc_curve"]]
        tpr = [p["tpr"] for p in res["roc_curve"]]
        ax.plot(
            fpr,
            tpr,
            color=palette[idx % len(palette)],
            linewidth=2.2,
            label=f"{res['model_name']} (AUC = {res['roc_auc']:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison - Customer Churn Models")
    ax.legend(loc="lower right")
    plt.tight_layout()
    roc_path = output_dir / "roc_curve_comparison.png"
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)
    saved_files.append(str(roc_path))

    # 3. Top Feature Importances
    if feature_importances:
        top = list(reversed(feature_importances[:12]))
        fig, ax = plt.subplots(figsize=(8.2, 5.4))
        colors = [
            "#ef4444" if item.get("direction") == "increases_churn"
            else "#10b981" if item.get("direction") == "reduces_churn"
            else "#6366f1"
            for item in top
        ]
        ax.barh([i["feature"] for i in top], [i["importance"] for i in top], color=colors)
        ax.set_xlabel("Absolute Importance / Coefficient Magnitude")
        ax.set_title(f"Top Feature Drivers ({selected_name})")
        plt.tight_layout()
        fi_path = output_dir / "feature_importance.png"
        fig.savefig(fi_path, dpi=150)
        plt.close(fig)
        saved_files.append(str(fi_path))

    return saved_files
