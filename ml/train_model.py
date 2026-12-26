from datetime import datetime, timezone
import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

# Support running as `python ml/train_model.py` or imported from backend
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config
from ml.model_evaluation import (
    evaluate_model,
    extract_feature_importance,
    save_evaluation_plots,
)
from ml.preprocessing import build_preprocessor, load_and_clean_dataset


def train_and_persist_models(
    dataset_path: Path = Config.DATASET_PATH,
    model_dir: Path = Config.MODEL_DIR,
    save_plots: bool = True,
) -> Dict[str, Any]:
    """Train Logistic Regression and Random Forest with leakage-free preprocessing, evaluate, and save."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ML] Loading dataset from {dataset_path} ...")
    _, X, y, inspection = load_and_clean_dataset(dataset_path)
    print(
        f"[ML] Dataset loaded: {inspection['clean_rows']} rows | "
        f"Churn rate: {inspection['churn_rate']}% | "
        f"Missing TotalCharges: {inspection['missing_total_charges']}"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Logistic Regression Pipeline
    print("[ML] Training Logistic Regression (class_weight='balanced') ...")
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1500,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    lr_grid = GridSearchCV(
        lr_pipeline,
        param_grid={
            "classifier__C": [0.1, 0.5, 1.0, 2.0],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    best_lr = lr_grid.best_estimator_
    lr_metrics = evaluate_model(best_lr, X_test, y_test, "Logistic Regression")
    lr_metrics["cv_best_f1"] = round(float(lr_grid.best_score_), 4)
    lr_metrics["best_params"] = {
        k.replace("classifier__", ""): v for k, v in lr_grid.best_params_.items()
    }
    lr_metrics["feature_importance"] = extract_feature_importance(best_lr, top_n=15)

    # 2. Random Forest Pipeline
    print("[ML] Training Random Forest Classifier (class_weight='balanced') ...")
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_grid = GridSearchCV(
        rf_pipeline,
        param_grid={
            "classifier__n_estimators": [150, 250],
            "classifier__max_depth": [8, 12, None],
            "classifier__min_samples_leaf": [2, 5],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    best_rf = rf_grid.best_estimator_
    rf_metrics = evaluate_model(best_rf, X_test, y_test, "Random Forest Classifier")
    rf_metrics["cv_best_f1"] = round(float(rf_grid.best_score_), 4)
    rf_metrics["best_params"] = {
        k.replace("classifier__", ""): v for k, v in rf_grid.best_params_.items()
    }
    rf_metrics["feature_importance"] = extract_feature_importance(best_rf, top_n=15)

    # Select final model based on F1-score (primary) and ROC-AUC (tie-breaker), not accuracy alone
    candidates = [
        (lr_metrics, best_lr),
        (rf_metrics, best_rf),
    ]
    candidates.sort(key=lambda pair: (pair[0]["f1_score"], pair[0]["roc_auc"]), reverse=True)
    selected_metrics, selected_pipeline = candidates[0]
    selected_name = selected_metrics["model_name"]

    print(f"[ML] Logistic Regression -> Acc={lr_metrics['accuracy']:.4f}, Prec={lr_metrics['precision']:.4f}, Rec={lr_metrics['recall']:.4f}, F1={lr_metrics['f1_score']:.4f}, AUC={lr_metrics['roc_auc']:.4f}")
    print(f"[ML] Random Forest       -> Acc={rf_metrics['accuracy']:.4f}, Prec={rf_metrics['precision']:.4f}, Rec={rf_metrics['recall']:.4f}, F1={rf_metrics['f1_score']:.4f}, AUC={rf_metrics['roc_auc']:.4f}")
    print(f"[ML] Selected Model: {selected_name}")

    # Persist fitted pipelines using Joblib
    joblib.dump(best_lr, model_dir / "logistic_regression_pipeline.joblib")
    joblib.dump(best_rf, model_dir / "random_forest_pipeline.joblib")
    joblib.dump(selected_pipeline, model_dir / "best_model_pipeline.joblib")

    plot_files = []
    if save_plots:
        plot_files = save_evaluation_plots(
            [lr_metrics, rf_metrics],
            selected_metrics["feature_importance"],
            selected_name,
            model_dir / "plots",
        )

    metadata = {
        "selected_model": selected_name,
        "selection_criterion": "Highest F1-score on the stratified 20% hold-out test set (with ROC-AUC tie-breaker), prioritizing balanced churn detection under class imbalance rather than raw accuracy alone.",
        "imbalance_strategy": "class_weight='balanced' with stratified train/test split and 5-fold StratifiedKFold cross-validation.",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "IBM Telco Customer Churn Dataset",
            "total_records": inspection["clean_rows"],
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_churn_count": int(y_train.sum()),
            "test_churn_count": int(y_test.sum()),
            "churn_rate_percent": inspection["churn_rate"],
            "missing_total_charges_handled": inspection["missing_total_charges"],
            "duplicate_rows_removed": inspection["duplicate_rows_removed"],
            "feature_count": int(X.shape[1]),
            "dropped_columns": inspection["dropped_columns"],
            "numeric_features": inspection["numeric_features"],
            "binary_features": inspection["binary_features"],
            "categorical_features": inspection["categorical_features"],
        },
        "models": [lr_metrics, rf_metrics],
        "best_metrics": selected_metrics,
        "feature_importance": selected_metrics["feature_importance"],
        "plots": plot_files,
        "risk_thresholds": {
            "low_max": 0.35,
            "medium_max": 0.65,
            "classification_threshold": 0.50,
        },
    }

    metadata_path = model_dir / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"[ML] Artifacts saved to {model_dir}")
    return metadata


if __name__ == "__main__":
    train_and_persist_models()
