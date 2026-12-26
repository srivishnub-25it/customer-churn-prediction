import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

from config import Config
from ml.preprocessing import build_feature_dataframe, validate_and_normalize_input


class ChurnPredictor:
    """Loads the persisted sklearn Pipeline (preprocessor + model) and runs inference."""

    def __init__(
        self,
        model_path: Path = Config.BEST_MODEL_PATH,
        metadata_path: Path = Config.METADATA_PATH,
    ):
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self._pipeline = None
        self._metadata: Optional[Dict[str, Any]] = None

    def load(self, force_reload: bool = False) -> None:
        if self._pipeline is not None and not force_reload:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact not found at '{self.model_path}'. "
                "Run `python ml/train_model.py` first."
            )
        self._pipeline = joblib.load(self.model_path)
        if self.metadata_path.exists():
            with open(self.metadata_path, "r", encoding="utf-8") as fh:
                self._metadata = json.load(fh)
        else:
            self._metadata = {}

    @property
    def is_ready(self) -> bool:
        try:
            self.load()
            return self._pipeline is not None
        except FileNotFoundError:
            return False

    @property
    def metadata(self) -> Dict[str, Any]:
        self.load()
        return self._metadata or {}

    @staticmethod
    def categorize_risk(probability: float) -> str:
        if probability >= 0.65:
            return "High Risk"
        if probability >= 0.35:
            return "Medium Risk"
        return "Low Risk"

    def _explain_factors(self, df_row: Any, features: Dict[str, Any], top_n: int = 5) -> List[Dict[str, Any]]:
        """Derive per-customer factor notes using model coefficients (LR) or global importance (RF)."""
        preprocessor = self._pipeline.named_steps["preprocessor"]
        classifier = self._pipeline.named_steps["classifier"]
        feature_names = preprocessor.get_feature_names_out()

        if hasattr(classifier, "coef_"):
            transformed = preprocessor.transform(df_row)[0]
            coefs = classifier.coef_[0]
            contribs = []
            for raw_name, val, coef in zip(feature_names, transformed, coefs):
                if abs(val) < 1e-9:
                    continue
                impact = float(val * coef)
                if abs(impact) < 0.05:
                    continue
                clean = str(raw_name).replace("num__", "").replace("bin__", "").replace("cat__", "")
                contribs.append(
                    {
                        "factor": clean.replace("_", ": ", 1) if "_" in clean else clean,
                        "impact": round(impact, 3),
                        "effect": "Increases churn risk" if impact > 0 else "Reduces churn risk",
                    }
                )
            contribs.sort(key=lambda x: abs(x["impact"]), reverse=True)
            return contribs[:top_n]

        # For tree-based models without linear coefficients, surface active key risk signals
        factors = []
        if features.get("Contract") == "Month-to-month":
            factors.append({"factor": "Contract: Month-to-month", "effect": "Increases churn risk"})
        elif features.get("Contract") in ("One year", "Two year"):
            factors.append({"factor": f"Contract: {features['Contract']}", "effect": "Reduces churn risk"})
        if features.get("tenure", 0) <= 12:
            factors.append({"factor": f"Short tenure ({features['tenure']} mo)", "effect": "Increases churn risk"})
        elif features.get("tenure", 0) >= 48:
            factors.append({"factor": f"Long tenure ({features['tenure']} mo)", "effect": "Reduces churn risk"})
        if features.get("InternetService") == "Fiber optic":
            factors.append({"factor": "Internet Service: Fiber optic", "effect": "Higher churn segment"})
        if features.get("PaymentMethod") == "Electronic check":
            factors.append({"factor": "Payment: Electronic check", "effect": "Increases churn risk"})
        if features.get("OnlineSecurity") == "No":
            factors.append({"factor": "No Online Security add-on", "effect": "Increases churn risk"})
        if features.get("TechSupport") == "No":
            factors.append({"factor": "No Tech Support add-on", "effect": "Increases churn risk"})
        return factors[:top_n]

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Validate payload, run through exact training pipeline, and return prediction dict."""
        features, meta, errors = validate_and_normalize_input(payload)
        if errors:
            raise ValueError("; ".join(errors))

        self.load()
        df_row = build_feature_dataframe(features)
        proba = float(self._pipeline.predict_proba(df_row)[0][1])
        pred_label = "Likely to Churn" if proba >= 0.5 else "Likely to Stay"
        risk_category = self.categorize_risk(proba)

        return {
            "prediction": pred_label,
            "prediction_class": 1 if proba >= 0.5 else 0,
            "churn_probability": round(proba, 4),
            "churn_probability_percent": round(proba * 100.0, 2),
            "stay_probability_percent": round((1.0 - proba) * 100.0, 2),
            "risk_category": risk_category,
            "model_used": (self._metadata or {}).get("selected_model", "Trained Classifier"),
            "customer_id": meta.get("customer_id"),
            "customer_name": meta.get("customer_name"),
            "customer_features": features,
            "key_factors": self._explain_factors(df_row, features),
        }


predictor = ChurnPredictor()
