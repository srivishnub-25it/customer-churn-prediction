from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: List[str] = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_INT_FEATURES: List[str] = ["SeniorCitizen"]
CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ALL_FEATURES: List[str] = BINARY_INT_FEATURES + NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

ALLOWED_CATEGORIES: Dict[str, List[str]] = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

FIELD_ALIASES: Dict[str, List[str]] = {
    "customerID": ["customerID", "customer_id", "customerId"],
    "customer_name": ["customer_name", "customerName", "name"],
    "gender": ["gender"],
    "SeniorCitizen": ["SeniorCitizen", "senior_citizen", "seniorCitizen"],
    "Partner": ["Partner", "partner"],
    "Dependents": ["Dependents", "dependents"],
    "tenure": ["tenure"],
    "PhoneService": ["PhoneService", "phone_service", "phoneService"],
    "MultipleLines": ["MultipleLines", "multiple_lines", "multipleLines"],
    "InternetService": ["InternetService", "internet_service", "internetService"],
    "OnlineSecurity": ["OnlineSecurity", "online_security", "onlineSecurity"],
    "OnlineBackup": ["OnlineBackup", "online_backup", "onlineBackup"],
    "DeviceProtection": ["DeviceProtection", "device_protection", "deviceProtection"],
    "TechSupport": ["TechSupport", "tech_support", "techSupport"],
    "StreamingTV": ["StreamingTV", "streaming_tv", "streamingTV"],
    "StreamingMovies": ["StreamingMovies", "streaming_movies", "streamingMovies"],
    "Contract": ["Contract", "contract", "contract_type", "contractType"],
    "PaperlessBilling": ["PaperlessBilling", "paperless_billing", "paperlessBilling"],
    "PaymentMethod": ["PaymentMethod", "payment_method", "paymentMethod"],
    "MonthlyCharges": ["MonthlyCharges", "monthly_charges", "monthlyCharges"],
    "TotalCharges": ["TotalCharges", "total_charges", "totalCharges"],
}


def load_and_clean_dataset(csv_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Load the IBM Telco Customer Churn CSV and prepare clean feature/target frames.

    Missing values in numeric/categorical columns are NOT imputed using the full dataset
    here so that imputation is performed strictly inside the sklearn Pipeline on training
    data only, preventing data leakage.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Please place the IBM Telco Customer Churn CSV "
            f"(customer_churn.csv) at that location."
        )

    df = pd.read_csv(path)
    required_cols = set(ALL_FEATURES + [TARGET_COLUMN, ID_COLUMN])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    raw_rows = int(len(df))
    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Convert TotalCharges from string (may contain whitespace for tenure=0) to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
        errors="coerce",
    )
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce")

    missing_total_charges = int(df["TotalCharges"].isna().sum())
    missing_by_column = {
        col: int(count) for col, count in df.isna().sum().items() if int(count) > 0
    }

    # Normalize string whitespace in categorical columns
    for col in CATEGORICAL_FEATURES + [TARGET_COLUMN, ID_COLUMN]:
        df[col] = df[col].astype(str).str.strip()

    # Keep only valid target rows
    valid_target_mask = df[TARGET_COLUMN].isin(["Yes", "No"])
    df = df.loc[valid_target_mask].reset_index(drop=True)

    y = (df[TARGET_COLUMN] == "Yes").astype(int)
    X = df[ALL_FEATURES].copy()

    inspection = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows_removed": duplicate_rows,
        "missing_total_charges": missing_total_charges,
        "missing_by_column": missing_by_column,
        "churn_yes": int((y == 1).sum()),
        "churn_no": int((y == 0).sum()),
        "churn_rate": round(float(y.mean()) * 100.0, 2),
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_INT_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "dropped_columns": [ID_COLUMN],
    }

    return df, X, y, inspection


def build_preprocessor() -> ColumnTransformer:
    """Create the unfitted sklearn ColumnTransformer used identically for training and inference."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bin", binary_pipeline, BINARY_INT_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _extract_field(payload: Dict[str, Any], canonical: str) -> Any:
    for key in FIELD_ALIASES.get(canonical, [canonical]):
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def validate_and_normalize_input(
    payload: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """Validate incoming customer prediction payload and return (features, meta, errors)."""
    if not isinstance(payload, dict):
        return {}, {}, ["Request body must be a JSON object."]

    errors: List[str] = []
    features: Dict[str, Any] = {}

    # Optional metadata
    raw_cid = _extract_field(payload, "customerID")
    raw_cname = _extract_field(payload, "customer_name")
    meta = {
        "customer_id": str(raw_cid).strip() if raw_cid is not None and str(raw_cid).strip() else None,
        "customer_name": str(raw_cname).strip() if raw_cname is not None and str(raw_cname).strip() else None,
    }

    # SeniorCitizen (0/1 or Yes/No)
    raw_senior = _extract_field(payload, "SeniorCitizen")
    if raw_senior is None or str(raw_senior).strip() == "":
        errors.append("SeniorCitizen is required (0 or 1).")
    elif isinstance(raw_senior, bool):
        features["SeniorCitizen"] = 1 if raw_senior else 0
    else:
        sval = str(raw_senior).strip().lower()
        if sval in {"1", "yes", "true"}:
            features["SeniorCitizen"] = 1
        elif sval in {"0", "no", "false"}:
            features["SeniorCitizen"] = 0
        else:
            errors.append("SeniorCitizen must be 0 (No) or 1 (Yes).")

    # Numeric fields
    numeric_rules = {
        "tenure": (0.0, 120.0, True),
        "MonthlyCharges": (0.0, 1000.0, False),
        "TotalCharges": (0.0, 50000.0, False),
    }
    for col, (min_v, max_v, is_int) in numeric_rules.items():
        raw_val = _extract_field(payload, col)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"{col} is required.")
            continue
        try:
            num = float(raw_val)
            if not np.isfinite(num):
                errors.append(f"{col} must be a finite number.")
            elif num < min_v or num > max_v:
                errors.append(f"{col} must be between {min_v:g} and {max_v:g}.")
            else:
                features[col] = int(round(num)) if is_int else round(num, 2)
        except (TypeError, ValueError):
            errors.append(f"{col} must be a valid number.")

    # Categorical fields
    for col in CATEGORICAL_FEATURES:
        raw_val = _extract_field(payload, col)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"{col} is required.")
            continue
        sval = str(raw_val).strip()
        allowed = ALLOWED_CATEGORIES[col]
        match = next((a for a in allowed if a.lower() == sval.lower()), None)
        if match is None:
            errors.append(f"{col} must be one of: {', '.join(allowed)}.")
        else:
            features[col] = match

    # Enforce logical consistency only if no errors on dependent columns
    if "PhoneService" in features and features["PhoneService"] == "No":
        features["MultipleLines"] = "No phone service"
    if "InternetService" in features and features["InternetService"] == "No":
        for addon in [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]:
            features[addon] = "No internet service"

    return features, meta, errors


def build_feature_dataframe(features: Dict[str, Any]) -> pd.DataFrame:
    """Build a single-row DataFrame preserving exact feature column order."""
    return pd.DataFrame([{col: features[col] for col in ALL_FEATURES}], columns=ALL_FEATURES)
