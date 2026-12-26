import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass


class Config:
    BASE_DIR = BASE_DIR
    PROJECT_ROOT = PROJECT_ROOT
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    HOST = os.getenv("FLASK_HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "5000"))

    DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "churn_prediction.db"
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"
    )

    DATASET_PATH = Path(
        os.getenv("DATASET_PATH", str(BASE_DIR / "dataset" / "customer_churn.csv"))
    )
    MODEL_DIR = Path(
        os.getenv("MODEL_DIR", str(BASE_DIR / "saved_models"))
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    BEST_MODEL_PATH = MODEL_DIR / "best_model_pipeline.joblib"
    LR_MODEL_PATH = MODEL_DIR / "logistic_regression_pipeline.joblib"
    RF_MODEL_PATH = MODEL_DIR / "random_forest_pipeline.joblib"
    METADATA_PATH = MODEL_DIR / "model_metadata.json"

    CORS_ORIGINS = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        ).split(",")
        if origin.strip()
    ]
