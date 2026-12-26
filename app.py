import logging
from pathlib import Path
import sys

from flask import Flask, jsonify
from flask_cors import CORS

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config
from database import get_session, init_db, remove_session
from ml.predict import predictor
from ml.preprocessing import load_and_clean_dataset
from ml.train_model import train_and_persist_models
from models import Customer, ModelMetric
from routes.analytics import analytics_bp
from routes.customers import customers_bp
from routes.dashboard import dashboard_bp
from routes.history import history_bp
from routes.prediction import prediction_bp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def seed_customers_from_dataset(dataset_path: Path = Config.DATASET_PATH) -> int:
    """Seed the SQLite customers table with the real IBM Telco dataset if empty."""
    session = get_session()
    existing_count = session.query(Customer).count()
    if existing_count > 0:
        return 0

    if not Path(dataset_path).exists():
        logger.warning("Dataset not found at %s; skipping customer seed.", dataset_path)
        return 0

    df, _, _, _ = load_and_clean_dataset(dataset_path)
    records = []
    for row in df.to_dict(orient="records"):
        total_charges = row.get("TotalCharges")
        if total_charges != total_charges:  # NaN check
            total_charges = None
        records.append(
            Customer(
                customer_id=str(row["customerID"]),
                customer_name=None,
                gender=str(row["gender"]),
                senior_citizen=int(row["SeniorCitizen"]) if row.get("SeniorCitizen") == row.get("SeniorCitizen") else 0,
                partner=str(row["Partner"]),
                dependents=str(row["Dependents"]),
                tenure=int(row["tenure"]) if row.get("tenure") == row.get("tenure") else 0,
                phone_service=str(row["PhoneService"]),
                multiple_lines=str(row["MultipleLines"]),
                internet_service=str(row["InternetService"]),
                online_security=str(row["OnlineSecurity"]),
                online_backup=str(row["OnlineBackup"]),
                device_protection=str(row["DeviceProtection"]),
                tech_support=str(row["TechSupport"]),
                streaming_tv=str(row["StreamingTV"]),
                streaming_movies=str(row["StreamingMovies"]),
                contract=str(row["Contract"]),
                paperless_billing=str(row["PaperlessBilling"]),
                payment_method=str(row["PaymentMethod"]),
                monthly_charges=float(row["MonthlyCharges"]),
                total_charges=float(total_charges) if total_charges is not None else None,
                actual_churn=str(row["Churn"]),
            )
        )

    session.bulk_save_objects(records)
    session.commit()
    logger.info("Seeded %d real IBM Telco customer records into SQLite.", len(records))
    return len(records)


def sync_model_metrics_to_db() -> int:
    """Persist actual evaluation metrics from model_metadata.json into MODEL_METRICS table."""
    if not Config.METADATA_PATH.exists():
        return 0

    metadata = predictor.metadata
    models = metadata.get("models", [])
    selected_name = metadata.get("selected_model")
    if not models:
        return 0

    session = get_session()
    if session.query(ModelMetric).count() > 0:
        return 0

    created = 0
    for m in models:
        session.add(
            ModelMetric(
                model_name=m["model_name"],
                accuracy=m["accuracy"],
                precision=m["precision"],
                recall=m["recall"],
                f1_score=m["f1_score"],
                roc_auc=m["roc_auc"],
                is_selected=(m["model_name"] == selected_name),
            )
        )
        created += 1
    session.commit()
    logger.info("Stored %d model evaluation metric records in SQLite.", created)
    return created


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    CORS(app, resources={r"/api/*": {"origins": app.config.get("CORS_ORIGINS", Config.CORS_ORIGINS)}})

    db_uri = app.config.get("SQLALCHEMY_DATABASE_URI", Config.SQLALCHEMY_DATABASE_URI)
    init_db(db_uri)

    if not app.config.get("TESTING", False):
        # Train model if artifact doesn't exist yet and dataset is available
        if not Config.BEST_MODEL_PATH.exists() and Config.DATASET_PATH.exists():
            logger.info("No saved model found. Training pipeline from dataset...")
            train_and_persist_models()

        seed_customers_from_dataset(Config.DATASET_PATH)
        if Config.BEST_MODEL_PATH.exists():
            predictor.load()
            sync_model_metrics_to_db()

    app.teardown_appcontext(remove_session)

    # Register API blueprints
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(prediction_bp)
    app.register_blueprint(customers_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(history_bp)

    @app.route("/api/health", methods=["GET"])
    def health():
        session = get_session()
        customer_count = session.query(Customer).count()
        return jsonify(
            {
                "status": "ok",
                "service": "AI-Powered Customer Churn Prediction API",
                "model_loaded": predictor.is_ready,
                "selected_model": predictor.metadata.get("selected_model") if predictor.is_ready else None,
                "database_customers": customer_count,
                "dataset_available": Config.DATASET_PATH.exists(),
            }
        )

    @app.errorhandler(404)
    def not_found(err):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(405)
    def method_not_allowed(err):
        return jsonify({"error": "Method not allowed"}), 405

    @app.errorhandler(500)
    def server_error(err):
        return jsonify({"error": "Internal server error"}), 500

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
