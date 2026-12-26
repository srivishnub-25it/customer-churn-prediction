import json
import logging
import uuid

from flask import Blueprint, jsonify, request

from database import get_session
from ml.predict import predictor
from models import Customer, ModelMetric, Prediction

logger = logging.getLogger(__name__)
prediction_bp = Blueprint("prediction", __name__, url_prefix="/api")


@prediction_bp.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Invalid or missing JSON payload."}), 400

    try:
        result = predictor.predict(payload)
    except ValueError as exc:
        return jsonify({"error": "Validation failed", "details": str(exc)}), 400
    except FileNotFoundError as exc:
        logger.error("Model file missing: %s", exc)
        return jsonify({"error": "Trained model not available", "details": str(exc)}), 503
    except Exception as exc:
        logger.exception("Unexpected prediction error")
        return jsonify({"error": "Prediction failed", "details": str(exc)}), 500

    session = get_session()
    try:
        cid = result.get("customer_id") or f"PRED-{uuid.uuid4().hex[:8].upper()}"
        matched_customer = (
            session.query(Customer).filter(Customer.customer_id == cid).first()
        )
        record = Prediction(
            customer_db_id=matched_customer.id if matched_customer else None,
            customer_id=cid,
            customer_name=result.get("customer_name") or (matched_customer.customer_name if matched_customer else None),
            prediction=result["prediction"],
            churn_probability=result["churn_probability"],
            risk_category=result["risk_category"],
            model_used=result["model_used"],
            input_snapshot=json.dumps(result["customer_features"]),
        )
        session.add(record)
        session.commit()
        session.refresh(record)

        result["prediction_id"] = record.id
        result["customer_id"] = record.customer_id
        result["created_at"] = record.created_at.isoformat() if record.created_at else None
        return jsonify(result), 200
    except Exception as exc:
        session.rollback()
        logger.exception("Failed saving prediction")
        return jsonify({"error": "Prediction succeeded but could not save to database", "details": str(exc)}), 500


@prediction_bp.route("/model/metrics", methods=["GET"])
def get_model_metrics():
    try:
        metadata = predictor.metadata
    except FileNotFoundError as exc:
        return jsonify({"error": "Model metadata not found", "details": str(exc)}), 404

    session = get_session()
    db_metrics = (
        session.query(ModelMetric)
        .order_by(ModelMetric.created_at.desc(), ModelMetric.id.asc())
        .all()
    )

    return jsonify(
        {
            **metadata,
            "stored_metrics": [m.to_dict() for m in db_metrics],
        }
    ), 200
