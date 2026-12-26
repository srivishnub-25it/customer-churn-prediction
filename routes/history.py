import csv
import io
import logging

from flask import Blueprint, Response, jsonify, request
from sqlalchemy import asc, desc, or_

from database import get_session
from models import Prediction

logger = logging.getLogger(__name__)
history_bp = Blueprint("history", __name__, url_prefix="/api/predictions")

SORTABLE = {
    "id": Prediction.id,
    "customer_id": Prediction.customer_id,
    "prediction": Prediction.prediction,
    "churn_probability": Prediction.churn_probability,
    "risk_category": Prediction.risk_category,
    "created_at": Prediction.created_at,
}


def _filtered_query(session):
    query = session.query(Prediction)
    search = (request.args.get("search") or "").strip()
    if search:
        like_term = f"%{search}%"
        query = query.filter(
            or_(
                Prediction.customer_id.ilike(like_term),
                Prediction.customer_name.ilike(like_term),
                Prediction.risk_category.ilike(like_term),
                Prediction.model_used.ilike(like_term),
            )
        )

    outcome = (request.args.get("outcome") or "").strip()
    if outcome and outcome != "All":
        query = query.filter(Prediction.prediction == outcome)

    risk = (request.args.get("risk_category") or "").strip()
    if risk and risk != "All":
        query = query.filter(Prediction.risk_category == risk)

    sort_by = (request.args.get("sort_by") or "created_at").strip()
    sort_dir = (request.args.get("sort_dir") or "desc").strip().lower()
    col = SORTABLE.get(sort_by, Prediction.created_at)
    query = query.order_by(asc(col) if sort_dir == "asc" else desc(col))
    return query


@history_bp.route("", methods=["GET"])
def list_predictions():
    session = get_session()
    query = _filtered_query(session)

    try:
        page = max(1, int(request.args.get("page", 1)))
        limit = min(100, max(1, int(request.args.get("limit", 15))))
    except ValueError:
        return jsonify({"error": "page and limit must be integers."}), 400

    total = query.count()
    items = query.offset((page - 1) * limit).limit(limit).all()

    return jsonify(
        {
            "items": [p.to_dict() for p in items],
            "total": total,
            "page": page,
            "limit": limit,
            "total_pages": max(1, (total + limit - 1) // limit),
        }
    )


@history_bp.route("/export", methods=["GET"])
def export_predictions_csv():
    session = get_session()
    records = _filtered_query(session).all()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Prediction ID",
            "Customer ID",
            "Customer Name",
            "Prediction",
            "Churn Probability",
            "Churn Probability (%)",
            "Risk Category",
            "Model Used",
            "Created At",
        ]
    )
    for rec in records:
        writer.writerow(
            [
                rec.id,
                rec.customer_id,
                rec.customer_name or "",
                rec.prediction,
                round(float(rec.churn_probability), 4),
                round(float(rec.churn_probability) * 100.0, 2),
                rec.risk_category,
                rec.model_used or "",
                rec.created_at.isoformat() if rec.created_at else "",
            ]
        )

    csv_data = output.getvalue()
    output.close()

    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=prediction_history.csv"},
    )


@history_bp.route("/<int:prediction_id>", methods=["DELETE"])
def delete_prediction(prediction_id: int):
    session = get_session()
    record = session.get(Prediction, prediction_id)
    if not record:
        return jsonify({"error": "Prediction record not found"}), 404

    try:
        session.delete(record)
        session.commit()
        return jsonify({"message": "Prediction record deleted", "id": prediction_id})
    except Exception as exc:
        session.rollback()
        logger.exception("Error deleting prediction")
        return jsonify({"error": "Database error", "details": str(exc)}), 500
