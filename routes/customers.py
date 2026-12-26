import logging
import uuid

from flask import Blueprint, jsonify, request
from sqlalchemy import asc, desc, or_

from database import get_session
from ml.preprocessing import ALLOWED_CATEGORIES
from models import Customer

logger = logging.getLogger(__name__)
customers_bp = Blueprint("customers", __name__, url_prefix="/api/customers")

SORTABLE_COLUMNS = {
    "id": Customer.id,
    "customer_id": Customer.customer_id,
    "tenure": Customer.tenure,
    "contract": Customer.contract,
    "monthly_charges": Customer.monthly_charges,
    "total_charges": Customer.total_charges,
    "actual_churn": Customer.actual_churn,
    "created_at": Customer.created_at,
}


def _validate_customer_payload(data, partial=False):
    errors = []
    cleaned = {}

    if not isinstance(data, dict):
        return {}, ["Request body must be a JSON object."]

    def check_cat(key, allowed, default=None):
        if key not in data or data[key] is None or str(data[key]).strip() == "":
            if not partial:
                if default is not None:
                    cleaned[key] = default
                else:
                    errors.append(f"{key} is required.")
            return
        val = str(data[key]).strip()
        match = next((a for a in allowed if a.lower() == val.lower()), None)
        if match is None:
            errors.append(f"{key} must be one of: {', '.join(allowed)}.")
        else:
            cleaned[key] = match

    if "customer_id" in data and data["customer_id"] is not None:
        cid = str(data["customer_id"]).strip()
        if not cid:
            errors.append("customer_id cannot be empty.")
        elif len(cid) > 64:
            errors.append("customer_id must be 64 characters or fewer.")
        else:
            cleaned["customer_id"] = cid
    elif not partial:
        cleaned["customer_id"] = f"CUST-{uuid.uuid4().hex[:8].upper()}"

    if "customer_name" in data:
        cname = str(data["customer_name"]).strip() if data["customer_name"] is not None else None
        cleaned["customer_name"] = cname or None

    check_cat("gender", ALLOWED_CATEGORIES["gender"], default=None)
    check_cat("contract", ALLOWED_CATEGORIES["Contract"], default=None)
    check_cat("payment_method", ALLOWED_CATEGORIES["PaymentMethod"], default="Electronic check")
    check_cat("internet_service", ALLOWED_CATEGORIES["InternetService"], default="DSL")
    check_cat("partner", ALLOWED_CATEGORIES["Partner"], default="No")
    check_cat("dependents", ALLOWED_CATEGORIES["Dependents"], default="No")
    check_cat("phone_service", ALLOWED_CATEGORIES["PhoneService"], default="Yes")
    check_cat("multiple_lines", ALLOWED_CATEGORIES["MultipleLines"], default="No")
    check_cat("online_security", ALLOWED_CATEGORIES["OnlineSecurity"], default="No")
    check_cat("online_backup", ALLOWED_CATEGORIES["OnlineBackup"], default="No")
    check_cat("device_protection", ALLOWED_CATEGORIES["DeviceProtection"], default="No")
    check_cat("tech_support", ALLOWED_CATEGORIES["TechSupport"], default="No")
    check_cat("streaming_tv", ALLOWED_CATEGORIES["StreamingTV"], default="No")
    check_cat("streaming_movies", ALLOWED_CATEGORIES["StreamingMovies"], default="No")
    check_cat("paperless_billing", ALLOWED_CATEGORIES["PaperlessBilling"], default="Yes")

    if "senior_citizen" in data and data["senior_citizen"] is not None:
        sc = str(data["senior_citizen"]).strip().lower()
        if sc in {"1", "yes", "true"}:
            cleaned["senior_citizen"] = 1
        elif sc in {"0", "no", "false"}:
            cleaned["senior_citizen"] = 0
        else:
            errors.append("senior_citizen must be 0 or 1.")
    elif not partial:
        cleaned["senior_citizen"] = 0

    if "actual_churn" in data:
        raw_churn = data["actual_churn"]
        if raw_churn is None or str(raw_churn).strip() == "":
            cleaned["actual_churn"] = None
        else:
            val = str(raw_churn).strip().capitalize()
            if val in {"Yes", "No"}:
                cleaned["actual_churn"] = val
            else:
                errors.append("actual_churn must be 'Yes', 'No', or null.")

    for key, min_v, max_v, is_int, allow_none in [
        ("tenure", 0, 120, True, False),
        ("monthly_charges", 0, 1000, False, False),
        ("total_charges", 0, 50000, False, True),
    ]:
        if key not in data:
            if not partial and not allow_none:
                errors.append(f"{key} is required.")
            continue
        raw = data[key]
        if raw is None or str(raw).strip() == "":
            if allow_none:
                cleaned[key] = None
            elif not partial:
                errors.append(f"{key} is required.")
            continue
        try:
            num = float(raw)
            if num < min_v or num > max_v:
                errors.append(f"{key} must be between {min_v} and {max_v}.")
            else:
                cleaned[key] = int(round(num)) if is_int else round(num, 2)
        except (TypeError, ValueError):
            errors.append(f"{key} must be numeric.")

    return cleaned, errors


@customers_bp.route("", methods=["GET"])
def list_customers():
    session = get_session()
    query = session.query(Customer)

    search = (request.args.get("search") or "").strip()
    if search:
        like_term = f"%{search}%"
        query = query.filter(
            or_(
                Customer.customer_id.ilike(like_term),
                Customer.customer_name.ilike(like_term),
                Customer.contract.ilike(like_term),
                Customer.payment_method.ilike(like_term),
                Customer.internet_service.ilike(like_term),
            )
        )

    contract = (request.args.get("contract") or "").strip()
    if contract and contract != "All":
        query = query.filter(Customer.contract == contract)

    internet = (request.args.get("internet_service") or "").strip()
    if internet and internet != "All":
        query = query.filter(Customer.internet_service == internet)

    churn_filter = (request.args.get("actual_churn") or "").strip()
    if churn_filter and churn_filter != "All":
        query = query.filter(Customer.actual_churn == churn_filter)

    payment = (request.args.get("payment_method") or "").strip()
    if payment and payment != "All":
        query = query.filter(Customer.payment_method == payment)

    sort_by = (request.args.get("sort_by") or "id").strip()
    sort_dir = (request.args.get("sort_dir") or "desc").strip().lower()
    sort_col = SORTABLE_COLUMNS.get(sort_by, Customer.id)
    query = query.order_by(asc(sort_col) if sort_dir == "asc" else desc(sort_col))

    try:
        page = max(1, int(request.args.get("page", 1)))
        limit = min(100, max(1, int(request.args.get("limit", 15))))
    except ValueError:
        return jsonify({"error": "page and limit must be integers."}), 400

    total = query.count()
    items = query.offset((page - 1) * limit).limit(limit).all()

    return jsonify(
        {
            "items": [c.to_dict() for c in items],
            "total": total,
            "page": page,
            "limit": limit,
            "total_pages": max(1, (total + limit - 1) // limit),
        }
    )


@customers_bp.route("", methods=["POST"])
def create_customer():
    payload = request.get_json(silent=True)
    cleaned, errors = _validate_customer_payload(payload, partial=False)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 400

    session = get_session()
    existing = (
        session.query(Customer).filter(Customer.customer_id == cleaned["customer_id"]).first()
    )
    if existing:
        return jsonify({"error": f"Customer ID '{cleaned['customer_id']}' already exists."}), 409

    if "total_charges" not in cleaned or cleaned["total_charges"] is None:
        cleaned["total_charges"] = round(cleaned["tenure"] * cleaned["monthly_charges"], 2)

    customer = Customer(**cleaned)
    try:
        session.add(customer)
        session.commit()
        session.refresh(customer)
        return jsonify(customer.to_dict()), 201
    except Exception as exc:
        session.rollback()
        logger.exception("Error creating customer")
        return jsonify({"error": "Database error", "details": str(exc)}), 500


@customers_bp.route("/<int:record_id>", methods=["GET"])
def get_customer(record_id: int):
    session = get_session()
    customer = session.get(Customer, record_id)
    if not customer:
        return jsonify({"error": "Customer not found"}), 404
    data = customer.to_dict()
    data["predictions"] = [p.to_dict() for p in sorted(customer.predictions, key=lambda x: x.id, reverse=True)[:10]]
    return jsonify(data)


@customers_bp.route("/<int:record_id>", methods=["PUT"])
def update_customer(record_id: int):
    session = get_session()
    customer = session.get(Customer, record_id)
    if not customer:
        return jsonify({"error": "Customer not found"}), 404

    payload = request.get_json(silent=True)
    cleaned, errors = _validate_customer_payload(payload, partial=True)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 400

    if "customer_id" in cleaned and cleaned["customer_id"] != customer.customer_id:
        conflict = (
            session.query(Customer)
            .filter(Customer.customer_id == cleaned["customer_id"], Customer.id != record_id)
            .first()
        )
        if conflict:
            return jsonify({"error": f"Customer ID '{cleaned['customer_id']}' already exists."}), 409

    for key, value in cleaned.items():
        setattr(customer, key, value)

    try:
        session.commit()
        session.refresh(customer)
        return jsonify(customer.to_dict())
    except Exception as exc:
        session.rollback()
        logger.exception("Error updating customer")
        return jsonify({"error": "Database error", "details": str(exc)}), 500


@customers_bp.route("/<int:record_id>", methods=["DELETE"])
def delete_customer(record_id: int):
    session = get_session()
    customer = session.get(Customer, record_id)
    if not customer:
        return jsonify({"error": "Customer not found"}), 404

    try:
        session.delete(customer)
        session.commit()
        return jsonify({"message": "Customer deleted", "id": record_id})
    except Exception as exc:
        session.rollback()
        logger.exception("Error deleting customer")
        return jsonify({"error": "Database error", "details": str(exc)}), 500
