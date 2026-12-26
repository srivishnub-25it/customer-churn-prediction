from flask import Blueprint, jsonify
from sqlalchemy import func

from database import get_session
from models import Customer, Prediction

dashboard_bp = Blueprint("dashboard", __name__, url_prefix="/api/dashboard")


def _compute_group_churn(session, column):
    rows = (
        session.query(column, Customer.actual_churn, func.count(Customer.id))
        .filter(Customer.actual_churn.in_(["Yes", "No"]))
        .group_by(column, Customer.actual_churn)
        .all()
    )
    grouped = {}
    for category, churn_status, count in rows:
        key = str(category) if category is not None else "Unknown"
        if key not in grouped:
            grouped[key] = {"name": key, "churned": 0, "stayed": 0, "total": 0}
        if churn_status == "Yes":
            grouped[key]["churned"] += int(count)
        else:
            grouped[key]["stayed"] += int(count)
        grouped[key]["total"] += int(count)

    result = []
    for item in grouped.values():
        total = item["total"]
        item["churnRate"] = round((item["churned"] / total) * 100.0, 2) if total else 0.0
        result.append(item)
    result.sort(key=lambda x: x["total"], reverse=True)
    return result


def _compute_histogram(rows, bins, labels):
    buckets = [{"range": label, "churned": 0, "stayed": 0, "total": 0} for label in labels]
    for value, churn_status in rows:
        if value is None:
            continue
        val = float(value)
        for idx in range(len(bins) - 1):
            low, high = bins[idx], bins[idx + 1]
            if (idx < len(bins) - 2 and low <= val < high) or (idx == len(bins) - 2 and low <= val <= high):
                if churn_status == "Yes":
                    buckets[idx]["churned"] += 1
                else:
                    buckets[idx]["stayed"] += 1
                buckets[idx]["total"] += 1
                break
    for b in buckets:
        b["churnRate"] = round((b["churned"] / b["total"]) * 100.0, 2) if b["total"] else 0.0
    return buckets


@dashboard_bp.route("/stats", methods=["GET"])
def get_dashboard_stats():
    session = get_session()
    total_customers = int(session.query(func.count(Customer.id)).scalar() or 0)
    churned_customers = int(
        session.query(func.count(Customer.id)).filter(Customer.actual_churn == "Yes").scalar() or 0
    )
    active_customers = int(
        session.query(func.count(Customer.id)).filter(Customer.actual_churn == "No").scalar() or 0
    )
    labeled_total = churned_customers + active_customers
    overall_churn_rate = (
        round((churned_customers / labeled_total) * 100.0, 2) if labeled_total > 0 else 0.0
    )
    total_predictions = int(session.query(func.count(Prediction.id)).scalar() or 0)
    high_risk_predictions = int(
        session.query(func.count(Prediction.id)).filter(Prediction.risk_category == "High Risk").scalar() or 0
    )
    avg_monthly_charge = session.query(func.avg(Customer.monthly_charges)).scalar()
    avg_tenure = session.query(func.avg(Customer.tenure)).scalar()

    recent_preds = (
        session.query(Prediction)
        .order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .limit(8)
        .all()
    )

    return jsonify(
        {
            "total_customers": total_customers,
            "churned_customers": churned_customers,
            "active_customers": active_customers,
            "overall_churn_rate": overall_churn_rate,
            "total_predictions": total_predictions,
            "high_risk_predictions": high_risk_predictions,
            "avg_monthly_charges": round(float(avg_monthly_charge), 2) if avg_monthly_charge is not None else 0.0,
            "avg_tenure": round(float(avg_tenure), 1) if avg_tenure is not None else 0.0,
            "recent_predictions": [p.to_dict() for p in recent_preds],
        }
    )


@dashboard_bp.route("/charts", methods=["GET"])
def get_dashboard_charts():
    session = get_session()

    churned = int(
        session.query(func.count(Customer.id)).filter(Customer.actual_churn == "Yes").scalar() or 0
    )
    stayed = int(
        session.query(func.count(Customer.id)).filter(Customer.actual_churn == "No").scalar() or 0
    )
    total = churned + stayed

    churn_distribution = [
        {
            "name": "Stayed",
            "value": stayed,
            "percentage": round((stayed / total) * 100.0, 2) if total else 0.0,
        },
        {
            "name": "Churned",
            "value": churned,
            "percentage": round((churned / total) * 100.0, 2) if total else 0.0,
        },
    ]

    charge_rows = (
        session.query(Customer.monthly_charges, Customer.actual_churn)
        .filter(Customer.actual_churn.in_(["Yes", "No"]))
        .all()
    )
    monthly_charges_dist = _compute_histogram(
        charge_rows,
        bins=[0, 30, 50, 70, 90, 150],
        labels=["$0-29", "$30-49", "$50-69", "$70-89", "$90+"],
    )

    tenure_rows = (
        session.query(Customer.tenure, Customer.actual_churn)
        .filter(Customer.actual_churn.in_(["Yes", "No"]))
        .all()
    )
    tenure_dist = _compute_histogram(
        tenure_rows,
        bins=[0, 12, 24, 36, 48, 60, 120],
        labels=["0-11m", "12-23m", "24-35m", "36-47m", "48-59m", "60m+"],
    )

    return jsonify(
        {
            "churn_distribution": churn_distribution,
            "monthly_charges_distribution": monthly_charges_dist,
            "tenure_distribution": tenure_dist,
            "churn_by_contract": _compute_group_churn(session, Customer.contract),
            "churn_by_internet_service": _compute_group_churn(session, Customer.internet_service),
            "churn_by_payment_method": _compute_group_churn(session, Customer.payment_method),
        }
    )
