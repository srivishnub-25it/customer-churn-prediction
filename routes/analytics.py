from flask import Blueprint, jsonify, request

from database import get_session
from models import Customer

analytics_bp = Blueprint("analytics", __name__, url_prefix="/api/analytics")


def _apply_filters(query, args):
    contract = (args.get("contract") or "").strip()
    if contract and contract != "All":
        query = query.filter(Customer.contract == contract)

    internet = (args.get("internet_service") or "").strip()
    if internet and internet != "All":
        query = query.filter(Customer.internet_service == internet)

    payment = (args.get("payment_method") or "").strip()
    if payment and payment != "All":
        query = query.filter(Customer.payment_method == payment)

    tenure_range = (args.get("tenure_range") or "").strip()
    if tenure_range == "0-12":
        query = query.filter(Customer.tenure >= 0, Customer.tenure <= 12)
    elif tenure_range == "13-24":
        query = query.filter(Customer.tenure >= 13, Customer.tenure <= 24)
    elif tenure_range == "25-48":
        query = query.filter(Customer.tenure >= 25, Customer.tenure <= 48)
    elif tenure_range == "49-72":
        query = query.filter(Customer.tenure >= 49)

    return query


def _group_stats(records, getter, order=None):
    buckets = {}
    for row in records:
        key = str(getter(row))
        if key not in buckets:
            buckets[key] = {"name": key, "churned": 0, "stayed": 0, "total": 0}
        if row.actual_churn == "Yes":
            buckets[key]["churned"] += 1
        else:
            buckets[key]["stayed"] += 1
        buckets[key]["total"] += 1

    items = []
    for item in buckets.values():
        total = item["total"]
        item["churnRate"] = round((item["churned"] / total) * 100.0, 2) if total else 0.0
        items.append(item)

    if order:
        rank = {k: i for i, k in enumerate(order)}
        items.sort(key=lambda x: rank.get(x["name"], 999))
    else:
        items.sort(key=lambda x: x["churnRate"], reverse=True)
    return items


def _tenure_bucket(t):
    if t <= 12:
        return "0-12 mo"
    if t <= 24:
        return "13-24 mo"
    if t <= 36:
        return "25-36 mo"
    if t <= 48:
        return "37-48 mo"
    if t <= 60:
        return "49-60 mo"
    return "61+ mo"


def _charge_bucket(c):
    if c < 35:
        return "$0-34"
    if c < 55:
        return "$35-54"
    if c < 75:
        return "$55-74"
    if c < 95:
        return "$75-94"
    return "$95+"


@analytics_bp.route("", methods=["GET"])
def get_analytics():
    session = get_session()
    query = session.query(Customer).filter(Customer.actual_churn.in_(["Yes", "No"]))
    query = _apply_filters(query, request.args)
    records = query.all()

    total = len(records)
    churned = sum(1 for r in records if r.actual_churn == "Yes")
    stayed = total - churned
    churn_rate = round((churned / total) * 100.0, 2) if total else 0.0
    avg_monthly = round(sum(r.monthly_charges for r in records) / total, 2) if total else 0.0
    avg_tenure = round(sum(r.tenure for r in records) / total, 1) if total else 0.0

    # Available filter options from full DB
    contracts = sorted({c[0] for c in session.query(Customer.contract).distinct().all() if c[0]})
    internets = sorted({c[0] for c in session.query(Customer.internet_service).distinct().all() if c[0]})
    payments = sorted({c[0] for c in session.query(Customer.payment_method).distinct().all() if c[0]})

    return jsonify(
        {
            "summary": {
                "total_customers": total,
                "churned_customers": churned,
                "stayed_customers": stayed,
                "churn_rate": churn_rate,
                "avg_monthly_charges": avg_monthly,
                "avg_tenure": avg_tenure,
            },
            "filters": {
                "contract_types": contracts,
                "internet_services": internets,
                "payment_methods": payments,
                "tenure_ranges": ["All", "0-12", "13-24", "25-48", "49-72"],
            },
            "overall_distribution": [
                {"name": "Stayed", "value": stayed, "percentage": round((stayed / total) * 100.0, 2) if total else 0.0},
                {"name": "Churned", "value": churned, "percentage": round((churned / total) * 100.0, 2) if total else 0.0},
            ],
            "by_gender": _group_stats(records, lambda r: r.gender),
            "by_tenure": _group_stats(
                records,
                lambda r: _tenure_bucket(r.tenure),
                order=["0-12 mo", "13-24 mo", "25-36 mo", "37-48 mo", "49-60 mo", "61+ mo"],
            ),
            "by_contract": _group_stats(
                records,
                lambda r: r.contract,
                order=["Month-to-month", "One year", "Two year"],
            ),
            "by_payment_method": _group_stats(records, lambda r: r.payment_method),
            "by_monthly_charges": _group_stats(
                records,
                lambda r: _charge_bucket(r.monthly_charges),
                order=["$0-34", "$35-54", "$55-74", "$75-94", "$95+"],
            ),
            "by_internet_service": _group_stats(
                records,
                lambda r: r.internet_service,
                order=["Fiber optic", "DSL", "No"],
            ),
        }
    )
