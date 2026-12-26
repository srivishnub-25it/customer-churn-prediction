from datetime import datetime, timezone
import json

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from database import Base


def utcnow():
    return datetime.now(timezone.utc)


class Customer(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String(64), unique=True, nullable=False, index=True)
    customer_name = Column(String(120), nullable=True)
    gender = Column(String(20), nullable=False)
    senior_citizen = Column(Integer, nullable=False, default=0)
    partner = Column(String(10), nullable=False, default="No")
    dependents = Column(String(10), nullable=False, default="No")
    tenure = Column(Integer, nullable=False, default=0)
    phone_service = Column(String(10), nullable=False, default="Yes")
    multiple_lines = Column(String(30), nullable=False, default="No")
    internet_service = Column(String(30), nullable=False, default="DSL")
    online_security = Column(String(30), nullable=False, default="No")
    online_backup = Column(String(30), nullable=False, default="No")
    device_protection = Column(String(30), nullable=False, default="No")
    tech_support = Column(String(30), nullable=False, default="No")
    streaming_tv = Column(String(30), nullable=False, default="No")
    streaming_movies = Column(String(30), nullable=False, default="No")
    contract = Column(String(40), nullable=False, index=True)
    paperless_billing = Column(String(10), nullable=False, default="Yes")
    payment_method = Column(String(60), nullable=False, index=True)
    monthly_charges = Column(Float, nullable=False, default=0.0)
    total_charges = Column(Float, nullable=True)
    actual_churn = Column(String(10), nullable=True, index=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    predictions = relationship(
        "Prediction",
        back_populates="customer",
        passive_deletes=True,
    )

    def to_dict(self):
        return {
            "id": self.id,
            "customer_id": self.customer_id,
            "customer_name": self.customer_name,
            "gender": self.gender,
            "senior_citizen": self.senior_citizen,
            "partner": self.partner,
            "dependents": self.dependents,
            "tenure": self.tenure,
            "phone_service": self.phone_service,
            "multiple_lines": self.multiple_lines,
            "internet_service": self.internet_service,
            "online_security": self.online_security,
            "online_backup": self.online_backup,
            "device_protection": self.device_protection,
            "tech_support": self.tech_support,
            "streaming_tv": self.streaming_tv,
            "streaming_movies": self.streaming_movies,
            "contract": self.contract,
            "paperless_billing": self.paperless_billing,
            "payment_method": self.payment_method,
            "monthly_charges": round(float(self.monthly_charges), 2) if self.monthly_charges is not None else 0.0,
            "total_charges": round(float(self.total_charges), 2) if self.total_charges is not None else None,
            "actual_churn": self.actual_churn,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_db_id = Column(
        Integer,
        ForeignKey("customers.id", ondelete="SET NULL"),
        nullable=True,
    )
    customer_id = Column(String(64), nullable=False, index=True)
    customer_name = Column(String(120), nullable=True)
    prediction = Column(String(30), nullable=False, index=True)
    churn_probability = Column(Float, nullable=False)
    risk_category = Column(String(30), nullable=False, index=True)
    model_used = Column(String(80), nullable=True)
    input_snapshot = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)

    customer = relationship("Customer", back_populates="predictions")

    def to_dict(self):
        snapshot = None
        if self.input_snapshot:
            try:
                snapshot = json.loads(self.input_snapshot)
            except (TypeError, ValueError):
                snapshot = None
        return {
            "id": self.id,
            "customer_db_id": self.customer_db_id,
            "customer_id": self.customer_id,
            "customer_name": self.customer_name,
            "prediction": self.prediction,
            "churn_probability": round(float(self.churn_probability), 4),
            "churn_probability_percent": round(float(self.churn_probability) * 100.0, 2),
            "risk_category": self.risk_category,
            "model_used": self.model_used,
            "customer_features": snapshot,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(100), nullable=False, index=True)
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=False)
    is_selected = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "model_name": self.model_name,
            "accuracy": round(float(self.accuracy), 4),
            "precision": round(float(self.precision), 4),
            "recall": round(float(self.recall), 4),
            "f1_score": round(float(self.f1_score), 4),
            "roc_auc": round(float(self.roc_auc), 4),
            "is_selected": bool(self.is_selected),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
