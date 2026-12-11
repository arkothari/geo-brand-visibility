from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from db import Base, utcnow


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120))
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(16), default="user")  # "admin" | "user"
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=True)
    # Bumped on password change/reset so every older session cookie stops working.
    session_version: Mapped[int] = mapped_column(Integer, default=1)
    failed_logins: Mapped[int] = mapped_column(Integer, default=0)
    locked_until: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    created_by: Mapped[Optional[str]] = mapped_column(String(254), nullable=True)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class UsageEvent(Base):
    """One row per action. Written for usage reporting now; carries enough detail
    (who, what, when, inputs) to become the audit trail later."""
    __tablename__ = "usage_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    # user_email is kept even if the account is later removed, so history stays readable.
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    user_email: Mapped[str] = mapped_column(String(254), index=True)
    event_type: Mapped[str] = mapped_column(String(32))  # login | clarify | evaluate | simulate | watchlist | opportunity
    status: Mapped[str] = mapped_column(String(16), default="ok")  # ok | error
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    est_model_calls: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON: brand, query, providers, samples...
    cost_usd: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # estimated, see metering.py
    tokens_in: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    tokens_out: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    __table_args__ = (Index("ix_usage_type_created", "event_type", "created_at"),)


class UserQuery(Base):
    """Everything an end user typed into a request, stored in full and as submitted."""
    __tablename__ = "user_queries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    user_email: Mapped[str] = mapped_column(String(254), index=True)
    request_type: Mapped[str] = mapped_column(String(32))  # clarify | evaluate | simulate | watchlist | opportunity
    query: Mapped[str] = mapped_column(Text)                # the category question
    brand: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, index=True)
    locale: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    num_samples: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    providers: Mapped[Optional[str]] = mapped_column(Text, nullable=True)            # JSON list
    competitors: Mapped[Optional[str]] = mapped_column(Text, nullable=True)          # JSON list
    details: Mapped[Optional[str]] = mapped_column(Text, nullable=True)              # JSON: clarifying question/answer pairs
    change_description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)   # simulate only
    status: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)         # ok | error, set when the request finishes
    cost_usd: Mapped[Optional[float]] = mapped_column(Float, nullable=True)          # estimated, see metering.py
