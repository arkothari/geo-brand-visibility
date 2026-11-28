import json
import sys
import time
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Dict, List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from db import SessionLocal, utcnow
from orm import UsageEvent, User

EVALUATIONS = "evaluate"
FOLLOW_ONS = ("simulate", "watchlist", "opportunity")
NOT_ACTIVITY = ("login",)

_QUERY_LIMIT = 300


def estimate_calls(kind: str, providers: int = 0, samples: int = 0, competitors: int = 0) -> int:
    """Rough count of AI model calls a request makes. An estimate, not billing data."""
    queries = providers * samples
    if kind == "clarify":
        return 1
    if kind == "evaluate":
        return queries + 4        # competitors, sentiment, positioning, recommendations
    if kind == "simulate":
        return queries + 1        # positioning
    if kind == "watchlist":
        return queries + 1 + competitors   # positioning for the brand and each competitor
    if kind == "opportunity":
        return 1 + 12 + 6         # angles, 6 x 2 answers, 6 rival extractions
    return 0


def clip(text: Optional[str]) -> str:
    return (text or "")[:_QUERY_LIMIT]


def _write(user_id: Optional[int], user_email: str, event_type: str, status: str,
           duration_ms: Optional[int], est_calls: int, detail: Optional[dict]) -> None:
    # Never let bookkeeping break the request it is describing.
    try:
        with SessionLocal() as db:
            db.add(UsageEvent(
                user_id=user_id, user_email=user_email, event_type=event_type, status=status,
                duration_ms=duration_ms, est_model_calls=est_calls,
                detail=json.dumps(detail) if detail else None,
            ))
            db.commit()
    except Exception as exc:
        print(f"usage: failed to record {event_type} event: {exc}", file=sys.stderr)


async def record(user: User, event_type: str, status: str = "ok", duration_ms: Optional[int] = None,
                 est_calls: int = 0, detail: Optional[dict] = None) -> None:
    await run_in_threadpool(_write, user.id, user.email, event_type, status, duration_ms, est_calls, detail)


@asynccontextmanager
async def track(user: User, event_type: str, est_calls: int = 0, **detail):
    """Time a request and record it as ok or error when it finishes."""
    started = time.monotonic()
    status = "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        await record(user, event_type, status, int((time.monotonic() - started) * 1000), est_calls, detail)


def usage_report(db: Session, days: int) -> Dict:
    now = utcnow()
    since = now - timedelta(days=days)

    rows = (
        db.query(
            UsageEvent.user_email, UsageEvent.event_type, UsageEvent.status,
            func.count(UsageEvent.id), func.coalesce(func.sum(UsageEvent.est_model_calls), 0),
            func.max(UsageEvent.created_at),
        )
        .filter(UsageEvent.created_at >= since)
        .group_by(UsageEvent.user_email, UsageEvent.event_type, UsageEvent.status)
        .all()
    )

    per_user: Dict[str, Dict] = {}
    by_feature: Dict[str, int] = {}
    totals = {"evaluations": 0, "follow_ons": 0, "est_model_calls": 0, "errors": 0}
    for email, event_type, status, count, calls, last in rows:
        u = per_user.setdefault(email, {"evaluations": 0, "follow_ons": 0, "est_model_calls": 0,
                                        "errors": 0, "logins": 0, "last_active": None})
        if event_type in NOT_ACTIVITY:
            u["logins"] += count
            continue
        by_feature[event_type] = by_feature.get(event_type, 0) + count
        if event_type == EVALUATIONS:
            u["evaluations"] += count
            totals["evaluations"] += count
        elif event_type in FOLLOW_ONS:
            u["follow_ons"] += count
            totals["follow_ons"] += count
        u["est_model_calls"] += int(calls)
        totals["est_model_calls"] += int(calls)
        if status == "error":
            u["errors"] += count
            totals["errors"] += count
        if u["last_active"] is None or last > u["last_active"]:
            u["last_active"] = last

    users = {u.email: u for u in db.query(User).all()}
    by_user: List[Dict] = []
    for email in sorted(set(per_user) | set(users)):
        stats = per_user.get(email, {"evaluations": 0, "follow_ons": 0, "est_model_calls": 0,
                                     "errors": 0, "logins": 0, "last_active": None})
        account = users.get(email)
        by_user.append({
            "email": email,
            "name": account.name if account else "(removed)",
            "role": account.role if account else None,
            "is_active": account.is_active if account else False,
            **stats,
            "last_active": stats["last_active"].isoformat() + "Z" if stats["last_active"] else None,
        })
    by_user.sort(key=lambda r: (-(r["evaluations"] + r["follow_ons"]), r["email"]))

    # Per-day series, grouped here (not in SQL) so it behaves the same on SQLite and Postgres.
    stamps = (
        db.query(UsageEvent.created_at, UsageEvent.event_type)
        .filter(UsageEvent.created_at >= since, UsageEvent.event_type.notin_(NOT_ACTIVITY),
                UsageEvent.event_type != "clarify")
        .all()
    )
    day_counts: Dict[str, Dict[str, int]] = {}
    for created_at, event_type in stamps:
        d = day_counts.setdefault(created_at.date().isoformat(), {"evaluations": 0, "follow_ons": 0})
        d["evaluations" if event_type == EVALUATIONS else "follow_ons"] += 1
    by_day = []
    for offset in range(days - 1, -1, -1):
        key = (now - timedelta(days=offset)).date().isoformat()
        by_day.append({"date": key, **day_counts.get(key, {"evaluations": 0, "follow_ons": 0})})

    return {
        "days": days,
        "totals": {**totals, "active_users": sum(1 for r in by_user if r["evaluations"] + r["follow_ons"] > 0)},
        "by_user": by_user,
        "by_feature": by_feature,
        "by_day": by_day,
    }
