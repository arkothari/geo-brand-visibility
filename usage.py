import json
import metering
import sys
import time
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Dict, List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from db import SessionLocal, utcnow
from orm import UsageEvent, User, UserQuery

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
           duration_ms: Optional[int], est_calls: int, detail: Optional[dict],
           cost: Optional[dict] = None) -> None:
    # Never let bookkeeping break the request it is describing.
    try:
        with SessionLocal() as db:
            db.add(UsageEvent(
                user_id=user_id, user_email=user_email, event_type=event_type, status=status,
                duration_ms=duration_ms, est_model_calls=est_calls,
                detail=json.dumps(detail) if detail else None,
                cost_usd=cost["cost_usd"] if cost else None,
                tokens_in=cost["tokens_in"] if cost else None,
                tokens_out=cost["tokens_out"] if cost else None,
            ))
            db.commit()
    except Exception as exc:
        print(f"usage: failed to record {event_type} event: {exc}", file=sys.stderr)


def _save_query(user_id: int, user_email: str, request_type: str, fields: dict) -> Optional[int]:
    try:
        with SessionLocal() as db:
            row = UserQuery(user_id=user_id, user_email=user_email, request_type=request_type, **fields)
            db.add(row)
            db.commit()
            return row.id
    except Exception as exc:
        print(f"usage: failed to save {request_type} query: {exc}", file=sys.stderr)
        return None


def _finish_query(query_id: int, status: str, cost_usd: float) -> None:
    try:
        with SessionLocal() as db:
            db.query(UserQuery).filter(UserQuery.id == query_id).update({"status": status, "cost_usd": cost_usd})
            db.commit()
    except Exception as exc:
        print(f"usage: failed to update query {query_id}: {exc}", file=sys.stderr)


async def save_query(user: User, request_type: str, request, competitors: Optional[List[str]] = None) -> Optional[int]:
    """Store the user's inputs exactly as submitted and return the row id. Never raises."""
    def as_json(value):
        return json.dumps(value) if value else None
    fields = {
        "query": request.query,
        "brand": getattr(request, "brand", None),
        "locale": request.locale,
        "num_samples": getattr(request, "num_samples", None),
        "providers": as_json(getattr(request, "providers", None)),
        "competitors": as_json(competitors),
        "details": as_json([d.model_dump() for d in getattr(request, "details", [])]),
        "change_description": getattr(request, "change_description", None),
    }
    return await run_in_threadpool(_save_query, user.id, user.email, request_type, fields)


async def record(user: User, event_type: str, status: str = "ok", duration_ms: Optional[int] = None,
                 est_calls: int = 0, detail: Optional[dict] = None, cost: Optional[dict] = None) -> None:
    await run_in_threadpool(_write, user.id, user.email, event_type, status, duration_ms, est_calls, detail, cost)


@asynccontextmanager
async def track(user: User, event_type: str, est_calls: int = 0, query_id: Optional[int] = None, **detail):
    """Time a request, total the tokens its AI calls used, and record it as ok or error when it finishes."""
    calls = metering.start()
    started = time.monotonic()
    status = "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        cost = metering.summarize(calls)
        if cost["unpriced"]:
            detail["unpriced_models"] = cost["unpriced"]
        await record(user, event_type, status, int((time.monotonic() - started) * 1000), est_calls, detail, cost)
        if query_id:
            await run_in_threadpool(_finish_query, query_id, status, cost["cost_usd"])


def usage_report(db: Session, days: int) -> Dict:
    now = utcnow()
    since = now - timedelta(days=days)

    rows = (
        db.query(
            UsageEvent.user_email, UsageEvent.event_type, UsageEvent.status,
            func.count(UsageEvent.id), func.coalesce(func.sum(UsageEvent.est_model_calls), 0),
            func.max(UsageEvent.created_at), func.coalesce(func.sum(UsageEvent.cost_usd), 0.0),
        )
        .filter(UsageEvent.created_at >= since)
        .group_by(UsageEvent.user_email, UsageEvent.event_type, UsageEvent.status)
        .all()
    )

    per_user: Dict[str, Dict] = {}
    by_feature: Dict[str, int] = {}
    totals = {"evaluations": 0, "follow_ons": 0, "est_model_calls": 0, "errors": 0, "est_cost_usd": 0.0}
    for email, event_type, status, count, calls, last, cost in rows:
        u = per_user.setdefault(email, {"evaluations": 0, "follow_ons": 0, "est_model_calls": 0,
                                        "errors": 0, "logins": 0, "last_active": None, "est_cost_usd": 0.0})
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
        u["est_cost_usd"] += float(cost)
        totals["est_cost_usd"] += float(cost)
        if status == "error":
            u["errors"] += count
            totals["errors"] += count
        if u["last_active"] is None or last > u["last_active"]:
            u["last_active"] = last

    users = {u.email: u for u in db.query(User).all()}
    by_user: List[Dict] = []
    for email in sorted(set(per_user) | set(users)):
        stats = per_user.get(email, {"evaluations": 0, "follow_ons": 0, "est_model_calls": 0,
                                     "errors": 0, "logins": 0, "last_active": None, "est_cost_usd": 0.0})
        account = users.get(email)
        by_user.append({
            "email": email,
            "name": account.name if account else "(removed)",
            "role": account.role if account else None,
            "is_active": account.is_active if account else False,
            **{**stats, "est_cost_usd": round(stats["est_cost_usd"], 4)},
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
        "totals": {**totals, "est_cost_usd": round(totals["est_cost_usd"], 4), "active_users": sum(1 for r in by_user if r["evaluations"] + r["follow_ons"] > 0)},
        "by_user": by_user,
        "by_feature": by_feature,
        "by_day": by_day,
    }


def questions_report(db: Session, days: int, limit: int = 200) -> List[Dict]:
    """The questions users submitted, newest first, with each request's estimated cost."""
    since = utcnow() - timedelta(days=days)
    rows = (
        db.query(UserQuery)
        .filter(UserQuery.created_at >= since)
        .order_by(UserQuery.created_at.desc(), UserQuery.id.desc())
        .limit(limit)
        .all()
    )

    def listed(raw):
        try:
            return json.loads(raw) if raw else []
        except ValueError:
            return []

    return [{
        "id": r.id,
        "created_at": r.created_at.isoformat() + "Z",
        "user_email": r.user_email,
        "request_type": r.request_type,
        "query": r.query,
        "brand": r.brand,
        "locale": r.locale,
        "num_samples": r.num_samples,
        "providers": listed(r.providers),
        "competitors": listed(r.competitors),
        "details": listed(r.details),
        "change_description": r.change_description,
        "status": r.status,
        "est_cost_usd": r.cost_usd,
    } for r in rows]
