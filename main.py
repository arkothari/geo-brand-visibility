import logging
import os
import secrets
import sys
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from starlette.middleware.sessions import SessionMiddleware

load_dotenv()

import usage
from auth import active_user, bootstrap_admin, user_from_session
from db import SessionLocal, get_db, init_db
from models import (
    ClarifyRequest, ClarifyResponse,
    EvaluationRequest, EvaluationResponse,
    SimulationRequest, SimulationResult,
    WatchlistRequest, WatchlistResponse,
    OpportunityRequest, OpportunityResponse,
)
from orm import User
from routers import admin as admin_router
from routers import auth as auth_router
from services.llm_service import LLMService
from services.evaluator import BrandEvaluator
from services.providers import ClaudeProvider, OpenAIProvider, GeminiProvider, PerplexityProvider


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(name)s: %(message)s")
logger = logging.getLogger("geo")

NOT_AVAILABLE = "The analysis service isn't available right now. Please contact your administrator."
NO_MODELS = "None of the selected AI models are available. Pick a different one, or contact your administrator."


def _clean_names(names, limit: int = 5):
    """Trim, drop blanks and case-insensitive duplicates, keep the first `limit`."""
    seen, out = set(), []
    for n in names:
        n = " ".join(str(n).split())[:60]
        if n and n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return out[:limit]


def _failure(exc: Exception, action: str) -> HTTPException:
    """Log the real error with a short reference and give the user a plain message.
    Raw provider errors can include request IDs and internals, and mean nothing to a user."""
    ref = secrets.token_hex(4)
    logger.error("%s failed [ref %s]: %s", action, ref, exc, exc_info=exc)
    if any(k in type(exc).__name__.lower() for k in ("ratelimit", "overloaded", "timeout", "connection")):
        msg = "The AI services are busy right now. Please wait a minute and try again."
    else:
        msg = "Something went wrong while running this analysis. Please try again."
    return HTTPException(status_code=500, detail=f"{msg} (reference {ref})")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    with SessionLocal() as db:
        bootstrap_admin(db)
    yield


# The auto-generated /docs and /openapi.json would be reachable without signing in.
app = FastAPI(
    title="GEO Visibility",
    description="Measure your brand's visibility across AI models",
    version="2.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# ── Sessions ────────────────────────────────────────────────────────────────
SESSION_HTTPS_ONLY = os.getenv("SESSION_HTTPS_ONLY", "0") == "1"
SESSION_HOURS = int(os.getenv("SESSION_HOURS", "12"))
SECRET_KEY = os.getenv("SECRET_KEY", "")
if not SECRET_KEY:
    if SESSION_HTTPS_ONLY:
        raise RuntimeError("SECRET_KEY must be set when SESSION_HTTPS_ONLY=1 (it signs the login cookie).")
    SECRET_KEY = secrets.token_urlsafe(32)
    print("WARNING: SECRET_KEY is not set; using a temporary key, so everyone is signed out "
          "whenever the server restarts. Set SECRET_KEY in .env.", file=sys.stderr)

app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    session_cookie="geo_session",
    max_age=SESSION_HOURS * 3600,
    same_site="lax",
    https_only=SESSION_HTTPS_ONLY,
)


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    """Reject state-changing requests that a different website triggered from a signed-in browser."""
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("origin")
        if origin and urlparse(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)
    return await call_next(request)


app.include_router(auth_router.router)
app.include_router(admin_router.router)

# ── AI services ─────────────────────────────────────────────────────────────
anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
if not anthropic_key:
    print("WARNING: ANTHROPIC_API_KEY is not set — required for analysis.", file=sys.stderr)

all_providers = [
    ClaudeProvider(api_key=anthropic_key),
    OpenAIProvider(api_key=os.getenv("OPENAI_API_KEY", "")),
    GeminiProvider(api_key=os.getenv("GOOGLE_API_KEY", "")),
    PerplexityProvider(api_key=os.getenv("PERPLEXITY_API_KEY", "")),
]

llm_service = LLMService(api_key=anthropic_key)
evaluator = BrandEvaluator(llm_service=llm_service, providers=all_providers)

_provider_map = {p.name: p for p in all_providers}

# Only public assets live in /static; the app's own pages are served through the guarded routes below.
app.mount("/static", StaticFiles(directory="static"), name="static")

NO_STORE = {"Cache-Control": "no-store"}  # so Back after signing out doesn't show a cached page


# ── Pages ───────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def app_page(request: Request, db: Session = Depends(get_db)):
    user = user_from_session(request, db)
    if user is None:
        return RedirectResponse("/login", status_code=303)
    if user.must_change_password:
        return RedirectResponse("/account", status_code=303)
    return FileResponse("pages/index.html", headers=NO_STORE)


@app.get("/login", include_in_schema=False)
def login_page(request: Request, db: Session = Depends(get_db)):
    user = user_from_session(request, db)
    if user is not None:
        return RedirectResponse("/account" if user.must_change_password else "/", status_code=303)
    return FileResponse("pages/login.html", headers=NO_STORE)


@app.get("/account", include_in_schema=False)
def account_page(request: Request, db: Session = Depends(get_db)):
    user = user_from_session(request, db)
    if user is None:
        return RedirectResponse("/login", status_code=303)
    # Reached only for the mandatory first-sign-in change; afterwards an admin resets passwords.
    if not user.must_change_password:
        return RedirectResponse("/", status_code=303)
    return FileResponse("pages/account.html", headers=NO_STORE)


@app.get("/admin", include_in_schema=False)
def admin_page(request: Request, db: Session = Depends(get_db)):
    user = user_from_session(request, db)
    if user is None:
        return RedirectResponse("/login", status_code=303)
    if user.must_change_password:
        return RedirectResponse("/account", status_code=303)
    if user.role != "admin":
        return RedirectResponse("/", status_code=303)
    return FileResponse("pages/admin.html", headers=NO_STORE)


# ── API ─────────────────────────────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/api/providers")
async def get_providers(_: User = Depends(active_user)):
    return [
        {"name": p.name, "label": p.label, "color": p.color, "configured": p.is_configured}
        for p in all_providers
    ]


def _select_providers(names):
    selected = [
        _provider_map[name]
        for name in names
        if name in _provider_map and _provider_map[name].is_configured
    ]
    if not selected:
        raise HTTPException(status_code=400, detail=NO_MODELS)
    return selected


@app.post("/api/clarify", response_model=ClarifyResponse)
async def clarify_query(request: ClarifyRequest, user: User = Depends(active_user)):
    if not anthropic_key:
        raise HTTPException(status_code=503, detail=NOT_AVAILABLE)
    query_id = await usage.save_query(user, "clarify", request)
    try:
        async with usage.track(user, "clarify", usage.estimate_calls("clarify"), query_id=query_id,
                               query=usage.clip(request.query), locale=request.locale):
            questions = await llm_service.generate_clarifying_questions(request.query, request.locale)
        return {"questions": questions}
    except Exception as e:
        raise _failure(e, "clarifying questions")


@app.post("/api/evaluate", response_model=EvaluationResponse)
async def evaluate_brand(request: EvaluationRequest, user: User = Depends(active_user)):
    if not anthropic_key:
        raise HTTPException(status_code=503, detail=NOT_AVAILABLE)

    selected = _select_providers(request.providers)

    query_id = await usage.save_query(user, "evaluate", request, competitors=request.competitors)
    try:
        async with usage.track(
            user, "evaluate", usage.estimate_calls("evaluate", len(selected), request.num_samples), query_id=query_id,
            brand=request.brand, query=usage.clip(request.query), locale=request.locale,
            providers=[p.name for p in selected], samples=request.num_samples,
            clarifying_answers=len(request.details), competitors=_clean_names(request.competitors),
        ):
            result = await evaluator.evaluate(
                query=request.query,
                brand=request.brand,
                num_samples=request.num_samples,
                providers=selected,
                locale=request.locale,
                details=[d.model_dump() for d in request.details],
                competitors=_clean_names(request.competitors),
            )
        return result
    except Exception as e:
        raise _failure(e, "evaluation")


@app.post("/api/simulate", response_model=SimulationResult)
async def simulate_impact(request: SimulationRequest, user: User = Depends(active_user)):
    if not anthropic_key:
        raise HTTPException(status_code=503, detail=NOT_AVAILABLE)

    selected = _select_providers(request.providers)

    query_id = await usage.save_query(user, "simulate", request)
    try:
        async with usage.track(
            user, "simulate", usage.estimate_calls("simulate", len(selected), request.num_samples), query_id=query_id,
            brand=request.brand, query=usage.clip(request.query), locale=request.locale,
            providers=[p.name for p in selected], samples=request.num_samples,
            change=usage.clip(request.change_description),
        ):
            result = await evaluator.simulate(
                query=request.query,
                brand=request.brand,
                change_description=request.change_description,
                num_samples=request.num_samples,
                providers=selected,
                locale=request.locale,
                details=[d.model_dump() for d in request.details],
            )
        return result
    except Exception as e:
        raise _failure(e, "simulation")


@app.post("/api/watchlist", response_model=WatchlistResponse)
async def competitor_watchlist(request: WatchlistRequest, user: User = Depends(active_user)):
    if not anthropic_key:
        raise HTTPException(status_code=503, detail=NOT_AVAILABLE)

    selected = _select_providers(request.providers)

    clean = [c.strip() for c in request.competitors if c.strip()]
    if not clean:
        raise HTTPException(status_code=400, detail="At least one competitor name is required.")
    if len(clean) > 5:
        raise HTTPException(status_code=400, detail="Maximum 5 competitors allowed.")

    query_id = await usage.save_query(user, "watchlist", request, competitors=request.competitors)
    try:
        async with usage.track(
            user, "watchlist", usage.estimate_calls("watchlist", len(selected), request.num_samples, len(clean)), query_id=query_id,
            brand=request.brand, query=usage.clip(request.query), locale=request.locale,
            providers=[p.name for p in selected], samples=request.num_samples, competitors=clean,
        ):
            result = await evaluator.watchlist(
                query=request.query,
                brand=request.brand,
                competitors=clean,
                num_samples=request.num_samples,
                providers=selected,
                locale=request.locale,
                details=[d.model_dump() for d in request.details],
            )
        return result
    except Exception as e:
        raise _failure(e, "watchlist")


@app.post("/api/opportunity", response_model=OpportunityResponse)
async def opportunity_map(request: OpportunityRequest, user: User = Depends(active_user)):
    if not anthropic_key:
        raise HTTPException(status_code=503, detail=NOT_AVAILABLE)
    query_id = await usage.save_query(user, "opportunity", request, competitors=request.known_competitors)
    try:
        async with usage.track(
            user, "opportunity", usage.estimate_calls("opportunity"), query_id=query_id,
            brand=request.brand, query=usage.clip(request.query), locale=request.locale,
        ):
            result = await evaluator.opportunity_map(
                query=request.query,
                brand=request.brand,
                known_competitors=[c.strip()[:60] for c in request.known_competitors if c.strip()],
                locale=request.locale,
                details=[d.model_dump() for d in request.details],
            )
        return result
    except ValueError as e:
        if str(e).startswith("Could not generate opportunity dimensions"):
            raise HTTPException(status_code=422, detail="Couldn't generate the query angles this time. Please try again.")
        raise _failure(e, "opportunity map")
    except Exception as e:
        raise _failure(e, "opportunity map")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8001))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
