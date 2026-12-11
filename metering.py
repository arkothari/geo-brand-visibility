"""Counts the tokens each AI call uses during a request, so its cost can be estimated.

Prices are USD per million tokens (input, output). They are estimates for budgeting, not billing data:
check them against each provider's price list and edit here when they change. Per-request fees
(e.g. Perplexity's search fee) are not included. A model missing from the table is counted as unpriced.
"""
import contextvars
from typing import Dict, List, Tuple

PRICES: Dict[str, Tuple[float, float]] = {
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-5": (3.00, 15.00),
    "gpt-4o-mini": (0.15, 0.60),
    "sonar": (1.00, 1.00),
    "gemini-3.6-flash": (0.30, 2.50),
}

_calls: contextvars.ContextVar = contextvars.ContextVar("model_calls", default=None)


def start() -> list:
    """Begin counting for the current request. Tasks it spawns share the same list."""
    calls: list = []
    _calls.set(calls)
    return calls


def record(model: str, tokens_in, tokens_out) -> None:
    calls = _calls.get()
    if calls is not None:
        calls.append((model, int(tokens_in or 0), int(tokens_out or 0)))


def summarize(calls: List[Tuple[str, int, int]]) -> Dict:
    cost, t_in, t_out, unpriced = 0.0, 0, 0, set()
    for model, tin, tout in calls:
        t_in += tin
        t_out += tout
        price = PRICES.get(model)
        if price is None:
            unpriced.add(model)
        else:
            cost += tin / 1e6 * price[0] + tout / 1e6 * price[1]
    return {"cost_usd": round(cost, 6), "tokens_in": t_in, "tokens_out": t_out, "unpriced": sorted(unpriced)}
