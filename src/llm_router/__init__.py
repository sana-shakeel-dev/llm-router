"""llm-router: model selection, fallback, budgets and response caching."""

from .budget import Budget, BudgetExceeded, Ledger, estimate_tokens
from .cache import CacheStats, ResponseCache, cache_key, normalise
from .providers import (
    CATALOGUE,
    Capability,
    Completion,
    ContextTooLong,
    ModelSpec,
    Provider,
    ProviderError,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
    Request,
    ScriptedProvider,
    Tier,
)
from .router import (
    AllProvidersFailed,
    NoEligibleModel,
    Router,
    RouterStats,
    Strategy,
)

__version__ = "0.3.0"

__all__ = [
    "Router", "Strategy", "RouterStats", "NoEligibleModel",
    "AllProvidersFailed",
    "ModelSpec", "Request", "Completion", "Capability", "Tier",
    "Provider", "ScriptedProvider", "CATALOGUE",
    "ProviderError", "RateLimited", "ProviderTimeout",
    "ProviderUnavailable", "ContextTooLong",
    "Budget", "BudgetExceeded", "Ledger", "estimate_tokens",
    "ResponseCache", "CacheStats", "cache_key", "normalise",
    "__version__",
]
