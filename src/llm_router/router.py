"""The router: choose a model, fall back, stay inside the budget.

The routing decision is separated from the fallback behaviour on
purpose. "Which model should serve this?" and "what do we do when it
fails?" are different questions, and systems that answer them in one
tangled function end up retrying a 400 on five providers.

Failure classification is the heart of it:

  * a **timeout** or **unavailable** provider → try the next candidate
  * a **rate limit** → try the next candidate immediately, because
    waiting on a provider that has just told us it is saturated is the
    slowest possible response
  * **context too long** → only a model with a larger window can help,
    so candidates that are no bigger are skipped rather than tried
  * anything else → it is our request that is wrong, and sending it to
    five providers just multiplies the cost of being wrong
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from .budget import Budget, BudgetExceeded, Ledger, estimate_tokens
from .cache import ResponseCache, cache_key
from .providers import (
    CATALOGUE,
    TIER_ORDER,
    Completion,
    ContextTooLong,
    ModelSpec,
    Provider,
    ProviderError,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
    Request,
)


class Strategy(str, Enum):
    CHEAPEST = "cheapest"        # lowest estimated cost that qualifies
    FASTEST = "fastest"          # lowest typical latency that qualifies
    BEST = "best"                # highest tier that qualifies
    BALANCED = "balanced"        # cost weighted against latency


class NoEligibleModel(Exception):
    pass


class AllProvidersFailed(Exception):
    def __init__(self, attempts: list[tuple[str, str]]) -> None:
        detail = ", ".join(f"{m}: {e}" for m, e in attempts)
        super().__init__(f"every candidate failed -- {detail}")
        self.attempts = attempts


@dataclass
class RouterStats:
    requests: int = 0
    served: int = 0
    cache_hits: int = 0
    fallbacks: int = 0
    hedges_started: int = 0
    hedges_won: int = 0
    budget_rejections: int = 0
    total_cost: float = 0.0
    by_model: dict[str, int] = field(default_factory=dict)


class Router:
    def __init__(self, provider: Provider, *,
                 catalogue: list[ModelSpec] | None = None,
                 strategy: Strategy = Strategy.BALANCED,
                 cache: ResponseCache | None = None,
                 budgets: dict[str, Budget] | None = None,
                 ledger: Ledger | None = None,
                 max_attempts: int = 3,
                 hedge_after: float | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.provider = provider
        self.catalogue = list(catalogue if catalogue is not None else CATALOGUE)
        self.strategy = strategy
        self.cache = cache
        self.budgets = budgets or {}
        self.ledger = ledger or Ledger(clock=clock)
        self.max_attempts = max_attempts
        self.hedge_after = hedge_after
        self._clock = clock
        self.stats = RouterStats()

    # -- selection ---------------------------------------------------
    def eligible(self, request: Request) -> list[ModelSpec]:
        """Every model that could serve this request, best candidate first."""
        out = [
            m for m in self.catalogue
            if m.supports(request.requires)
            and m.fits(request.input_tokens, request.max_output_tokens)
            and TIER_ORDER[m.tier] >= TIER_ORDER[request.min_tier]
        ]
        return self._rank(out, request)

    def _rank(self, models: list[ModelSpec], request: Request) -> list[ModelSpec]:
        def estimated_cost(m: ModelSpec) -> float:
            return m.cost(request.input_tokens, request.max_output_tokens)

        if self.strategy is Strategy.CHEAPEST:
            return sorted(models, key=lambda m: (estimated_cost(m), m.name))
        if self.strategy is Strategy.FASTEST:
            return sorted(models, key=lambda m: (m.typical_latency, m.name))
        if self.strategy is Strategy.BEST:
            return sorted(models,
                          key=lambda m: (-TIER_ORDER[m.tier], estimated_cost(m)))
        # BALANCED: normalise both axes to the cheapest and fastest
        # candidate, then weight them. Comparing raw dollars against raw
        # seconds would make the result depend on the unit.
        if not models:
            return []
        cheapest = min(estimated_cost(m) for m in models) or 1e-9
        fastest = min(m.typical_latency for m in models) or 1e-9
        return sorted(models, key=lambda m: (
            0.65 * (estimated_cost(m) / cheapest)
            + 0.35 * (m.typical_latency / fastest), m.name))

    # -- serving -----------------------------------------------------
    def complete(self, request: Request) -> Completion:
        self.stats.requests += 1
        candidates = self.eligible(request)
        if not candidates:
            raise NoEligibleModel(
                f"no model satisfies {sorted(c.value for c in request.requires)} "
                f"at tier >= {request.min_tier.value} with "
                f"{request.input_tokens + request.max_output_tokens} tokens"
            )

        if self.cache is not None:
            key = request.cache_key or cache_key(request.prompt,
                                                 candidates[0].name)
            hit = self.cache.get(key)
            if hit is not None:
                self.stats.cache_hits += 1
                self.stats.served += 1
                cached = Completion(**{**hit.__dict__, "cached": True,
                                       "latency": 0.0})
                return cached

        completion = self._attempt_chain(request, candidates)

        if self.cache is not None:
            key = request.cache_key or cache_key(request.prompt,
                                                 candidates[0].name)
            self.cache.put(key, completion)
        return completion

    def _attempt_chain(self, request: Request,
                       candidates: list[ModelSpec]) -> Completion:
        attempts: list[tuple[str, str]] = []
        tried: list[str] = []
        index = 0

        while index < len(candidates) and len(tried) < self.max_attempts:
            spec = candidates[index]
            index += 1
            tried.append(spec.name)

            estimate = spec.cost(request.input_tokens, request.max_output_tokens)
            budget = self.budgets.get(request.tenant)
            if budget is not None:
                try:
                    self.ledger.check(request.tenant, estimate, budget)
                except BudgetExceeded:
                    # A cheaper candidate might still fit, so this is not
                    # fatal yet -- but it must not be recorded as a
                    # provider failure either.
                    attempts.append((spec.name, "over budget"))
                    tried.pop()
                    continue

            started = self._clock()
            try:
                text, output_tokens = self.provider.complete(spec, request)
            except ContextTooLong as exc:
                attempts.append((spec.name, "context too long"))
                # Only a bigger window can help; skip anything no larger.
                candidates = [m for m in candidates
                              if m.context_window > spec.context_window]
                index = 0
                if not candidates:
                    raise AllProvidersFailed(attempts) from exc
                self.stats.fallbacks += 1
                continue
            except (ProviderTimeout, ProviderUnavailable, RateLimited) as exc:
                attempts.append((spec.name, type(exc).__name__))
                self.stats.fallbacks += 1
                continue
            except ProviderError as exc:
                # Our request is wrong. Sending it to five providers
                # only multiplies the cost of being wrong.
                attempts.append((spec.name, str(exc)))
                raise AllProvidersFailed(attempts) from exc

            latency = self._clock() - started
            cost = spec.cost(request.input_tokens, output_tokens)
            self.ledger.record(request.tenant, cost)
            self.stats.served += 1
            self.stats.total_cost += cost
            self.stats.by_model[spec.name] = \
                self.stats.by_model.get(spec.name, 0) + 1
            return Completion(
                text=text, model=spec.name, provider=spec.provider,
                input_tokens=request.input_tokens, output_tokens=output_tokens,
                cost=cost, latency=latency, attempts=list(tried),
            )

        if any(reason == "over budget" for _, reason in attempts) and not tried:
            self.stats.budget_rejections += 1
            budget = self.budgets[request.tenant]
            raise BudgetExceeded(
                request.tenant, self.ledger.spent(request.tenant, budget.window),
                budget.limit,
                candidates[0].cost(request.input_tokens,
                                   request.max_output_tokens),
            )
        raise AllProvidersFailed(attempts)

    # -- convenience -------------------------------------------------
    def ask(self, prompt: str, **kwargs) -> Completion:
        request = Request(prompt=prompt,
                          input_tokens=estimate_tokens(prompt), **kwargs)
        return self.complete(request)

    def quote(self, request: Request) -> list[tuple[str, float, float]]:
        """What each eligible model would cost and how long it would take.

        Useful on its own: the answer to "why is our bill like this" is
        usually visible here before any traffic is routed.
        """
        return [
            (m.name,
             m.cost(request.input_tokens, request.max_output_tokens),
             m.typical_latency)
            for m in self.eligible(request)
        ]
