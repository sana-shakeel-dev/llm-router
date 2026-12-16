"""Spend tracking and budget enforcement.

The failure this exists to prevent is not technical. It is a bug in a
retry loop, or a customer pasting a book into a chat box, turning into a
five-figure bill that nobody notices until the invoice arrives.

Three deliberate choices:

**Budgets are per tenant, and checked before the call.** Checking
afterwards tells you how much you have already lost.

**The estimate is deliberately pessimistic.** Output length is unknown
until the model has produced it, so the pre-flight check assumes
``max_output_tokens`` are used. Being wrong in the cheap direction means
occasionally refusing a request that would have fit; being wrong in the
expensive direction means the budget does not work.

**Windows roll, they do not reset on a calendar boundary.** A daily
budget that resets at midnight UTC can be spent twice in 25 minutes --
23:50 and 00:10 -- which is exactly when a runaway loop does its damage.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field


class BudgetExceeded(Exception):
    def __init__(self, tenant: str, spent: float, limit: float,
                 would_cost: float) -> None:
        super().__init__(
            f"tenant {tenant!r} has spent ${spent:.4f} of ${limit:.2f}; "
            f"this request would add ${would_cost:.4f}"
        )
        self.tenant = tenant
        self.spent = spent
        self.limit = limit
        self.would_cost = would_cost


@dataclass
class Budget:
    limit: float                 # USD within the window
    window: float = 86_400.0     # rolling seconds
    name: str = "daily"


@dataclass
class Ledger:
    """Rolling spend per tenant."""
    clock: Callable[[], float] = time.time
    _entries: dict[str, deque] = field(default_factory=dict)

    def _trim(self, tenant: str, window: float) -> deque:
        q = self._entries.setdefault(tenant, deque())
        cutoff = self.clock() - window
        while q and q[0][0] < cutoff:
            q.popleft()
        return q

    def spent(self, tenant: str, window: float = 86_400.0) -> float:
        return sum(amount for _, amount in self._trim(tenant, window))

    def record(self, tenant: str, amount: float) -> float:
        self._entries.setdefault(tenant, deque()).append((self.clock(), amount))
        return amount

    def check(self, tenant: str, would_cost: float, budget: Budget) -> None:
        spent = self.spent(tenant, budget.window)
        if spent + would_cost > budget.limit:
            raise BudgetExceeded(tenant, spent, budget.limit, would_cost)

    def remaining(self, tenant: str, budget: Budget) -> float:
        return max(0.0, budget.limit - self.spent(tenant, budget.window))

    def report(self, window: float = 86_400.0) -> dict[str, float]:
        return {t: self.spent(t, window) for t in sorted(self._entries)}


def estimate_tokens(text: str) -> int:
    """A tokenizer-free estimate, honest about being an estimate.

    Real tokenization needs the model's own vocabulary, and loading five
    tokenizers to make a routing decision is not worth it. The ~4
    characters-per-token heuristic is close enough for choosing a model
    and for a pre-flight budget check, and the **actual** token counts
    from the provider's response are what get billed.

    It is biased slightly high on purpose: under-estimating lets a
    request slip past a budget check it should have failed.
    """
    if not text:
        return 0
    # Whitespace-heavy text (code, JSON) tokenizes worse than prose, so
    # the divisor is a little under 4 rather than exactly 4.
    return max(1, round(len(text) / 3.6))
