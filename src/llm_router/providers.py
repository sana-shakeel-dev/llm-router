"""Model descriptions and the provider boundary.

Routing decisions are made from a small amount of information about each
model -- price, typical latency, context window, capabilities -- so that
information lives in one declarative place rather than being implied by
an if-chain in the router.

Prices are **per million tokens**, which is how every provider now
quotes them, and input and output are priced separately because output
is typically 3-5x more expensive. A router that averages the two will
systematically misprice any workload that is not balanced, and almost
none are: retrieval-augmented generation is input-heavy, code generation
is output-heavy, and classification is nearly all input.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class Capability(str, Enum):
    CHAT = "chat"
    JSON_MODE = "json_mode"
    TOOLS = "tools"
    VISION = "vision"
    LONG_CONTEXT = "long_context"


class Tier(str, Enum):
    """Rough quality bands, used for "no worse than" constraints."""
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


TIER_ORDER = {Tier.SMALL: 0, Tier.MEDIUM: 1, Tier.LARGE: 2}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    tier: Tier
    input_per_mtok: float          # USD per 1,000,000 input tokens
    output_per_mtok: float
    context_window: int
    typical_latency: float         # seconds for a short completion
    capabilities: frozenset[Capability] = frozenset({Capability.CHAT})

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok / 1_000_000
                + output_tokens * self.output_per_mtok / 1_000_000)

    def supports(self, needed: frozenset[Capability]) -> bool:
        return needed <= self.capabilities

    def fits(self, input_tokens: int, max_output: int) -> bool:
        return input_tokens + max_output <= self.context_window


@dataclass
class Request:
    prompt: str
    input_tokens: int
    max_output_tokens: int = 512
    requires: frozenset[Capability] = frozenset({Capability.CHAT})
    min_tier: Tier = Tier.SMALL
    tenant: str = "default"
    cache_key: str | None = None


@dataclass
class Completion:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    cost: float
    latency: float
    cached: bool = False
    attempts: list[str] = field(default_factory=list)
    hedged: bool = False


class ProviderError(Exception):
    """Base for anything that should make the router try elsewhere."""


class RateLimited(ProviderError):
    def __init__(self, retry_after: float = 1.0) -> None:
        super().__init__(f"rate limited, retry after {retry_after}s")
        self.retry_after = retry_after


class ProviderTimeout(ProviderError):
    pass


class ProviderUnavailable(ProviderError):
    pass


class ContextTooLong(ProviderError):
    """Not retryable elsewhere unless the other model has more context."""


class Provider(Protocol):
    def complete(self, spec: ModelSpec, request: Request) -> tuple[str, int]:
        """Return (text, output_tokens) or raise a ProviderError."""


@dataclass
class ScriptedProvider:
    """A provider a test can drive precisely.

    Real routing bugs live in the failure paths -- what happens on the
    third timeout, whether a rate limit is retried on the same model or
    escalated. Those are not reachable against a live API, so the
    boundary is an interface and tests script it.
    """
    responder: Callable[[ModelSpec, Request, int], Any] | None = None
    latency: float = 0.0
    clock_advance: Callable[[float], Any] | None = None
    calls: list[tuple[str, str]] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def complete(self, spec: ModelSpec, request: Request) -> tuple[str, int]:
        self.counts[spec.name] = self.counts.get(spec.name, 0) + 1
        self.calls.append((spec.name, request.prompt[:30]))
        if self.clock_advance is not None and self.latency:
            self.clock_advance(self.latency)
        elif self.latency:
            time.sleep(self.latency)
        if self.responder is None:
            return (f"[{spec.name}] ok", max(1, request.max_output_tokens // 4))
        result = self.responder(spec, request, self.counts[spec.name])
        if isinstance(result, BaseException):
            raise result
        return result


# A catalogue shaped like the real market: a cheap small model, a
# mid-tier workhorse, and an expensive large model, across two
# providers so failover can cross a provider boundary.
CATALOGUE = [
    ModelSpec("small-a", "alpha", Tier.SMALL, 0.15, 0.60, 128_000, 0.35,
              frozenset({Capability.CHAT, Capability.JSON_MODE})),
    ModelSpec("medium-a", "alpha", Tier.MEDIUM, 1.00, 3.00, 200_000, 0.90,
              frozenset({Capability.CHAT, Capability.JSON_MODE,
                         Capability.TOOLS})),
    ModelSpec("large-a", "alpha", Tier.LARGE, 5.00, 15.00, 200_000, 2.40,
              frozenset({Capability.CHAT, Capability.JSON_MODE,
                         Capability.TOOLS, Capability.VISION,
                         Capability.LONG_CONTEXT})),
    ModelSpec("small-b", "beta", Tier.SMALL, 0.20, 0.40, 64_000, 0.30,
              frozenset({Capability.CHAT})),
    ModelSpec("medium-b", "beta", Tier.MEDIUM, 0.80, 2.40, 128_000, 1.10,
              frozenset({Capability.CHAT, Capability.TOOLS})),
]
