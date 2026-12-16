"""Price the routing decisions against a realistic mixed workload.

  1. What does each strategy cost and how fast is it?
  2. What does caching actually save at realistic hit rates?
  3. How much does fallback buy during a provider outage?
  4. Where does the money go -- input or output?

Run: python benchmarks/routing_bench.py
"""
from __future__ import annotations

import random
import statistics

from llm_router import (
    CATALOGUE,
    Capability,
    Ledger,
    ProviderUnavailable,
    Request,
    ResponseCache,
    Router,
    ScriptedProvider,
    Strategy,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1_700_000_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, s: float) -> float:
        self.now += s
        return self.now


# A workload shaped like a real product: mostly cheap classification,
# some RAG, a little code generation. The shapes matter more than the
# volumes, because they are what move the bill.
WORKLOAD = [
    ("classification", 0.55, 400, 20, frozenset({Capability.CHAT})),
    ("rag-answer", 0.30, 6_000, 400, frozenset({Capability.CHAT})),
    ("code-gen", 0.10, 1_200, 2_000, frozenset({Capability.CHAT})),
    ("tool-use", 0.05, 2_000, 600,
     frozenset({Capability.CHAT, Capability.TOOLS})),
]


def sample_requests(n: int, seed: int = 7) -> list[Request]:
    rng = random.Random(seed)
    kinds = [k for k in WORKLOAD]
    weights = [k[1] for k in WORKLOAD]
    out = []
    for _i in range(n):
        name, _, inp, outp, caps = rng.choices(kinds, weights)[0]
        # A small pool of recurring prompts per kind, which is what
        # makes caching worth anything at all.
        variant = rng.randint(0, 199)
        out.append(Request(
            prompt=f"{name}-{variant}", input_tokens=inp,
            max_output_tokens=outp, requires=caps, tenant="acme",
        ))
    return out


def run(router: Router, requests: list[Request], clock: Clock) -> dict:
    latencies, notional, cached = [], [], 0
    for request in requests:
        done = router.complete(request)
        latencies.append(done.latency)
        notional.append(done.cost)
        cached += bool(done.cached)
    return {
        # What was actually spent. A cached Completion keeps the cost
        # field of the call that produced it, so summing done.cost
        # charges for every hit as though it were a miss -- which made
        # the first version of section 2 report a 0% saving.
        "cost": router.stats.total_cost,
        "notional": sum(notional),
        "p50": statistics.median(latencies),
        "p95": sorted(latencies)[int(len(latencies) * 0.95)],
        "cached": cached,
        "models": dict(sorted(router.stats.by_model.items())),
    }


def _provider(clock: Clock, *, latency_scale: float = 1.0):
    def responder(spec, request, n):
        clock.advance(spec.typical_latency * latency_scale)
        # Models rarely emit the full budget; 55% is a realistic average.
        return ("x" * 10, max(1, int(request.max_output_tokens * 0.55)))
    return ScriptedProvider(responder=responder)


def bench_strategies() -> None:
    print("1. Strategy comparison, 5,000 mixed requests")
    print("   strategy     total cost   per 1k req   p50 lat   models used")
    requests = sample_requests(5_000)
    for strategy in Strategy:
        clock = Clock()
        router = Router(_provider(clock), catalogue=list(CATALOGUE),
                        strategy=strategy, clock=clock,
                        ledger=Ledger(clock=clock))
        r = run(router, requests, clock)
        used = ", ".join(f"{k}:{v}" for k, v in r["models"].items())
        print(f"   {strategy.value:<11} ${r['cost']:>9.2f}   "
              f"${r['cost'] / 5:>8.2f}   {r['p50']:>6.2f}s   {used}")
    print("   Same traffic, same answers, different bills. The gap between")
    print("   cheapest and best is the number worth knowing before anyone")
    print("   picks a default.")
    print()


def bench_cache() -> None:
    print("2. What caching saves (cheapest routing, 5,000 requests)")
    print("   prompt pool   hit rate   cost      saving   p50 latency")
    for pool in (50, 200, 1_000, 5_000):
        clock = Clock()
        rng = random.Random(11)
        requests = [
            Request(prompt=f"q-{rng.randint(0, pool - 1)}",
                    input_tokens=2_000, max_output_tokens=400, tenant="acme")
            for _ in range(5_000)
        ]
        baseline_clock = Clock()
        baseline = Router(_provider(baseline_clock), catalogue=list(CATALOGUE),
                          strategy=Strategy.CHEAPEST, clock=baseline_clock,
                          ledger=Ledger(clock=baseline_clock))
        base = run(baseline, requests, baseline_clock)

        cache = ResponseCache(max_entries=2_000, ttl=3_600, clock=clock)
        router = Router(_provider(clock), catalogue=list(CATALOGUE),
                        strategy=Strategy.CHEAPEST, clock=clock, cache=cache,
                        ledger=Ledger(clock=clock))
        r = run(router, requests, clock)
        saving = (1 - r["cost"] / base["cost"]) * 100
        print(f"   {pool:>11,}   {cache.stats.hit_rate * 100:>7.1f}%   "
              f"${r['cost']:>7.2f}   {saving:>5.1f}%   {r['p50']:>6.2f}s")
    print("   Hit rate is a property of the traffic, not of the cache: the")
    print("   same cache saves almost everything on a small prompt pool and")
    print("   much less once the pool outgrows it. Measure your own pool")
    print("   before budgeting for a cache.")
    print()


def bench_outage() -> None:
    print("3. A provider outage, with and without fallback")
    requests = sample_requests(2_000, seed=3)
    for enabled in (False, True):
        clock = Clock()

        def responder(spec, request, n, _clock=clock):
            if spec.provider == "beta":
                raise ProviderUnavailable("regional outage")
            _clock.advance(spec.typical_latency)
            return ("x", max(1, int(request.max_output_tokens * 0.55)))

        router = Router(ScriptedProvider(responder=responder),
                        catalogue=list(CATALOGUE), strategy=Strategy.CHEAPEST,
                        clock=clock, ledger=Ledger(clock=clock),
                        max_attempts=4 if enabled else 1)
        served = failed = 0
        for request in requests:
            try:
                router.complete(request)
                served += 1
            except Exception:  # noqa: BLE001 - counting, not handling
                failed += 1
        label = "with fallback" if enabled else "no fallback"
        print(f"   {label:<16} served {served:>5,} / {len(requests):,}  "
              f"({served / len(requests) * 100:>5.1f}%)   "
              f"failed {failed:>5,}")
    print("   Beta is the first choice for the share of traffic whose shape")
    print("   makes it cheapest, so a beta outage fails exactly that share")
    print("   and leaves the rest untouched. One extra attempt turns those")
    print("   failures into a slightly larger bill instead of errors.")
    print()


def bench_cost_shape() -> None:
    print("4. Where the money goes, by request shape (small-a vs small-b)")
    print("   shape               in/out tokens   small-a    small-b   winner")
    a = next(m for m in CATALOGUE if m.name == "small-a")
    b = next(m for m in CATALOGUE if m.name == "small-b")
    shapes = [
        ("classification", 400, 20),
        ("RAG answer", 6_000, 400),
        ("summarisation", 20_000, 800),
        ("code generation", 1_200, 2_000),
        ("long chat turn", 2_000, 2_000),
    ]
    for name, inp, outp in shapes:
        ca, cb = a.cost(inp, outp) * 1_000, b.cost(inp, outp) * 1_000
        winner = "small-a" if ca < cb else "small-b"
        print(f"   {name:<18} {inp:>7,}/{outp:<6,}  ${ca:>7.3f}   ${cb:>7.3f}"
              f"   {winner}")
    print("   Per 1,000 requests. small-a is cheaper on input, small-b on")
    print("   output -- so the cheaper model depends entirely on the shape")
    print("   of the traffic. A router that averages the two prices is")
    print("   wrong for every workload that is not balanced.")
    print()


if __name__ == "__main__":
    print("=" * 76)
    print("llm-router benchmarks")
    print("=" * 76)
    print()
    bench_strategies()
    bench_cache()
    bench_outage()
    bench_cost_shape()
