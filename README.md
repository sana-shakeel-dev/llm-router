# llm-router

Model selection, provider fallback, per-tenant cost budgets and a
stampede-safe response cache — the infrastructure around an LLM call rather
than the call itself.

```
45 tests · ruff clean · Python 3.10–3.12 · zero runtime dependencies
```

## The bill is a design decision

Same traffic, same answers, five thousand mixed requests:

| Strategy | Total cost | Per 1k requests | p50 latency | Models used |
|---|---:|---:|---:|---|
| `CHEAPEST` | $2.61 | $0.52 | 0.35s | small-a ×4277, small-b ×484, medium-b ×239 |
| `BALANCED` | $2.61 | $0.52 | 0.35s | same |
| `FASTEST` | $3.18 | $0.64 | **0.30s** | small-b ×4761, medium-a ×239 |
| `BEST` | **$69.68** | $13.94 | 2.40s | large-a ×5000 |

**27x**, for identical traffic. That number is worth knowing before anyone
picks a default, and it is the reason routing belongs in one place rather than
scattered across call sites.

## Input and output are priced separately, and it matters

Output typically costs 3–5x input. A router that averages them is wrong for
every workload that is not balanced — and almost none are. RAG is input-heavy,
code generation is output-heavy, classification is nearly all input.

Two cheap models, cost per 1,000 requests:

| Shape | in/out tokens | small-a | small-b | Cheaper |
|---|---:|---:|---:|---|
| Classification | 400 / 20 | **$0.072** | $0.088 | small-a |
| RAG answer | 6,000 / 400 | **$1.140** | $1.360 | small-a |
| Summarisation | 20,000 / 800 | **$3.480** | $4.320 | small-a |
| Code generation | 1,200 / 2,000 | $1.380 | **$1.040** | small-b |
| Long chat turn | 2,000 / 2,000 | $1.500 | **$1.200** | small-b |

small-a has the lower input price and small-b the lower output price, so
**which model is cheaper depends entirely on the shape of the request.** The
router computes both halves per request rather than ranking models once.

## Failure classification

"Which model should serve this?" and "what do we do when it fails?" are
different questions, and systems that answer them in one tangled function end
up retrying a `400` on five providers.

| Failure | Action | Why |
|---|---|---|
| Timeout | Next candidate | The request may never have arrived |
| Unavailable | Next candidate | Usually a whole provider, so cross the boundary |
| **Rate limited** | Next candidate, **immediately** | Waiting on a provider that just said it is saturated is the slowest possible response |
| **Context too long** | Only models with a **larger window** | Retrying a same-sized model pays for a call to learn what the context window already told us |
| Anything else | **Fail, do not retry** | Our request is wrong; five providers just multiplies the cost of being wrong |

Measured against a regional outage of one provider, 2,000 requests:

| | Served | Failed |
|---|---:|---:|
| No fallback | 1,709 (85.5%) | 291 |
| With fallback | **2,000 (100.0%)** | 0 |

Beta is the first choice for the share of traffic whose shape makes it
cheapest, so a beta outage fails exactly that share. One extra attempt turns
those failures into a slightly larger bill.

Attempts are bounded. Without a bound, one bad request walks the entire
catalogue and you pay for every attempt.

## Budgets

The failure this prevents is not technical. It is a bug in a retry loop, or a
customer pasting a book into a chat box, becoming a five-figure invoice that
nobody notices for a month.

**Checked before the call**, because checking afterwards tells you how much you
have already lost. `test_a_request_over_budget_is_refused_before_the_call`
asserts the provider was never invoked.

**The pre-flight estimate is pessimistic** — it assumes `max_output_tokens` are
used, since output length is unknown until it exists. Being wrong in the cheap
direction occasionally refuses a request that would have fit; being wrong in
the expensive direction means the budget does not work. **Billing uses the real
counts**, so a budget does not drain at the worst-case rate.

**Over budget on the best candidate is not fatal.** A cheaper model may still
fit — that is the entire point of having a router.

**Windows roll.** A daily budget that resets at midnight UTC can be spent twice
in 25 minutes — 23:50 and 00:10 — which is exactly when a runaway loop does its
damage.

## Caching, and the stampede

Caching LLM responses is unusually worthwhile: prompts recur far more than
people expect, and a hit costs nothing and returns in microseconds instead of
seconds.

5,000 requests drawn from prompt pools of different sizes:

| Prompt pool | Hit rate | Spend | Saving |
|---:|---:|---:|---:|
| 50 | 99.0% | $0.02 | **99.0%** |
| 200 | 96.0% | $0.09 | 96.0% |
| 1,000 | 80.2% | $0.43 | 80.2% |
| 5,000 | 30.6% | $1.50 | 30.6% |

Hit rate is a property of **the traffic**, not of the cache. Measure your own
prompt pool before budgeting for one.

Two decisions in the key. **The model is part of it** — serving a small model's
answer to a request that asked for a large one is a silent quality regression,
the worst kind. **Case is preserved** — "python" and "Python" may deserve
different answers, and a cache that merges them is wrong in a way nobody will
debug.

The interesting part is a *miss* on a hot key. Fifty requests arrive together,
all miss, all call the model, all write the same answer — fifty times the cost
at exactly the moment the key is hottest. `get_or_call` is single-flight: the
first caller does the work and the rest wait.
`test_concurrent_misses_call_the_model_once` runs fifty real threads and
requires exactly one model call.

If the leader fails, the followers call for themselves rather than inheriting
the failure. A stampede is a cost problem; a refused request is a correctness
problem.

## A measurement bug in my own benchmark

The caching section first reported a **0% saving at every hit rate**, which was
obviously wrong and took a while to see why.

A cached `Completion` keeps the `cost` field of the call that produced it —
deliberately, so callers can see what the answer would have cost. The benchmark
summed `done.cost` across every request, charging full price for every hit.

The fix is to report `router.stats.total_cost`, which only advances on a real
call. The saving column now tracks the hit rate exactly, which is the sanity
check that was missing the first time: a result that does not move when its
input moves is not a result.

## Usage

```python
from llm_router import Router, Strategy, Budget, ResponseCache

router = Router(
    my_provider,
    strategy=Strategy.BALANCED,
    cache=ResponseCache(max_entries=10_000, ttl=3600),
    budgets={"acme": Budget(limit=50.0, window=86_400)},
    max_attempts=3,
)

answer = router.ask("Summarise this ticket", tenant="acme")
print(answer.model, f"${answer.cost:.5f}", answer.attempts)

# What would each eligible model cost?
router.quote(request)
# [('small-b', 0.0004, 0.30), ('small-a', 0.00045, 0.35), ...]
```

`quote()` is useful on its own: the answer to "why is our bill like this" is
usually visible there before any traffic is routed.

## Layout

```
src/llm_router/
  providers.py  model specs, pricing, the provider boundary
  budget.py     rolling per-tenant spend, pre-flight checks
  cache.py      TTL + LRU cache with single-flight on misses
  router.py     selection strategies, fallback, failure classification
tests/
  test_selection.py  strategies, capabilities, context fit
  test_fallback.py   failure classification, bounded attempts
  test_budget.py     enforcement, rolling windows, real-usage billing
  test_cache.py      keys, expiry, eviction, the 50-thread stampede
benchmarks/
  routing_bench.py
```

The provider boundary is an interface. Real routing bugs live in the failure
paths — what happens on the third timeout, whether a rate limit is retried on
the same model or escalated — and those are not reachable against a live API.

## Running it

```bash
pip install -e ".[dev]"
pytest -q
ruff check .
python benchmarks/routing_bench.py
```

## License

MIT
