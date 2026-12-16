"""Caching, and the stampede a naive cache causes."""
import threading
import time

import pytest

from llm_router import (
    CATALOGUE,
    Request,
    ResponseCache,
    Router,
    ScriptedProvider,
    Strategy,
    cache_key,
    normalise,
)


def test_a_repeated_prompt_is_served_from_cache(clock):
    provider = ScriptedProvider(clock_advance=clock.advance)
    router = Router(provider, catalogue=list(CATALOGUE), clock=clock,
                    cache=ResponseCache(clock=clock), strategy=Strategy.CHEAPEST)
    req = Request(prompt="what is the capital of France", input_tokens=10)

    first = router.complete(req)
    second = router.complete(req)

    assert len(provider.calls) == 1
    assert second.cached is True
    assert second.text == first.text
    assert router.stats.cache_hits == 1


def test_a_cache_hit_costs_nothing_and_returns_instantly(clock):
    provider = ScriptedProvider(latency=2.0, clock_advance=clock.advance)
    router = Router(provider, catalogue=list(CATALOGUE), clock=clock,
                    cache=ResponseCache(clock=clock))
    req = Request(prompt="hello", input_tokens=10, tenant="acme")

    first = router.complete(req)
    before = clock.now
    second = router.complete(req)

    assert first.latency >= 2.0
    assert second.latency == 0.0
    assert clock.now == before, "a cache hit consumed wall clock"
    assert router.ledger.spent("acme") == pytest.approx(first.cost)


def test_whitespace_differences_do_not_miss():
    assert normalise("hello   world") == normalise(" hello world ")
    assert normalise("a\n\nb") == "a b"


def test_case_is_preserved_in_the_key():
    """"python" and "Python" may deserve different answers, and a cache
    that merges them is wrong in a way nobody will debug."""
    assert cache_key("python", "m") != cache_key("Python", "m")


def test_the_model_is_part_of_the_key():
    """An answer from a small model must not be served to a request that
    asked for a large one -- a silent quality regression."""
    assert cache_key("same prompt", "small-a") != cache_key("same prompt",
                                                            "large-a")


def test_entries_expire(clock):
    cache = ResponseCache(ttl=60, clock=clock)
    cache.put("k", "v")
    clock.advance(59)
    assert cache.get("k") == "v"
    clock.advance(2)
    assert cache.get("k") is None
    assert cache.stats.expired == 1


def test_the_cache_evicts_least_recently_used(clock):
    cache = ResponseCache(max_entries=3, clock=clock)
    for k in "abc":
        cache.put(k, k)
    cache.get("a")              # a is now the most recent
    cache.put("d", "d")         # evicts b

    assert cache.get("b") is None
    assert cache.get("a") == "a"
    assert cache.get("d") == "d"
    assert cache.stats.evictions == 1


def test_hit_rate_is_reported(clock):
    cache = ResponseCache(clock=clock)
    cache.put("k", "v")
    cache.get("k")
    cache.get("k")
    cache.get("missing")
    assert cache.stats.hit_rate == pytest.approx(2 / 3)


def test_an_empty_cache_has_a_zero_hit_rate(clock):
    assert ResponseCache(clock=clock).stats.hit_rate == 0.0


# -- stampede ---------------------------------------------------------

def test_concurrent_misses_call_the_model_once():
    """A cache stampede, and the reason single-flight exists.

    Fifty requests for the same hot key arrive together, all miss, all
    call the model, all write the same answer -- fifty times the cost at
    exactly the moment the key is hottest.
    """
    cache = ResponseCache()
    calls = []
    guard = threading.Lock()
    start = threading.Barrier(50)

    def produce():
        with guard:
            calls.append(1)
        time.sleep(0.05)          # the model is slow; that is the problem
        return "the answer"

    results = []

    def worker():
        start.wait(timeout=10)
        value, _ = cache.get_or_call("hot-key", produce)
        with guard:
            results.append(value)

    threads = [threading.Thread(target=worker) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert len(results) == 50
    assert set(results) == {"the answer"}
    assert len(calls) == 1, f"the model was called {len(calls)} times"
    assert cache.stats.coalesced == 49


def test_a_failing_leader_does_not_block_the_followers():
    """A stampede is a cost problem; a refused request is a correctness
    problem. Followers fall back to calling for themselves."""
    cache = ResponseCache()
    attempts = []
    guard = threading.Lock()

    def produce():
        with guard:
            attempts.append(1)
            first = len(attempts) == 1
        if first:
            raise RuntimeError("the model failed for the leader")
        return "recovered"

    results, errors = [], []

    def worker(delay):
        time.sleep(delay)
        try:
            value, _ = cache.get_or_call("k", produce)
            results.append(value)
        except RuntimeError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i * 0.01,))
               for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert len(errors) == 1, "exactly the leader should see the failure"
    assert results and all(r == "recovered" for r in results)


def test_single_flight_releases_the_key_after_success():
    """A key stuck in-flight forever would block every later request."""
    cache = ResponseCache()
    value, cached = cache.get_or_call("k", lambda: "v")
    assert (value, cached) == ("v", False)
    value, cached = cache.get_or_call("k", lambda: "different")
    assert (value, cached) == ("v", True)
