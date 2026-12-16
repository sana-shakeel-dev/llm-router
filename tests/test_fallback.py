"""Failure classification: what gets retried elsewhere, and what does not."""
import pytest

from llm_router import (
    CATALOGUE,
    AllProvidersFailed,
    ContextTooLong,
    ProviderError,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
    Request,
    Router,
    ScriptedProvider,
    Strategy,
)


def build(responder, clock, **kw):
    provider = ScriptedProvider(responder=responder,
                                clock_advance=clock.advance)
    return Router(provider, catalogue=list(CATALOGUE),
                  strategy=Strategy.CHEAPEST, clock=clock, **kw), provider


def test_a_healthy_provider_needs_no_fallback(router, req):
    done = router.complete(req)
    assert done.attempts == ["small-b"]
    assert router.stats.fallbacks == 0


def test_a_timeout_moves_to_the_next_model(clock, req):
    def responder(spec, request, n):
        if spec.name == "small-b":
            return ProviderTimeout("took too long")
        return ("ok", 100)

    router, provider = build(responder, clock)
    done = router.complete(req)
    assert done.model == "small-a"
    assert done.attempts == ["small-b", "small-a"]
    assert router.stats.fallbacks == 1


def test_an_unavailable_provider_moves_on(clock, req):
    router, _ = build(
        lambda s, r, n: ProviderUnavailable("503") if s.provider == "beta"
        else ("ok", 50), clock)
    assert router.complete(req).provider == "alpha"


def test_a_rate_limit_escalates_instead_of_waiting(clock, req):
    """Waiting on a provider that has just said it is saturated is the
    slowest possible response. The next candidate is free right now."""
    router, provider = build(
        lambda s, r, n: RateLimited(retry_after=30) if s.name == "small-b"
        else ("ok", 50), clock)

    before = clock.now
    done = router.complete(req)
    assert done.model == "small-a"
    assert clock.now - before < 30, "the router waited out the rate limit"


def test_fallback_can_cross_a_provider_boundary(clock, req):
    """A whole provider having an outage is the case failover is for."""
    router, _ = build(
        lambda s, r, n: ProviderUnavailable("down") if s.provider == "beta"
        else ("ok", 50), clock)
    assert router.complete(req).provider == "alpha"


def test_a_bad_request_is_not_sprayed_across_providers(clock, req):
    """Our request is wrong. Sending it to five providers multiplies the
    cost of being wrong by five."""
    router, provider = build(
        lambda s, r, n: ProviderError("invalid tool schema"), clock)

    with pytest.raises(AllProvidersFailed, match="invalid tool schema"):
        router.complete(req)
    assert len(provider.calls) == 1


def test_context_too_long_only_retries_on_a_bigger_window(clock):
    """Retrying the same-sized model wastes a call to learn what the
    context window already told us."""
    request = Request(prompt="x", input_tokens=60_000, max_output_tokens=2_000)

    def responder(spec, r, n):
        if spec.context_window <= 128_000:
            return ContextTooLong(f"{spec.name} cannot fit this")
        return ("ok", 100)

    router, provider = build(responder, clock, max_attempts=10)
    done = router.complete(request)
    assert done.model in {"medium-a", "large-a"}   # 200k windows
    tried = [name for name, _ in provider.calls]
    assert tried == sorted(set(tried), key=tried.index), "a model was retried"
    for name in tried[:-1]:
        spec = next(m for m in CATALOGUE if m.name == name)
        assert spec.context_window < 200_000


def test_everything_failing_raises_with_the_full_trail(clock, req):
    router, _ = build(lambda s, r, n: ProviderTimeout("slow"), clock,
                      max_attempts=5)
    with pytest.raises(AllProvidersFailed) as exc:
        router.complete(req)
    assert len(exc.value.attempts) == 5
    assert all(reason == "ProviderTimeout" for _, reason in exc.value.attempts)


def test_attempts_are_bounded(clock, req):
    """Without a bound, one bad request walks the whole catalogue and
    pays for every attempt."""
    router, provider = build(lambda s, r, n: ProviderTimeout("slow"), clock,
                             max_attempts=2)
    with pytest.raises(AllProvidersFailed):
        router.complete(req)
    assert len(provider.calls) == 2


def test_a_recovered_provider_is_used_again(clock, req):
    """Failures are per-attempt, not sticky. A provider that failed once
    must not be blacklisted into irrelevance."""
    state = {"fail": True}

    def responder(spec, r, n):
        if spec.name == "small-b" and state["fail"]:
            return ProviderTimeout("slow")
        return ("ok", 50)

    router, _ = build(responder, clock)
    assert router.complete(req).model == "small-a"
    state["fail"] = False
    assert router.complete(req).model == "small-b"


def test_the_completion_records_the_whole_attempt_chain(clock, req):
    """Support needs to know what was tried before the answer came."""
    router, _ = build(
        lambda s, r, n: ProviderTimeout("slow") if s.tier.value == "small"
        else ("ok", 50), clock, max_attempts=5)
    done = router.complete(req)
    assert done.attempts[:2] == ["small-b", "small-a"]
    assert done.model == done.attempts[-1]
