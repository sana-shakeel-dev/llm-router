"""Cost accounting and budget enforcement."""
import pytest

from llm_router import (
    CATALOGUE,
    Budget,
    BudgetExceeded,
    Ledger,
    Request,
    Router,
    ScriptedProvider,
    Strategy,
    estimate_tokens,
)


def test_spend_accumulates_per_tenant(clock):
    ledger = Ledger(clock=clock)
    ledger.record("acme", 0.10)
    ledger.record("acme", 0.05)
    ledger.record("other", 1.00)
    assert ledger.spent("acme") == pytest.approx(0.15)
    assert ledger.spent("other") == pytest.approx(1.00)
    assert ledger.spent("nobody") == 0.0


def test_the_window_rolls_rather_than_resetting(clock):
    """A daily budget that resets at midnight can be spent twice in 25
    minutes -- 23:50 and 00:10 -- which is exactly when a runaway loop
    does its damage."""
    ledger = Ledger(clock=clock)
    ledger.record("acme", 1.00)
    clock.advance(86_399)
    assert ledger.spent("acme", 86_400) == pytest.approx(1.00)
    clock.advance(2)
    assert ledger.spent("acme", 86_400) == 0.0


def test_a_request_over_budget_is_refused_before_the_call(clock):
    """Checking afterwards tells you how much you have already lost."""
    provider = ScriptedProvider(clock_advance=clock.advance)
    ledger = Ledger(clock=clock)
    ledger.record("acme", 9.999)

    router = Router(provider, catalogue=list(CATALOGUE),
                    strategy=Strategy.CHEAPEST, clock=clock, ledger=ledger,
                    budgets={"acme": Budget(limit=10.0)})
    huge = Request(prompt="x", input_tokens=100_000,
                   max_output_tokens=4_000, tenant="acme")

    with pytest.raises(BudgetExceeded):
        router.complete(huge)
    assert provider.calls == [], "the provider was called anyway"


def test_a_cheaper_model_may_still_fit_the_budget(clock):
    """Being over budget on the best candidate is not fatal: the point
    of a router is that there is another one."""
    provider = ScriptedProvider(clock_advance=clock.advance)
    ledger = Ledger(clock=clock)
    router = Router(provider, catalogue=list(CATALOGUE),
                    strategy=Strategy.BEST, clock=clock, ledger=ledger,
                    budgets={"acme": Budget(limit=0.02)}, max_attempts=5)
    request = Request(prompt="x", input_tokens=2_000, max_output_tokens=1_000,
                      tenant="acme")

    done = router.complete(request)
    assert done.model != "large-a", "the expensive model was over budget"
    assert done.cost < 0.02


def test_the_budget_error_names_the_numbers(clock):
    ledger = Ledger(clock=clock)
    ledger.record("acme", 5.0)
    with pytest.raises(BudgetExceeded, match=r"\$5\.0000 of \$10\.00"):
        ledger.check("acme", 6.0, Budget(limit=10.0))


def test_budgets_are_isolated_between_tenants(clock):
    provider = ScriptedProvider(clock_advance=clock.advance)
    ledger = Ledger(clock=clock)
    ledger.record("noisy", 100.0)
    router = Router(provider, catalogue=list(CATALOGUE), clock=clock,
                    ledger=ledger,
                    budgets={"noisy": Budget(limit=10.0),
                             "quiet": Budget(limit=10.0)})
    assert router.complete(
        Request(prompt="x", input_tokens=100, tenant="quiet")) is not None


def test_only_actual_usage_is_billed(clock):
    """The pre-flight estimate is pessimistic; the ledger is not.

    A request allowed on the basis of max_output_tokens must be charged
    for the tokens it really used, or every budget drains at the
    worst-case rate.
    """
    provider = ScriptedProvider(responder=lambda s, r, n: ("short", 10),
                                clock_advance=clock.advance)
    ledger = Ledger(clock=clock)
    router = Router(provider, catalogue=list(CATALOGUE),
                    strategy=Strategy.CHEAPEST, clock=clock, ledger=ledger)
    request = Request(prompt="x", input_tokens=1_000,
                      max_output_tokens=4_000, tenant="acme")

    done = router.complete(request)
    spec = next(m for m in CATALOGUE if m.name == done.model)
    assert done.cost == pytest.approx(spec.cost(1_000, 10))
    assert done.cost < spec.cost(1_000, 4_000)
    assert ledger.spent("acme") == pytest.approx(done.cost)


def test_remaining_budget_is_reported(clock):
    ledger = Ledger(clock=clock)
    ledger.record("acme", 3.0)
    assert ledger.remaining("acme", Budget(limit=10.0)) == pytest.approx(7.0)
    ledger.record("acme", 20.0)
    assert ledger.remaining("acme", Budget(limit=10.0)) == 0.0


def test_the_token_estimate_is_biased_high():
    """Under-estimating lets a request slip past a budget check it
    should have failed."""
    prose = "The quick brown fox jumps over the lazy dog. " * 20
    assert estimate_tokens(prose) > len(prose.split())
    assert estimate_tokens("") == 0
    assert estimate_tokens("hi") >= 1
