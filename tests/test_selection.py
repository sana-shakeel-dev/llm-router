"""Which model gets chosen, and why."""
import pytest

from llm_router import (
    CATALOGUE,
    Capability,
    ModelSpec,
    NoEligibleModel,
    Request,
    Router,
    ScriptedProvider,
    Strategy,
    Tier,
)


def route(strategy, request, clock):
    r = Router(ScriptedProvider(clock_advance=clock.advance),
               catalogue=list(CATALOGUE), strategy=strategy, clock=clock)
    return r.eligible(request)[0].name


def test_cheapest_picks_the_lowest_total_cost(req, clock):
    """1,000 in / 500 out: small-b costs $0.00040, small-a $0.00045.

    Worth spelling out, because the cheaper-looking model on the price
    page is small-a (input $0.15 vs $0.20). It only wins on input-heavy
    traffic -- see the next test.
    """
    assert route(Strategy.CHEAPEST, req, clock) == "small-b"


def test_cheapest_accounts_for_input_and_output_separately(clock):
    """Output is 3-5x the price of input, so a router that averages them
    misprices every workload that is not balanced -- and almost none are.

    small-a is cheaper on input (0.15 vs 0.20) but dearer on output
    (0.60 vs 0.40), so the winner depends on the shape of the request.
    """
    input_heavy = Request(prompt="x", input_tokens=100_000,
                          max_output_tokens=100)
    output_heavy = Request(prompt="x", input_tokens=100,
                           max_output_tokens=4_000)
    assert route(Strategy.CHEAPEST, input_heavy, clock) == "small-a"
    assert route(Strategy.CHEAPEST, output_heavy, clock) == "small-b"


def test_fastest_picks_the_lowest_latency(req, clock):
    assert route(Strategy.FASTEST, req, clock) == "small-b"


def test_best_picks_the_highest_tier(req, clock):
    assert route(Strategy.BEST, req, clock) == "large-a"


def test_balanced_is_not_simply_cheapest_or_fastest(req, clock):
    picks = {s: route(s, req, clock) for s in Strategy}
    assert picks[Strategy.BALANCED] in {"small-a", "small-b"}
    assert picks[Strategy.BEST] == "large-a"


def test_capabilities_filter_the_catalogue(clock):
    needs_vision = Request(prompt="describe", input_tokens=100,
                           requires=frozenset({Capability.CHAT,
                                               Capability.VISION}))
    r = Router(ScriptedProvider(), catalogue=list(CATALOGUE), clock=clock)
    assert [m.name for m in r.eligible(needs_vision)] == ["large-a"]


def test_tool_use_narrows_to_models_that_support_it(clock):
    needs_tools = Request(prompt="x", input_tokens=100,
                          requires=frozenset({Capability.CHAT,
                                              Capability.TOOLS}))
    r = Router(ScriptedProvider(), catalogue=list(CATALOGUE), clock=clock)
    names = {m.name for m in r.eligible(needs_tools)}
    assert names == {"medium-a", "medium-b", "large-a"}


def test_a_minimum_tier_excludes_cheaper_models(clock):
    r = Router(ScriptedProvider(), catalogue=list(CATALOGUE),
               strategy=Strategy.CHEAPEST, clock=clock)
    request = Request(prompt="x", input_tokens=100, min_tier=Tier.MEDIUM)
    assert all(m.tier is not Tier.SMALL for m in r.eligible(request))
    assert r.eligible(request)[0].name == "medium-b"


def test_a_model_without_room_is_not_a_candidate(clock):
    """Context is input plus the requested output, not input alone.

    Checking only the prompt lets a request through that cannot possibly
    return the output it asked for.
    """
    r = Router(ScriptedProvider(), catalogue=list(CATALOGUE), clock=clock)
    big = Request(prompt="x", input_tokens=63_000, max_output_tokens=4_000)
    assert "small-b" not in {m.name for m in r.eligible(big)}  # 64k window
    assert "small-a" in {m.name for m in r.eligible(big)}      # 128k window


def test_no_eligible_model_is_an_explicit_error(clock):
    r = Router(ScriptedProvider(), catalogue=list(CATALOGUE), clock=clock)
    impossible = Request(prompt="x", input_tokens=500_000)
    with pytest.raises(NoEligibleModel, match="no model satisfies"):
        r.complete(impossible)


def test_the_error_says_what_was_required(clock):
    r = Router(ScriptedProvider(), catalogue=list(CATALOGUE), clock=clock)
    with pytest.raises(NoEligibleModel, match="vision"):
        r.complete(Request(prompt="x", input_tokens=10,
                           requires=frozenset({Capability.VISION}),
                           min_tier=Tier.LARGE,
                           max_output_tokens=500_000))


def test_quote_shows_the_whole_menu(router, req):
    quotes = router.quote(req)
    assert len(quotes) == 5
    names = [name for name, _, _ in quotes]
    assert names[0] == "small-b"
    costs = [cost for _, cost, _ in quotes]
    assert costs == sorted(costs), "CHEAPEST must order the quote by cost"


def test_cost_arithmetic_is_per_million_tokens():
    m = ModelSpec("m", "p", Tier.SMALL, 1.00, 3.00, 1_000, 0.1)
    assert m.cost(1_000_000, 0) == pytest.approx(1.00)
    assert m.cost(0, 1_000_000) == pytest.approx(3.00)
    assert m.cost(500_000, 500_000) == pytest.approx(2.00)
