import pytest

from llm_router import CATALOGUE, Request, Router, ScriptedProvider, Strategy


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def provider(clock) -> ScriptedProvider:
    return ScriptedProvider(clock_advance=clock.advance)


@pytest.fixture
def router(provider, clock) -> Router:
    return Router(provider, catalogue=list(CATALOGUE),
                  strategy=Strategy.CHEAPEST, clock=clock)


@pytest.fixture
def req() -> Request:
    return Request(prompt="summarise this document",
                   input_tokens=1_000, max_output_tokens=500)
