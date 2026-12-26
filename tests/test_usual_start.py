"""What teams usually start on here is reported whatever the plan picks (race_plan.plan.usual_start)."""

from __future__ import annotations

import pytest

from race_plan.plan import usual_start
from strategy_engine.tyre_baselines import StopPatterns


def test_the_most_common_start_and_its_share():
    patterns = StopPatterns(
        fractions=((0.4,),) * 10,
        compounds=(("MEDIUM", "HARD"),) * 7 + (("SOFT", "HARD"),) * 3,
        source="test",
    )
    compound, share = usual_start(patterns)
    assert compound == "MEDIUM" and share == pytest.approx(0.7)


def test_no_history_says_nothing():
    assert usual_start(None) == (None, None)
