"""The engine's explanations have to agree with the numbers they explain
(strategy_engine/recommendation/reasoning.py)."""

from __future__ import annotations

from types import SimpleNamespace

from strategy_engine.recommendation.reasoning import _alternative_line, _name, _plan_in_words


def _score(label="Pit lap 39 -> HARD", points=15.9, variance=2.1):
    return SimpleNamespace(label=label, expected_points=points, risk_score=variance)


def test_a_wider_spread_is_never_called_the_safer_option():
    # Abu Dhabi 2026, lap 20: the text said "lower risk (variance 2.3 vs 2.1)".
    line = _alternative_line(_score(variance=2.1), _score("Pit lap 41 -> HARD", variance=4.0))
    assert "less predictable" in line and "steadier" not in line


def test_a_narrower_spread_is_steadier():
    assert "steadier" in _alternative_line(_score(variance=4.0), _score(variance=1.0))


def test_equal_points_are_not_reported_as_a_difference():
    line = _alternative_line(_score(points=15.94), _score(points=15.90))
    assert "worth the same points" in line


def test_points_say_which_way_the_difference_goes():
    assert "0.9 fewer points" in _alternative_line(_score(points=16.0), _score(points=15.1))
    assert "0.5 more points" in _alternative_line(_score(points=15.0), _score(points=15.5))


def test_ids_and_labels_are_put_into_words():
    assert _name("max_verstappen") == "Verstappen"
    assert _plan_in_words("Pit lap 20 -> MEDIUM, Pit lap 45 -> SOFT") == "lap 20 for mediums, then lap 45 for softs"
    assert _plan_in_words("No further stops") == "no further stops"
