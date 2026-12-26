"""A lap with no tyres or no position gets an answer, not a crash (serving/api/routers/predictions.py)."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi import HTTPException

from serving.api.routers.predictions import _load_state, missing_tyre_data


@pytest.mark.parametrize(
    ("stint", "age", "compound", "missing"),
    [(1, 5.0, "MEDIUM", False), (2, 1.0, "WET", False), (pd.NA, 5.0, "MEDIUM", True), (1, float("nan"), "HARD", True), (1, 5.0, "nan", True), (1, 5.0, "UNKNOWN", True), (1, 5.0, None, True)],
)
def test_missing_tyre_data(stint, age, compound, missing):
    assert missing_tyre_data(pd.Series({"stint_number": stint, "tyre_age": age, "compound": compound})) is missing


def test_miami_2025_opening_stint_says_so():
    # Norris's tyres are blank until lap 25. This used to be a TypeError and a 500.
    try:
        _load_state("2025_6", 20, "norris")
    except HTTPException as e:
        if "Unknown race_id" in e.detail:
            pytest.skip("Miami 2025 isn't in this warehouse")
        assert e.status_code == 404 and e.detail.startswith("No tyre data for")
    else:
        pytest.fail("a lap with no tyre data was accepted")


def test_the_lap_a_car_retires_on_says_so():
    # Alonso stopped on lap 6 in Mexico, with no position for the lap.
    with pytest.raises(HTTPException) as e:
        _load_state("2026_19", 6, "alonso")
    if "Unknown race_id" in e.value.detail:
        pytest.skip("Mexico 2026 isn't in this warehouse")
    assert e.value.status_code == 404 and e.value.detail.startswith("No data for")
