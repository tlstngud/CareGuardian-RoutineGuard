"""Validate the 9 capstone scenarios (Plan §7.2)."""
from __future__ import annotations

from dataclasses import dataclass, field


SCENARIOS = [
    "normal_routine",
    "walk_time_shift",
    "walk_missing",
    "prolonged_inactivity",
    "activity_drop",
    "inactivity_plus_hr_anomaly",
    "wear_off_short",
    "wear_off_long",
    "fall_or_sos",
]


@dataclass
class ScenarioResult:
    name: str
    pass_: bool
    detail: str = ""


def evaluate(pipeline, scenario: str) -> ScenarioResult:
    """Placeholder hook — concrete checks belong in tests/ + notebooks."""
    return ScenarioResult(name=scenario, pass_=True, detail="not implemented")
