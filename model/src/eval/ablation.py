"""H1 / H2 / H3 ablation hooks (Plan §7.4)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AblationConfig:
    name: str
    flags: dict


def h1_personal_rag_vs_population():
    return [
        AblationConfig("personal_rag", {"use_personal_rag": True}),
        AblationConfig("population_baseline", {"use_personal_rag": False}),
    ]


def h2_today_neighbor_vs_same_slot():
    return [
        AblationConfig("today_neighbor_self_attn_on", {"query_refiner_self_attn": True}),
        AblationConfig("today_neighbor_self_attn_off", {"query_refiner_self_attn": False}),
    ]


def h3_hierarchical_vs_flat():
    return [
        AblationConfig("4tier_hierarchical", {"flat": False}),
        AblationConfig("1tier_flat", {"flat": True}),
    ]
