"""
Client selection dispatcher for federated learning.

This package is the single entry point used by the rest of the server
(endpoints.py, aggregation.py) to look up a selector by name.

Selector categories
-------------------
  selection.variants.basic       -- legacy / simple heuristics
      select_all, select_odd_even, select_highest_loss,
      select_fastest, select_lowest_energy

  selection.variants.oracle      -- Variant A, oracle upper-bound
  selection.variants.random_m    -- Variant C, random lower-bound
  selection.variants.random_adaptive_m -- Variant D, random with straggler dropping
  selection.variants.adaptive_m  -- Variant B, proposed Adaptive-M algorithm

Usage
-----
    from selection import get_selector
    fn = get_selector(os.getenv("TRAINING_SELECTION_STRATEGY", "select_all"))
    selected_clients = fn(client_ids, round_id, metrics)
"""

from __future__ import annotations

from typing import Callable

from .variants.basic import BASIC_SELECTORS
from .variants.oracle import select_oracle
from .variants.random_m import query_random_m, select_random_m
from .variants.random_adaptive_m import select_random_adaptive_m
from .variants.adaptive_m import query_adaptive_m, select_adaptive_m

# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------

RESEARCH_SELECTORS: dict[str, Callable] = {
    "select_oracle":            select_oracle,
    "select_random_m":          select_random_m,
    "select_random_adaptive_m": select_random_adaptive_m,
    "select_adaptive_m":        select_adaptive_m,
}

RESEARCH_QUERY_SELECTORS: dict[str, Callable] = {
    "select_random_m":          query_random_m,
    "select_random_adaptive_m": query_random_m,
    "select_adaptive_m":        query_adaptive_m,
}

_REGISTRY: dict[str, Callable] = {**BASIC_SELECTORS, **RESEARCH_SELECTORS}
_QUERY_REGISTRY: dict[str, Callable] = {**RESEARCH_QUERY_SELECTORS}


def get_selector(strategy_name: str) -> Callable:
    """
    Return the selection function for a given strategy name.

    Falls back to ``select_all`` for unknown names.
    """
    return _REGISTRY.get(strategy_name, BASIC_SELECTORS["select_all"])


def get_query_selector(strategy_name: str) -> Callable | None:
    """
    Return the query function for a given strategy name, or None if the
    strategy queries all clients by default.
    """
    return _QUERY_REGISTRY.get(strategy_name, None)


# Public re-exports kept for callers that import functions directly
select_all            = BASIC_SELECTORS["select_all"]
select_odd_even       = BASIC_SELECTORS["select_odd_even"]
select_highest_loss   = BASIC_SELECTORS["select_highest_loss"]
select_fastest        = BASIC_SELECTORS["select_fastest"]
select_lowest_energy  = BASIC_SELECTORS["select_lowest_energy"]
