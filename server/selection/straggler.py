"""
Straggler detection and dropping.

Consolidated logic used by both select_random_adaptive_m and select_adaptive_m
to filter out low-score / high-latency clients from the candidate pool.
"""

from __future__ import annotations

import math

import numpy as np

from .latency import predict_latency


def drop_stragglers(
    scored: list[tuple[str, float]],
    pool: list[str],
    statuses: dict,
    profiles: dict,
    sel_state: dict,
    N: int,
) -> tuple[list[str], int]:
    """
    Apply score-gap and latency-veto filters to drop stragglers.

    Args:
        scored:    Sorted list of (client_id, score), descending.
        pool:      Full candidate pool (pre-filter).
        statuses:  Client status dict.
        profiles:  Client profile dict.
        sel_state: Persistent selection state.
        N:         Total number of registered clients (for K_min).

    Returns:
        (candidates, n_stragglers_dropped)
    """
    from config import (
        SELECTION_K_MIN, STRAGGLER_SIGMA,
        STRAGGLER_ABS_MIN, STRAGGLER_LATENCY_RATIO,
    )

    M = len(pool)
    K_min = max(1, math.ceil(SELECTION_K_MIN * N))

    pool_scores = np.array([s for _, s in scored], dtype=float)
    score_mean  = float(pool_scores.mean()) if len(pool_scores) > 0 else 0.0
    score_std   = float(pool_scores.std())  if len(pool_scores) > 1 else 0.0

    # Dynamic score floor: mean − STRAGGLER_SIGMA × std  (never below absolute min)
    score_floor = max(score_mean - STRAGGLER_SIGMA * score_std, STRAGGLER_ABS_MIN)

    # Latency veto: drop clients whose predicted latency exceeds ratio * median
    T_hats = {cid: predict_latency(cid, statuses.get(cid, {}),
                                   profiles.get(cid, {}), sel_state)
              for cid in pool}
    T_median     = float(np.median(list(T_hats.values()))) if T_hats else 1.0
    latency_veto = {cid for cid, t in T_hats.items()
                    if t > STRAGGLER_LATENCY_RATIO * T_median}

    # Apply both filters
    candidates = [cid for cid, s in scored
                  if s >= score_floor and cid not in latency_veto]

    # Enforce K_min floor: if too many were dropped, fall back to top-K_min by score.
    if len(candidates) < K_min:
        candidates = [cid for cid, _ in scored[:K_min]]

    n_stragglers_dropped = M - len(candidates)
    return candidates, n_stragglers_dropped
