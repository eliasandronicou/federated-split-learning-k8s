"""
Variant C — Random Baseline.

Sample M_fixed = ceil(SELECTION_M_FIXED * N) uniformly, return top-K.
K = ceil(SELECTION_K * N).
"""

from __future__ import annotations

import math
import random

from ..kalman import _latency_init
from ..scoring import _pool_refs, compute_score
from ..finalize import _finalise


def query_random_m(client_ids: list[str], round_id: int, metrics: dict) -> list[str]:
    """
    Variant C — Query Phase.
    Sample M_fixed = ceil(SELECTION_M_FIXED * N) uniformly.
    """
    from config import SELECTION_M_FIXED
    
    if not client_ids:
        return []

    N = len(client_ids)
    M = max(1, min(N, math.ceil(SELECTION_M_FIXED * N)))
    return random.sample(client_ids, M)


def select_random_m(client_ids: list[str], round_id: int, metrics: dict, queried_clients: list[str] = None) -> list[str]:
    """
    Variant C — Random Baseline.
    Sample M_fixed = ceil(SELECTION_M_FIXED * N) uniformly, return top-K.
    K = ceil(SELECTION_K * N).
    """
    from config import SELECTION_M_FIXED, SELECTION_K
    import state as _state

    if not client_ids:
        return []

    N = len(client_ids)
    M = max(1, min(N, math.ceil(SELECTION_M_FIXED * N)))
    K = max(1, min(N, math.ceil(SELECTION_K * N)))
    
    statuses     = metrics.get("client_statuses", {})
    profiles     = metrics.get("client_profiles", {})
    sel_state    = _state.get_selection_state()
    cum_counters = sel_state.get("cum_counters", {})

    for cid in client_ids:
        _latency_init(cid, sel_state)

    pool = queried_clients if queried_clients is not None else random.sample(client_ids, M)
    dl_ref, gn_ref, d_ref = _pool_refs(pool, statuses, profiles, sel_state)

    scored = sorted(
        [(cid, compute_score(
            cid, statuses.get(cid, {}), profiles.get(cid, {}),
            cum_counters.get(cid, {}).get("sel", 0),
            dl_ref=dl_ref, gn_ref=gn_ref, d_ref=d_ref, round_id=round_id,
        )) for cid in pool],
        key=lambda x: x[1], reverse=True,
    )
    
    selected = [cid for cid, _ in scored[:K]]

    return _finalise(selected, statuses, profiles, sel_state,
                     round_id=round_id, variant="random_m", M=len(pool), K=K,
                     scored_selected=scored[:K], scored_pool=scored)
