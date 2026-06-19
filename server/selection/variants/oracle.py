"""
Variant A — Oracle Baseline.

Query ALL clients, compute composite score, return top-K.
K = math.ceil(SELECTION_K * N).
"""

from __future__ import annotations

import math

from ..kalman import _latency_init
from ..scoring import _pool_refs, compute_score
from ..finalize import _finalise


def select_oracle(client_ids: list[str], round_id: int, metrics: dict) -> list[str]:
    """
    Variant A — Oracle Baseline.
    Query ALL clients, compute composite score, return top-K.
    K = math.ceil(SELECTION_K * N).
    """
    from config import SELECTION_K
    import state as _state

    if not client_ids:
        return []

    N = len(client_ids)
    K = max(1, min(N, math.ceil(SELECTION_K * N)))
    
    statuses     = metrics.get("client_statuses", {})
    profiles     = metrics.get("client_profiles", {})
    sel_state    = _state.get_selection_state()
    cum_counters = sel_state.get("cum_counters", {})

    for cid in client_ids:
        _latency_init(cid, sel_state)

    dl_ref, gn_ref, d_ref = _pool_refs(client_ids, statuses, profiles, sel_state)

    scored = sorted(
        [(cid, compute_score(
            cid, statuses.get(cid, {}), profiles.get(cid, {}),
            cum_counters.get(cid, {}).get("sel", 0),
            dl_ref=dl_ref, gn_ref=gn_ref, d_ref=d_ref, round_id=round_id,
        )) for cid in client_ids],
        key=lambda x: x[1], reverse=True,
    )
    selected = [cid for cid, _ in scored[:K]]

    return _finalise(selected, statuses, profiles, sel_state,
                     round_id=round_id, variant="oracle", M=N, K=K,
                     scored_selected=scored[:K], scored_pool=scored)
