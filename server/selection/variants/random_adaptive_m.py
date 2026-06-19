"""
Variant D — Random-Adaptive Hybrid.

Sample M_fixed uniformly, then drop stragglers using the same score-gap +
latency-veto filter as select_adaptive_m. Pool selection is still purely
random — only the final cut uses score thresholds.
"""

from __future__ import annotations

import math
import random

from ..kalman import _latency_init
from ..scoring import _pool_refs, compute_score
from ..straggler import drop_stragglers
from ..finalize import _finalise


def select_random_adaptive_m(client_ids: list[str], round_id: int, metrics: dict, queried_clients: list[str] = None) -> list[str]:
    """
    Variant D — Random-Adaptive Hybrid.
    Sample M_fixed uniformly, then drop stragglers using the same score-gap
    + latency-veto filter as select_adaptive_m.
    """
    from config import SELECTION_M_FIXED
    import state as _state

    if not client_ids:
        return []

    N = len(client_ids)
    M = max(1, min(N, math.ceil(SELECTION_M_FIXED * N)))
    statuses     = metrics.get("client_statuses", {})
    profiles     = metrics.get("client_profiles", {})
    sel_state    = _state.get_selection_state()
    cum_counters = sel_state.get("cum_counters", {})

    for cid in client_ids:
        _latency_init(cid, sel_state)

    pool = queried_clients if queried_clients is not None else random.sample(client_ids, M)
    M = len(pool)  # actual pool size (may differ when queried_clients provided)
    dl_ref, gn_ref, d_ref = _pool_refs(pool, statuses, profiles, sel_state)

    scored = sorted(
        [(cid, compute_score(
            cid, statuses.get(cid, {}), profiles.get(cid, {}),
            cum_counters.get(cid, {}).get("sel", 0),
            dl_ref=dl_ref, gn_ref=gn_ref, d_ref=d_ref, round_id=round_id,
        )) for cid in pool],
        key=lambda x: x[1], reverse=True,
    )
    score_map = {cid: s for cid, s in scored}

    # ── Straggler dropping (shared logic) ─────────────────────────────────
    selected, n_stragglers_dropped = drop_stragglers(
        scored, pool, statuses, profiles, sel_state, N,
    )
    # ─────────────────────────────────────────────────────────────────────────

    print(f"  [RandAdaptM] Round {round_id}: N={N} M={M} "
          f"selected={len(selected)} dropped={n_stragglers_dropped} ")

    scored_selected = [(cid, score_map[cid]) for cid in selected]
    return _finalise(selected, statuses, profiles, sel_state,
                     round_id=round_id, variant="random_adaptive_m", M=M, K=len(selected),
                     scored_selected=scored_selected, scored_pool=scored)
