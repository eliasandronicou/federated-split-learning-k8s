"""
Variant B — Adaptive-M (Main Algorithm).

Adaptive-M: confidence-driven shrinking pool, per-client Kalman filter,
UCB challenger selection. Main proposed algorithm.
"""

from __future__ import annotations

import math

import numpy as np

from ..kalman import _kalman_init, _latency_init, _kalman_predict_all, _kalman_update
from ..scoring import _pool_refs, compute_score
from ..confidence import _conf_coverage, _conf_prediction, _conf_rank, _ucb_scores
from ..straggler import drop_stragglers
from ..finalize import _finalise


def query_adaptive_m(client_ids: list[str], round_id: int, metrics: dict) -> list[str]:
    """
    Variant B — Adaptive-M Query Phase.
    
    Steps:
      1  Kalman predict for all clients.
      2  Compute confidence C.
      3  Set M.
      4  Build candidate pool using UCB.
    """
    from config import (
        KALMAN_P0, RETAIN_MAX_P_RATIO, UCB_BETA,
        CONF_W_COV, CONF_W_PRED, CONF_W_RANK, CONF_TAU_COV, CONF_RANK_W, SELECTION_K, UCB_CONF_THRESHOLD, 
    )
    import state as _state

    if not client_ids:
        return []

    N = len(client_ids)
    K = max(1, min(N, math.ceil(SELECTION_K * N)))

    # Initialise persistent state on first use
    sel_state = _state.get_selection_state()
    if not sel_state:
        sel_state.update({
            "kalman": {}, "latency": {},
            "prev_selected": [], "selection_history": [],
            "round_pred_errors": [], "round_m_sizes": [], "clusters": {},
        })

    for cid in client_ids:
        _kalman_init(cid, sel_state, KALMAN_P0)
        _latency_init(cid, sel_state)

    # Step 1 — Kalman predict all
    _kalman_predict_all(sel_state, client_ids, KALMAN_P0)

    # Step 2 — Confidence
    prev_selected = sel_state.get("prev_selected", [])
    C_cov  = _conf_coverage(sel_state, client_ids, CONF_TAU_COV)
    C_pred = _conf_prediction(sel_state)
    C_rank = _conf_rank(sel_state, prev_selected, K, CONF_RANK_W)
    C      = max(0.0, min(1.0,
                 CONF_W_COV * C_cov + CONF_W_PRED * C_pred + CONF_W_RANK * C_rank))

    # Save components to state for logging later
    sel_state["_C_components"] = {"C": C, "C_cov": C_cov, "C_pred": C_pred, "C_rank": C_rank}

    # Step 3 — Window size M(t)
    from config import SELECTION_M_FIXED
    M_max = min(N, math.ceil(SELECTION_M_FIXED * N) + 1)
    M_max = max(K + 1, M_max)  # ensure at least K+1 to allow exploration
    M = max(K, min(M_max, math.ceil(K + (M_max - K) * (1.0 - C) ** 2.0)))
    sel_state.setdefault("round_m_sizes", []).append(M)

    # Step 4 — Build candidate pool
    kalman = sel_state.get("kalman", {})

    # Dual retention gate: low uncertainty AND above-median score.
    all_s_hats   = [kalman.get(c, {}).get("S_hat", 1.0) for c in client_ids]
    median_s_hat = float(np.median(all_s_hats)) if all_s_hats else 0.0

    retained = [
        c for c in prev_selected
        if c in client_ids
        and kalman.get(c, {}).get("P", KALMAN_P0) < RETAIN_MAX_P_RATIO * KALMAN_P0
        and kalman.get(c, {}).get("S_hat", 1.0) >= median_s_hat   # quality gate
    ]
    
    # Cap retained to M - 1 to guarantee at least one slot for a challenger
    max_retain = max(0, M - 1)
    if len(retained) > max_retain:
        retained = sorted(retained, key=lambda c: kalman.get(c, {}).get("S_hat", 1.0), reverse=True)[:max_retain]

    n_challenge = max(0, M - len(retained))
    available   = [c for c in client_ids if c not in set(retained)]

    if n_challenge > 0 and available:
        if C >= UCB_CONF_THRESHOLD :
            ucb         = _ucb_scores(sel_state, available, UCB_BETA, round_id)
            challengers = sorted(available, key=lambda c: ucb[c], reverse=True)[:n_challenge]
        else:
            lam        = C / UCB_CONF_THRESHOLD 
            ucb        = _ucb_scores(sel_state, available, UCB_BETA, round_id)
            ucb_vals   = np.array([ucb[c] for c in available], dtype=float)
            ucb_probs  = ucb_vals - ucb_vals.min() + 1e-9
            ucb_probs /= ucb_probs.sum()
            uni_probs  = np.ones(len(available)) / len(available)
            mix_probs  = lam * ucb_probs + (1 - lam) * uni_probs
            mix_probs /= mix_probs.sum()
            challengers = list(np.random.choice(
                available, size=min(n_challenge, len(available)),
                replace=False, p=mix_probs,
            ))
    else:
        challengers = []

    pool = list(set(retained) | set(challengers)) or client_ids[:]

    for c in pool:
        kalman.setdefault(c, {})["last_queried"] = round_id

    return pool


def select_adaptive_m(client_ids: list[str], round_id: int, metrics: dict, queried_clients: list[str] = None) -> list[str]:
    """
    Variant B — Adaptive-M Selection Phase.

    Steps:
      5  Score pool, select top-K.
      6  Kalman update for queried clients.
      7  Update history; compute T_deadline; log to MLflow.
    """
    from config import (
        KALMAN_P0, KALMAN_R, CONF_RANK_W, MAX_PRED_HISTORY, SELECTION_K
    )
    import state as _state

    if not client_ids:
        return []

    N = len(client_ids)
    statuses  = metrics.get("client_statuses", {})
    profiles  = metrics.get("client_profiles", {})

    sel_state = _state.get_selection_state()
    pool = queried_clients if queried_clients is not None else client_ids
    M = len(pool)
    K = max(1, min(N, math.ceil(SELECTION_K * N)))

    # Ensure kalman/latency state exists for all pool clients
    if "kalman" not in sel_state:
        sel_state["kalman"] = {}
    for cid in pool:
        _kalman_init(cid, sel_state, KALMAN_P0)
        _latency_init(cid, sel_state)
    
    # If the query phase was bypassed, we must still run the predict step
    if queried_clients is None:
        _kalman_predict_all(sel_state, client_ids, KALMAN_P0)
        pool = client_ids

        from config import (
            CONF_W_COV, CONF_W_PRED, CONF_W_RANK,
            CONF_TAU_COV, CONF_RANK_W,
        )
        prev_selected = sel_state.get("prev_selected", [])
        C_cov  = _conf_coverage(sel_state, client_ids, CONF_TAU_COV)
        C_pred = _conf_prediction(sel_state)
        C_rank = _conf_rank(sel_state, prev_selected, K, CONF_RANK_W)
        C      = max(0.0, min(1.0,
                     CONF_W_COV * C_cov + CONF_W_PRED * C_pred + CONF_W_RANK * C_rank))
    else:
        pool = queried_clients

        components = sel_state.pop("_C_components", {})
        C = components.get("C", 0.0)
        C_cov = components.get("C_cov", 0.0)
        C_pred = components.get("C_pred", 0.0)
        C_rank = components.get("C_rank", 0.0)

    # Step 5 — Score pool, then drop stragglers dynamically
    cum_counters = sel_state.get("cum_counters", {})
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
    # ────────────────────────────────────────────────────────────────────────

    # Step 6 Round prediction error
    round_pred_errors = sel_state.setdefault("round_pred_errors", [])
    kalman = sel_state.get("kalman", {})
    round_errors = []
    for cid in pool:
        s_hat = kalman.get(cid, {}).get("S_hat", 1.0)
        round_errors.append(abs(score_map[cid] - s_hat))
        _kalman_update(sel_state, cid, score_map[cid], KALMAN_R)

    if round_errors:
        round_pred_errors.append(float(np.mean(round_errors)))
        sel_state["round_pred_errors"] = round_pred_errors[-MAX_PRED_HISTORY:]

    # Step 7 — Update history
    history = sel_state.setdefault("selection_history", [])
    history.append(selected[:])
    sel_state["selection_history"] = history[-max(CONF_RANK_W, 20):]
    sel_state["prev_selected"]     = selected[:]

    print(f"  [AdaptiveM] Round {round_id}: N={N} K_target={K} M={M} "
          f"selected={len(selected)} dropped={n_stragglers_dropped} "
          f"C={C:.3f} (cov={C_cov:.2f} pred={C_pred:.2f} rank={C_rank:.2f})")

    # Surface straggler-drop count as a loggable metric
    sel_state.setdefault("_pending_metrics", {})["n_stragglers_dropped"] = float(n_stragglers_dropped)

    scored_selected = [(cid, score_map[cid]) for cid in selected]
    return _finalise(selected, statuses, profiles, sel_state,
                     round_id=round_id, variant="adaptive_m", M=M, K=len(selected),
                     confidence=C, C_cov=C_cov, C_pred=C_pred, C_rank=C_rank,
                     scored_selected=scored_selected, scored_pool=scored)
