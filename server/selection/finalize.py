"""
Shared post-selection finalization.

Computes T_deadline, writes to aggregation state, and stashes selection
metrics for the round loop to pick up.
"""

from __future__ import annotations

import numpy as np

from .latency import compute_deadline


def _finalise(
    selected: list[str],
    statuses: dict,
    profiles: dict,
    sel_state: dict,
    round_id: int,
    variant: str,
    M: int,
    K: int,
    confidence: float | None = None,
    C_cov: float | None = None,
    C_pred: float | None = None,
    C_rank: float | None = None,
    scored_selected: list[tuple[str, float]] | None = None,
    scored_pool: list[tuple[str, float]] | None = None,
) -> list[str]:
    """Compute T_deadline, write to agg state, stash metrics for the round loop."""
    from config import AGG_TIMEOUT_S
    import state as _state

    T_deadline, T_preds = compute_deadline(selected, statuses, profiles, sel_state)
    T_deadline = min(T_deadline, float(AGG_TIMEOUT_S))

    sel_state["T_deadline"]    = T_deadline
    sel_state["T_predictions"] = T_preds

    _state.update_agg_state({"dynamic_agg_timeout": T_deadline})
    if scored_pool is not None:
        sel_state["scores"] = dict(scored_pool)

    # Stash selection/algo metrics into sel_state so aggregation.run_aggregation
    # can read and forward them to log_round_metrics (single call-site).
    # Using canonical key names — no variant prefix.
    pending: dict[str, float] = {
        "M_t":        float(M),
        "K_targeted": float(K),
        "T_deadline": float(T_deadline),
    }
    if confidence is not None: pending["C_t"]   = confidence
    if C_cov       is not None: pending["C_cov"] = C_cov
    if C_pred      is not None: pending["C_pred"] = C_pred
    if C_rank      is not None: pending["C_rank"] = C_rank

    # ── Self-contained score metrics (valid cross-run, Part 3) ────────────
    if scored_selected:
        sel_scores  = [s for _, s in scored_selected]
        pending["score_mean"] = float(np.mean(sel_scores))
        pending["score_std"]  = float(np.std(sel_scores))
    if scored_pool:
        pool_scores = [s for _, s in scored_pool]
        pool_mean   = float(np.mean(pool_scores))
        pending["pool_score_mean"] = pool_mean
        if scored_selected and pool_mean > 0:
            pending["score_top_k_ratio"] = pending.get("score_mean", 0.0) / pool_mean
    # ──────────────────────────────────────────────────────────────────────

    sel_state["_pending_metrics"] = pending

    return selected
