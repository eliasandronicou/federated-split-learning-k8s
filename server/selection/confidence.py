"""
Confidence signal components for Adaptive-M client selection.

Three components combine into a single confidence C ∈ [0, 1]:
  C = w_cov * C_cov + w_pred * C_pred + w_rank * C_rank
"""

from __future__ import annotations

import math

import numpy as np


def _conf_coverage(sel_state: dict, all_ids: list[str], tau_cov: int) -> float:
    kalman = sel_state.get("kalman", {})
    N = len(all_ids)
    if N == 0:
        return 0.0
    total = sum(math.exp(-kalman.get(c, {}).get("obs_count", 0) / tau_cov)
                for c in all_ids)
    return 1.0 - total / N


def _conf_prediction(sel_state: dict) -> float:
    errors = sel_state.get("round_pred_errors", [])
    if not errors:
        return 0.0
    return max(0.0, 1.0 - float(np.mean(errors)))


def _conf_rank(sel_state: dict, prev_selected: list[str], K: int, W: int) -> float:
    """
    Rank stability confidence: Jaccard similarity between prev_selected and
    each entry in the selection history window.
    Jaccard = |A ∩ B| / |A ∪ B|  →  always in [0, 1].
    """
    history = sel_state.get("selection_history", [])
    if not history or not prev_selected:
        return 0.0
    cur = set(prev_selected)
    window = history[-W:] if len(history) >= W else history
    scores = []
    for p in window:
        p_set = set(p)
        union  = len(cur | p_set)
        if union == 0:
            continue
        scores.append(len(cur & p_set) / union)
    return float(np.mean(scores)) if scores else 0.0


def _ucb_scores(sel_state: dict, candidates: list[str], beta: float, round_id: int) -> dict[str, float]:
    kalman = sel_state.get("kalman", {})
    from config import KALMAN_P0
    return {
        cid: kalman.get(cid, {"S_hat": 1.0, "P": KALMAN_P0})["S_hat"]
             + beta * math.sqrt(max(kalman.get(cid, {"P": KALMAN_P0})["P"], 0.0))
             + 0.05 * max(0, round_id - kalman.get(cid, {}).get("last_queried", round_id))
        for cid in candidates
    }
