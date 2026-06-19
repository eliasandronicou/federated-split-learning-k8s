"""
Per-round MLflow logging and per-client data assembly.

Extracted from the large inline block in aggregation.run_aggregation().
"""

from __future__ import annotations

import state
import mlflow_utils as mlflow


def build_per_client_data(
    received: list,
    current_round: int,
    scores: dict,
    T_preds: dict,
    sel_state: dict,
) -> dict:
    """
    Build per-client data dictionary for MLflow HTML artifact.

    Groups clients into three categories:
      - Received: submitted gradients successfully
      - Selected-but-missed: in T_preds but never responded
      - Queried-but-not-selected: queried for status but not selected
    """
    all_statuses   = state.get_client_status()
    received_ids   = {cid for cid, _, _, _ in received}
    selected_ids   = set(T_preds.keys())
    lat_state      = sel_state.get("latency", {})
    cum_counters   = sel_state.get("cum_counters", {})

    _raw_queried   = state.get_agg_state().get("queried_clients")
    if _raw_queried is None:
        queried_ids = set(state.get_registered_clients())
    else:
        queried_ids = set(_raw_queried)
    all_queried    = queried_ids | received_ids | selected_ids

    per_client_data: dict = {}

    def _client_hw(cid: str) -> tuple:
        """Extract hardware stats for a client."""
        cs = all_statuses.get(cid, {})
        wireless  = cs.get("wireless", {})
        cpu_cap   = float(cs.get("cpu_capacity_cores", 0.0))
        cpu_used  = float(cs.get("cpu_used_cores", 0.0))
        mem_cap   = float(cs.get("mem_capacity_bytes", 1) or 1)
        mem_used  = float(cs.get("mem_used_bytes", 0))
        cpu_free_pct = (cpu_cap - cpu_used) / cpu_cap if cpu_cap > 0 else None
        mem_free_pct = (mem_cap - mem_used) / mem_cap if mem_cap > 0 else None
        cc = cum_counters.get(cid, {})
        last_sel = cc.get("last_sel_round")
        staleness = (current_round - last_sel) if last_sel is not None else None
        return cs, wireless, cpu_free_pct, mem_free_pct, staleness, cc

    # Received clients: have full metrics
    round_start_time = state.get_agg_state().get("round_start_time", 0.0)
    client_tx_delays = {}  # Will be populated from metrics if available

    for cid, _, _, cm in received:
        end_ts   = state.get_client_timestamp(cid)
        T_actual = max(end_ts - round_start_time, 0.1) if (end_ts and round_start_time > 0) else None
        T_pred   = T_preds.get(cid)
        cs, wireless, cpu_free_pct, mem_free_pct, staleness, cc = _client_hw(cid)
        per_client_data[cid] = {
            "queried":                    True,
            "selected":                   cid in selected_ids,
            "gradient_accepted":          True,
            "score":                      scores.get(cid),
            "local_loss":                 cm.get("train_loss"),
            "T_actual":                   T_actual,
            "T_predicted":                float(T_pred) if T_pred else None,
            "tau_comm":                   client_tx_delays.get(cid),
            "tau_comp":                   cm.get("training_time_s"),
            "battery":                    cs.get("battery_level"),
            "bandwidth_mbps":             wireless.get("channel_capacity_mbps"),
            "cpu_free_pct":               cpu_free_pct,
            "mem_free_pct":               mem_free_pct,
            "staleness_age":              staleness,
            "times_selected_cumulative":  cc.get("sel"),
            "times_queried_cumulative":   cc.get("que"),
        }

    # Selected-but-missed clients (in T_preds but never responded)
    for cid, T_pred in T_preds.items():
        if cid not in received_ids:
            cs, wireless, cpu_free_pct, mem_free_pct, staleness, cc = _client_hw(cid)
            per_client_data[cid] = {
                "queried":                    True,
                "selected":                   True,
                "gradient_accepted":          False,
                "score":                      scores.get(cid),
                "local_loss":                 None,
                "T_predicted":                float(T_pred) if T_pred else None,
                "battery":                    cs.get("battery_level"),
                "bandwidth_mbps":             wireless.get("channel_capacity_mbps"),
                "cpu_free_pct":               cpu_free_pct,
                "mem_free_pct":               mem_free_pct,
                "staleness_age":              staleness,
                "times_selected_cumulative":  cc.get("sel"),
                "times_queried_cumulative":   cc.get("que"),
            }

    # Queried-but-not-selected clients
    for cid in queried_ids:
        if cid in per_client_data:
            continue
        cs, wireless, cpu_free_pct, mem_free_pct, staleness, cc = _client_hw(cid)
        per_client_data[cid] = {
            "queried":                    True,
            "selected":                   False,
            "gradient_accepted":          None,
            "score":                      scores.get(cid),
            "local_loss":                 None,
            "battery":                    cs.get("battery_level"),
            "bandwidth_mbps":             wireless.get("channel_capacity_mbps"),
            "cpu_free_pct":               cpu_free_pct,
            "mem_free_pct":               mem_free_pct,
            "staleness_age":              staleness,
            "times_selected_cumulative":  cc.get("sel"),
            "times_queried_cumulative":   cc.get("que"),
        }

    return per_client_data


def update_cumulative_counters(
    sel_state: dict,
    all_queried: set[str],
    selected_ids: set[str],
    current_round: int,
) -> None:
    """Track cumulative per-client selection / query counters."""
    cum_counters = sel_state.setdefault("cum_counters", {})
    for cid in all_queried:
        cc = cum_counters.setdefault(cid, {"sel": 0, "que": 0, "last_sel_round": 0})
        cc["que"] += 1
    for cid in selected_ids:
        cc = cum_counters.setdefault(cid, {"sel": 0, "que": 0, "last_sel_round": 0})
        cc["sel"] += 1
        cc["last_sel_round"] = current_round


def log_round(
    current_round: int,
    received: list,
    round_accuracy: float | None,
    metrics: dict,
    T_round_wall: float | None,
    n_missed: int,
    K_actual: int,
) -> None:
    """
    Assemble all selection/system metrics and call mlflow.log_round_metrics.
    """
    sel_state = state.get_selection_state()
    pending   = sel_state.pop("_pending_metrics", {})
    scores    = sel_state.pop("scores", {})
    T_preds   = sel_state.get("T_predictions", {})

    raw_time_sum = metrics.get("total_time_s", 0.0)

    # Track cumulative counters
    received_ids   = {cid for cid, _, _, _ in received}
    selected_ids   = set(T_preds.keys())
    _raw_queried   = state.get_agg_state().get("queried_clients")
    if _raw_queried is None:
        queried_ids = set(state.get_registered_clients())
    else:
        queried_ids = set(_raw_queried)
    all_queried    = queried_ids | received_ids | selected_ids

    update_cumulative_counters(sel_state, all_queried, selected_ids, current_round)

    # Build per-client data for HTML artifact
    per_client_data = build_per_client_data(
        received, current_round, scores, T_preds, sel_state,
    )

    mlflow.log_round_metrics(
        current_round,
        local_loss_selected = metrics.get("total_loss"),
        local_acc_selected  = round_accuracy,
        E_train             = metrics.get("total_system_energy_comp_j"),
        E_comm              = metrics.get("total_system_energy_tx_j"),
        server_E_train      = metrics.get("server_energy_comp_j"),
        server_E_comm       = metrics.get("server_energy_tx_j"),
        server_E_total      = metrics.get("server_energy_total_j"),
        client_E_train      = metrics.get("total_client_energy_comp_j"),
        client_E_comm       = metrics.get("total_client_energy_tx_j"),
        client_E_total      = metrics.get("total_client_energy_total_j"),
        T_round_wall        = T_round_wall,
        T_round_simulated   = raw_time_sum if raw_time_sum else None,
        K_actual            = K_actual,
        n_stragglers        = n_missed,
        n_queried           = pending.get("M_t"),
        # Per-client HTML artifact
        per_client          = per_client_data if per_client_data else None,
    )
