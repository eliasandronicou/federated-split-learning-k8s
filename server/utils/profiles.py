"""
Client profile updates after each aggregation round.
"""

from __future__ import annotations

import numpy as np

import state


def update_client_profiles(received: list, metrics: dict) -> None:
    """
    Update client profiles based on round performance.
    
    Args:
        received: List of received gradient data
        metrics: Round metrics
    """
    from config import CLIENT_LOCAL_EPOCHS

    for client_id, _, _, client_metrics in received:
        profile = state.get_client_profile(client_id)
        
        # Update average training time
        train_time = client_metrics.get("training_time_s", 0.0)
        rounds_participated = profile.get("rounds_participated", 0)
        avg_time = profile.get("avg_training_time", 0.0)
        
        new_avg_time = (avg_time * rounds_participated + train_time) / (rounds_participated + 1)
        
        # Update loss contribution — keep EMA so selection scores are stable
        loss_raw = client_metrics.get("train_loss", 0.0)
        old_loss = profile.get("loss_contribution", loss_raw)
        loss = 0.7 * old_loss + 0.3 * loss_raw   # α=0.3 EMA

        # --- loss_delta : |current_loss − previous_loss| (EMA-smoothed) ---
        prev_loss_raw = profile.get("prev_loss_raw")
        if prev_loss_raw is not None and loss_raw > 0.0:
            raw_delta = abs(loss_raw - prev_loss_raw)
            old_delta = profile.get("loss_delta", raw_delta)
            loss_delta = 0.7 * old_delta + 0.3 * raw_delta   # EMA
        else:
            loss_delta = profile.get("loss_delta", 0.0)
        
        # Update reliability (participated successfully)
        reliability = profile.get("reliability_score", 1.0)
        new_reliability = min(1.0, reliability + 0.01)  # Small increase for participation
        
        # Compute device capability based on resources
        resources = metrics.get("client_resources", {}).get(client_id, {})
        cpu_norm = resources.get("norm_cpu", 0.0)
        mem_norm = resources.get("norm_mem", 0.0)
        device_capability = (cpu_norm + mem_norm) / 2.0
        
        # --- ae_ratio_ema : accuracy-per-joule efficiency ---
        divergence = client_metrics.get("divergence", 0.0)
        energy_j   = (client_metrics.get("energy_comp_j", 0.0)
                      + client_metrics.get("energy_tx_j",  0.0))
        if energy_j > 0 and divergence > 0:
            new_ae = divergence / energy_j
            old_ae = profile.get("ae_ratio_ema", new_ae)
            ae_ratio_ema = 0.8 * old_ae + 0.2 * new_ae
        else:
            ae_ratio_ema = profile.get("ae_ratio_ema", 0.0)

        # --- gradient_norm : L2 norm of gradient update (EMA-smoothed) ---
        # Gradient arrays are in the received tuple: (cid, grads, n_samples, metrics)
        # We access them via the outer loop variable — see _compute_gradient_norm below.
        grad_norm_raw = client_metrics.get("_gradient_norm", 0.0)
        if grad_norm_raw > 0.0:
            old_gn = profile.get("gradient_norm", grad_norm_raw)
            gradient_norm = 0.7 * old_gn + 0.3 * grad_norm_raw   # EMA
        else:
            gradient_norm = profile.get("gradient_norm", 0.0)

        prof_update = {
            "avg_training_time": new_avg_time,
            "device_capability": device_capability,
            "reliability_score": new_reliability,
            "loss_contribution": loss,
            "rounds_participated": rounds_participated + 1,
            "last_l_raw_when_selected": loss,
            "error": client_metrics.get("error"),
            "epochs_trained": client_metrics.get("epochs_trained"),
            "ae_ratio_ema": ae_ratio_ema,
            "prev_loss_raw": loss_raw,
            "loss_delta": loss_delta,
            "gradient_norm": gradient_norm,
        }
        
        divergence = client_metrics.get("divergence")
        if divergence is not None:
            old_div_ema = profile.get("divergence_ema", float(divergence))
            prof_update["divergence_ema"] = 0.7 * old_div_ema + 0.3 * float(divergence)

        state.update_client_profile(client_id, prof_update)


def _inject_gradient_norms(received: list) -> None:
    """
    Pre-compute L2 gradient norms and inject them into client metrics
    so update_client_profiles can store them.

    Called once before update_client_profiles in aggregation.run_aggregation.
    """
    for _cid, grads, _n, metrics in received:
        if grads:
            norm = float(np.sqrt(sum(
                float(np.sum(g * g)) for g in grads
            )))
        else:
            norm = 0.0
        metrics["_gradient_norm"] = norm
