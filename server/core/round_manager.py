"""
Round orchestration tasks for federated learning.

Handles the lifecycle of FL rounds:
  - Client selection and model push
  - Status gathering timeout
  - Three-phase gradient collection timeout
  - Aggregation triggering
"""

from __future__ import annotations

import asyncio
import time

import state
from core.aggregation import run_aggregation
from utils.model_push import push_model_to_clients, notify_round_end


async def start_selection_and_push(round_id: int):
    """
    Phase 2: Use fresh statuses to select clients, then push the model and wait for gradients.
    """
    from selection import get_selector
    from config import TRAINING_SELECTION_STRATEGY, EVAL_SELECTION_STRATEGY, EVAL_ROUNDS
    
    if round_id % EVAL_ROUNDS == 0:
        print(f"\n=== Round {round_id}: Running periodic centralized evaluation ===")
        from utils import evaluate
        import mlflow_utils as mlflow
        server_acc, server_loss = evaluate.evaluate_with_server_data(round_id)

        try:
            mlflow.log_aggregate_metrics(
                round_id,
                test_acc    = server_acc,
                global_loss = server_loss,
            )
        except Exception as _e:
            print(f"  [WARN] log_aggregate_metrics failed: {_e}")

        print(f"\n=== Periodic Evaluation Finished, Continuing to next round ===")

    state.update_agg_state({"is_gathering_status": False})
    
    registered = list(state.get_registered_clients())
    metrics = {
        "client_profiles":  state.get_client_profile(),
        "client_statuses":  state.get_client_status(),
    }
    
    train_selector = get_selector(TRAINING_SELECTION_STRATEGY)
    eval_selector = get_selector(EVAL_SELECTION_STRATEGY)
    
    import inspect
    tc_kwargs = {}
    if "queried_clients" in inspect.signature(train_selector).parameters:
        tc_kwargs["queried_clients"] = state.get_agg_state().get("queried_clients")
        
    tc = train_selector(registered, round_id, metrics, **tc_kwargs)
    
    if TRAINING_SELECTION_STRATEGY == EVAL_SELECTION_STRATEGY:
        ec = tc
    else:
        ec_kwargs = {}
        if "queried_clients" in inspect.signature(eval_selector).parameters:
            ec_kwargs["queried_clients"] = state.get_agg_state().get("queried_clients")
        ec = eval_selector(registered, round_id, metrics, **ec_kwargs)

    state.update_agg_state({
        "training_clients": tc,
        "eval_clients": ec,
        "past_deadline": False,
    })
    
    all_clients = list(set(tc + ec))
    
    if all_clients:
        print(f"\n  [Selection] Round {round_id}: {len(tc)} TC, {len(ec)} EC selected. Pushing...")
        
        # Reset gradient tracking state before push
        state.update_agg_state({"received": [], "client_ids": set()})
        state.clear_client_timestamps()
        
        agg_state = state.get_agg_state()
        from config import FEDPROX_MU_BASE, USE_PROX
        div_ref = agg_state.get("divergence_ref_global", 0.0)
        profiles = state.get_client_profile()
        mu_vals = {}
        for cid in all_clients:
            if not USE_PROX:
                mu_vals[cid] = 0.0
                continue
            prof = profiles.get(cid, {})
            div_ema = prof.get("divergence_ema", div_ref)
            if div_ref > 0:
                mu_vals[cid] = FEDPROX_MU_BASE * (1.0 + div_ema / div_ref)
            else:
                mu_vals[cid] = FEDPROX_MU_BASE
        
        main_loop = state.get_main_loop()
        if main_loop:
            asyncio.run_coroutine_threadsafe(
                push_model_to_clients(
                    client_ids=all_clients,
                    weights=state.get_global_weights(),
                    round_id=round_id,
                    training_clients=tc,
                    eval_clients=ec,
                    mu_vals=mu_vals,
                ),
                main_loop,
            )
            
            # Start timeout timer for gradient uploads
            asyncio.run_coroutine_threadsafe(
                round_timeout_task(round_id),
                main_loop,
            )


async def status_timeout_task(round_id: int):
    """Wait for status submissions and force next phase if timeout reached."""
    from config import MAX_STATUS_TIMEOUT_S, MIN_TIMEOUT_S
    
    agg_state = state.get_agg_state()
    timeout = agg_state.get("dynamic_status_timeout", 0.0)
    if timeout <= 0.0:
        timeout = MAX_STATUS_TIMEOUT_S
    else:
        timeout = max(MIN_TIMEOUT_S, min(timeout, MAX_STATUS_TIMEOUT_S))
        
    print(f"  [Timer] Status gathering timeout started for {timeout:.1f}s")
    await asyncio.sleep(timeout)
    
    agg_state = state.get_agg_state()
    if agg_state["is_gathering_status"] and agg_state["round"] == round_id:
        if state.try_end_status_gathering():
            n_recv = len(agg_state["status_received"])
            print(f"\n  [Status] Timeout exceeded for status gathering ({n_recv} clients)")
            asyncio.create_task(start_selection_and_push(round_id))


async def round_timeout_task(round_id: int):
    """
    Three-phase gradient collection timeout.

    Phase 1  (0 → T_deadline):
        Wait for all K selected clients.  Triggers early if K respond first.
    Phase 2  (T_deadline → AGG_TIMEOUT_S):
        T_deadline passed but K not met.  Set past_deadline=True so that
        aggregate_weights_handler lowers bar to K_min.  Any new gradient
        that tips n_recv >= K_min triggers aggregation immediately.
    Phase 3  (AGG_TIMEOUT_S):
        Hard cutoff — aggregate with whoever is present, no further waiting.
    """
    from config import AGG_TIMEOUT_S, SELECTION_K_MIN
    import math

    agg_state  = state.get_agg_state()
    dynamic_dl = agg_state.get("dynamic_agg_timeout", 0.0)
    if dynamic_dl <= 0.0 or dynamic_dl >= AGG_TIMEOUT_S:
        dynamic_dl = float(AGG_TIMEOUT_S)

    N_registered = max(1, len(state.get_registered_clients()))
    K_min        = max(1, min(N_registered, math.ceil(SELECTION_K_MIN * N_registered)))

    print(f"  [Timer] Round {round_id}: T_deadline={dynamic_dl:.1f}s  "
          f"T_max={AGG_TIMEOUT_S}s  K_min={K_min}")

    # ── Phase 1: sleep until T_deadline ─────────────────────────────────
    await asyncio.sleep(dynamic_dl)

    agg_state  = state.get_agg_state()
    if agg_state["round"] != round_id or agg_state.get("is_gathering_status", True):
        return

    n_recv     = len(agg_state["received"])
    n_selected = len(agg_state.get("training_clients", [])) or N_registered

    if n_recv >= n_selected:
        if state.try_set_aggregating():
            print(f"\n  [Aggregation] All {n_recv}/{n_selected} responded by T_deadline.")
            asyncio.create_task(trigger_aggregation_task())
        return

    # ── Phase 2: T_deadline expired, lower bar to K_min ─────────────────
    remaining = max(0.0, float(AGG_TIMEOUT_S) - dynamic_dl)
    print(f"\n  [Timer] T_deadline passed ({n_recv}/{n_selected} clients). "
          f"K_min={K_min}  Waiting {remaining:.1f}s more...")

    state.update_agg_state({"past_deadline": True})

    if n_recv >= K_min and state.try_set_aggregating():
        print(f"\n  [Aggregation] K_min={K_min} already met at deadline check ({n_recv}).")
        asyncio.create_task(trigger_aggregation_task())
        return

    await asyncio.sleep(remaining)

    # ── Phase 3: AGG_TIMEOUT_S — force aggregate whatever arrived ────────
    agg_state = state.get_agg_state()
    if agg_state["round"] == round_id and not agg_state.get("is_gathering_status", True):
        if state.try_set_aggregating():
            n_recv = len(agg_state["received"])
            print(f"\n  [Aggregation] Hard timeout AGG_TIMEOUT_S reached "
                  f"({n_recv} clients). Forcing aggregation.")
            asyncio.create_task(trigger_aggregation_task())


async def trigger_aggregation_task() -> int:
    """Run aggregation in background and push to next round clients."""
    loop = asyncio.get_event_loop()
    from concurrent.futures import ThreadPoolExecutor
    executor = ThreadPoolExecutor(max_workers=1)
    
    def _aggregate():
        try:
            current_round = run_aggregation()
            
            new_round = state.get_agg_state()["round"]
            
            from config import TOTAL_ROUNDS
            if new_round >= TOTAL_ROUNDS:
                print(f"\n=== Training completed after {TOTAL_ROUNDS} rounds ===")
                import mlflow_utils.run_summary as rs
                rs.generate_final_html()
                return current_round
            
            from selection import get_query_selector
            from config import TRAINING_SELECTION_STRATEGY
            all_known = list(state.get_registered_clients())
            metrics = {
                "client_profiles": state.get_client_profile(),
                "client_statuses": state.get_client_status(),
            }
            query_fn = get_query_selector(TRAINING_SELECTION_STRATEGY)
            if new_round > 0 and query_fn is not None:
                queried_clients = query_fn(all_known, new_round, metrics)
            else:
                queried_clients = None
            
            state.update_agg_state({
                "is_gathering_status": True,
                "status_received": set(),
                "status_timestamps": [],
                "status_wait_start_time": time.time(),
                "queried_clients": queried_clients,
            })
            
            main_loop = state.get_main_loop()
            if main_loop:
                notify_list = queried_clients if queried_clients is not None else all_known
                asyncio.run_coroutine_threadsafe(
                    notify_round_end(notify_list, new_round),
                    main_loop,
                )
                
                asyncio.run_coroutine_threadsafe(
                    status_timeout_task(new_round),
                    main_loop,
                )
            
            return current_round
        finally:
            state.clear_aggregating()
    
    return await loop.run_in_executor(executor, _aggregate)
