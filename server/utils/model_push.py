"""
Push-based model distribution to clients.
"""

import pickle
import asyncio
import httpx
import numpy as np


async def _post_to_client(
    client_id: str,
    endpoint: str,
    payload: bytes,
    timeout: float = 100.0,
    max_retries: int = 3,
    log_prefix: str = "[HTTP]",
) -> tuple[str, bool]:
    """Helper to push payloads to a client with exponential backoff retry."""
    import state
    client_ip = state.get_client_ip(client_id)
    if not client_ip:
        if log_prefix:
            print(f"  {log_prefix} No IP address found for {client_id}")
        return (client_id, False)
    
    client_url = f"http://{client_ip}:8001/{endpoint}"
    
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(
                    client_url,
                    content=payload,
                    headers={"Content-Type": "application/octet-stream"},
                )
                resp.raise_for_status()
                return (client_id, True)
        except httpx.ConnectError as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(0.5 * (2 ** attempt))
                continue
            if log_prefix:
                print(f"  {log_prefix} Failed to connect to {client_id} ({client_ip}): {e}")
            return (client_id, False)
        except httpx.TimeoutException as e:
            if log_prefix:
                print(f"  {log_prefix} Timeout pushing to {client_id} ({client_ip}): {e}")
            return (client_id, False)
        except Exception as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(0.5)
                continue
            if log_prefix:
                print(f"  {log_prefix} Failed to push to {client_id} ({client_ip}): {type(e).__name__}: {e}")
            return (client_id, False)
    return (client_id, False)


async def push_model_to_clients(
    client_ids: list[str],
    weights: list[np.ndarray],
    round_id: int,
    training_clients: list[str],
    eval_clients: list[str],
    mu_vals: dict[str, float] = None,
) -> dict[str, bool]:
    """
    Push model to multiple clients concurrently.
    
    Records the push timestamp as round_start_time for energy tracking.
    
    Args:
        client_ids: List of client IDs to push to
        weights: Model weights to push
        round_id: Current round ID
        training_clients: List of clients selected for training
        eval_clients: List of clients selected for evaluation
    
    Returns:
        Dictionary mapping client_id -> success (True/False)
    """
    import time
    import state
    
    # Record the push time as the start of this round for energy tracking
    push_time = time.time()
    state.update_agg_state({"round_start_time": push_time})
    
    from config import CUT_LAYER
    
    payload_data = {
        "weights": weights,
        "round_id": round_id,
        "training_clients": training_clients,
        "eval_clients": eval_clients,
        "mu_vals": mu_vals or {},
        "cut_layer": CUT_LAYER,
    }
    payload = pickle.dumps(payload_data)
    
    # Push to all clients concurrently using the helper
    tasks = [
        _post_to_client(cid, "receive_model", payload, timeout=100.0, log_prefix="[Push]")
        for cid in client_ids
    ]
    push_results = await asyncio.gather(*tasks, return_exceptions=True)
    
    results = {}
    for result in push_results:
        if isinstance(result, Exception):
            print(f"  [Push] Exception during push: {result}")
        else:
            client_id, success = result
            results[client_id] = success
    
    success_count = sum(1 for s in results.values() if s)
    print(f"  [Push] Pushed model to {success_count}/{len(client_ids)} clients for round {round_id}")
    
    return results


async def notify_round_end(client_ids: list[str], round_id: int) -> dict[str, bool]:
    """
    Notify clients that the round has ended and request status update.
    """
    payload_data = {"round_id": round_id}
    payload = pickle.dumps(payload_data)
    
    tasks = [
        _post_to_client(cid, "round_end", payload, timeout=10.0, log_prefix="[Notify]")
        for cid in client_ids
    ]
    notify_results = await asyncio.gather(*tasks, return_exceptions=True)
    
    results = {}
    for result in notify_results:
        if isinstance(result, Exception):
            pass
        else:
            client_id, success = result
            results[client_id] = success
            
    success_count = sum(1 for s in results.values() if s)
    print(f"  [Notify] Sent round {round_id} end notification to {success_count}/{len(client_ids)} clients")
    
    return results
