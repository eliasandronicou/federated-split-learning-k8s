"""
Communication utilities for uploading gradients and results to the server.
"""

import time
import pickle
import requests
import numpy as np

from config import SERVER_URL, NET_DELAY, CLIENT_ID


def upload_gradients(
    gradients: list[np.ndarray],
    num_train_samples: int,
    metrics: dict,
    round_id: int,
) -> dict:
    """
    Upload gradients to the aggregation server.
    
    Args:
        gradients: List of gradient arrays
        num_train_samples: Number of training samples used
        metrics: Training metrics dictionary
        round_id: Current round ID
    
    Returns:
        Response dictionary from server
    """
    if NET_DELAY > 0:
        print(f"  [sim] network delay {NET_DELAY}s")
        time.sleep(NET_DELAY)
    
    # Import protocol here to avoid circular imports
    import sys
    import os
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
    sys.path.insert(0, os.path.join(_ROOT, "shared"))
    import protocol
    
    payload = protocol.make_upload_payload(
        client_id=CLIENT_ID,
        round_id=round_id,
        gradients=gradients,
        num_train_samples=num_train_samples,
        metrics=metrics,
    )
    
    url = f"{SERVER_URL}/aggregate_weights"
    resp = requests.post(
        url,
        data=payload,
        headers={"Content-Type": "application/octet-stream"},
        timeout=300,
    )
    resp.raise_for_status()
    
    result = pickle.loads(resp.content)  # noqa: S301
    return result


def send_activations(
    activations: "np.ndarray",
    labels: "np.ndarray",
    round_id: int,
    batch_idx: int = 0,
    cut_layer_idx: int = 0,
) -> dict | None:
    """Send intermediate activations to the server for split-learning
    forward/backward and return the gradient w.r.t. activations.

    Returns ``None`` when the server is unreachable so callers can skip
    the batch gracefully.
    """
    import sys
    import os
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
    sys.path.insert(0, os.path.join(_ROOT, "shared"))
    import protocol

    from config import SERVER_FORWARD_URL

    payload = protocol.make_activation_payload(
        client_id=CLIENT_ID,
        round_id=round_id,
        activations=activations,
        labels=labels,
        batch_idx=batch_idx,
        cut_layer_idx=cut_layer_idx,
    )

    try:
        resp = requests.post(
            SERVER_FORWARD_URL,
            data=payload,
            headers={"Content-Type": "application/octet-stream"},
            timeout=120,
        )
        resp.raise_for_status()
        return protocol.parse_split_grad_response(resp.content)
    except Exception as e:
        print(f"  [Split] send_activations failed: {e}")
        return None


def upload_data_for_server_training(
    features: "np.ndarray",
    labels: "np.ndarray",
    round_id: int,
) -> dict | None:
    """Upload raw data to the server for full server-side training
    (``cut_layer=0.0``, benchmark mode only).

    Returns the server response dict or ``None`` on failure.
    """
    import sys
    import os
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
    sys.path.insert(0, os.path.join(_ROOT, "shared"))
    import protocol

    payload = protocol.make_data_upload_payload(
        client_id=CLIENT_ID,
        round_id=round_id,
        features=features,
        labels=labels,
    )

    url = f"{SERVER_URL}/upload_data"
    try:
        resp = requests.post(
            url,
            data=payload,
            headers={"Content-Type": "application/octet-stream"},
            timeout=300,
        )
        resp.raise_for_status()
        return pickle.loads(resp.content)  # noqa: S301
    except Exception as e:
        print(f"  [ServerTrain] upload_data_for_server_training failed: {e}")
        return None


def submit_evaluation_results(
    test_accuracy: float,
    num_test_samples: int,
    metrics: dict,
) -> dict:
    """Submit evaluation results without training gradients."""
    if NET_DELAY > 0:
        print(f"  [sim] network delay {NET_DELAY}s")
        time.sleep(NET_DELAY)
    
    import sys
    import os
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
    sys.path.insert(0, os.path.join(_ROOT, "shared"))
    import protocol
    
    payload = protocol.make_eval_payload(
        client_id=CLIENT_ID,
        test_accuracy=test_accuracy,
        num_test_samples=num_test_samples,
        metrics=metrics,
    )
    
    url = f"{SERVER_URL}/submit_evaluation"
    resp = requests.post(
        url,
        data=payload,
        headers={"Content-Type": "application/octet-stream"},
        timeout=300,
    )
    resp.raise_for_status()
    
    result = pickle.loads(resp.content)  # noqa: S301
    return result

