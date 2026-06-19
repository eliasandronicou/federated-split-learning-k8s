import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import state
import config
from core.aggregation import aggregate_gradients

def setup_function():
    """Reset state before each test."""
    state.reset_agg_round()
    state.update_agg_state({"round": 1})
    state.reset_fedadam_state()
    state.set_global_weights([np.array([1.0, 2.0], dtype=np.float32), np.array([3.0], dtype=np.float32)])

def test_fedadam_persistence_and_update():
    """Test that m and v persist and update correctly across rounds."""
    config.AGGREGATION_STRATEGY = "FedAdam"
    config.FEDADAM_BETA1 = 0.9
    config.FEDADAM_BETA2 = 0.999
    config.FEDADAM_EPS = 1e-8
    config.SERVER_LR = 1.0  # Big LR to see effects clearly
    config.ALLOW_PERSISTENT_STATE = True
    
    current_weights = state.get_global_weights()
    
    # Simulate client update: client wants w = [2.0, 3.0], [5.0]
    # Delta = w_i - w_global = [1.0, 1.0], [2.0]
    client_w = [np.array([2.0, 3.0], dtype=np.float32), np.array([5.0], dtype=np.float32)]
    grads = [client_w[i] - current_weights[i] for i in range(len(client_w))]
    
    gradients_list = [
        ("client_1", grads, 10, {})
    ]
    
    # Round 1
    state.update_agg_state({"round": 1})
    new_weights = aggregate_gradients(gradients_list, current_weights)
    
    m, v = state.get_fedadam_state()
    # Expected m: beta1 * 0 + (1-beta1) * delta = 0.1 * delta = [0.1, 0.1], [0.2]
    np.testing.assert_allclose(m[0], [0.1, 0.1])
    np.testing.assert_allclose(m[1], [0.2])
    
    # Expected v: beta2 * 0 + (1-beta2) * delta^2 = 0.001 * [1.0, 1.0], [4.0]
    np.testing.assert_allclose(v[0], [0.001, 0.001])
    np.testing.assert_allclose(v[1], [0.004])
    
    # Check that weights moved towards client weights
    # Note: original weights [1.0, 2.0], [3.0]. Client wants bigger values. 
    # New weights should be > original weights
    assert np.all(new_weights[0] > current_weights[0])
    assert new_weights[1] > current_weights[1]
    
    # Round 2
    state.update_agg_state({"round": 2})
    state.set_global_weights(new_weights)
    
    # Another update in the same direction
    grads2 = [client_w[i] - new_weights[i] for i in range(len(client_w))]
    gradients_list2 = [
        ("client_1", grads2, 10, {})
    ]
    
    new_weights2 = aggregate_gradients(gradients_list2, new_weights)
    m2, v2 = state.get_fedadam_state()
    
    # M should have accumulated
    assert np.all(m2[0] > 0)
    assert m2[1] > 0
    assert np.any(m2[0] != m[0])
    
    # Check we still move towards client
    assert np.all(new_weights2[0] > new_weights[0])
    assert new_weights2[1] > new_weights[1]

def test_fedadam_stateless_approximation():
    """Test FedAdam with short buffer approximation."""
    config.AGGREGATION_STRATEGY = "FedAdam"
    config.FEDADAM_BETA1 = 0.9
    config.FEDADAM_BETA2 = 0.999
    config.SERVER_LR = 0.1
    config.ALLOW_PERSISTENT_STATE = False
    config.FEDADAM_MOMENTUM_BUFFER_SIZE = 3
    
    state.reset_fedadam_state()
    
    # Round 1
    state.update_agg_state({"round": 1})
    current_weights = state.get_global_weights()
    grads = [np.array([1.0, 1.0], dtype=np.float32), np.array([2.0], dtype=np.float32)]
    gradients_list = [("client_1", grads, 10, {})]
    
    new_weights = aggregate_gradients(gradients_list, current_weights)
    
    buffer = state.get_delta_buffer()
    assert len(buffer) == 1
    
    # Round 2
    state.update_agg_state({"round": 2})
    grads2 = [np.array([0.5, 0.5], dtype=np.float32), np.array([1.0], dtype=np.float32)]
    gradients_list2 = [("client_1", grads2, 10, {})]
    
    new_weights2 = aggregate_gradients(gradients_list2, new_weights)
    
    buffer = state.get_delta_buffer()
    assert len(buffer) == 2
    np.testing.assert_allclose(buffer[0][0], grads[0])
    np.testing.assert_allclose(buffer[1][0], grads2[0])
    
    # Global state should be empty because we are stateless
    m, v = state.get_fedadam_state()
    assert not m
    assert not v
