"""
Global state management for the FL client.
"""

from typing import Optional

# ---------------------------------------------------------------------------
# Global State
# ---------------------------------------------------------------------------
model: Optional[object] = None  # MLP instance
train_data: Optional[tuple] = None  # (train_x, train_y, test_x, test_y)
prev_status: dict = {}


def initialize_model(mlp_instance):
    """Initialize the global model."""
    global model
    model = mlp_instance


def initialize_data(data_tuple):
    """Initialize the global training data."""
    global train_data
    train_data = data_tuple


def update_prev_status(status: dict):
    """Update the previous status for change detection."""
    global prev_status
    prev_status = status


def get_model():
    """Get the global model instance."""
    return model


def get_train_data():
    """Get the global training data."""
    return train_data


def get_prev_status():
    """Get the previous status."""
    return prev_status
