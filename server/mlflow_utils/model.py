"""
MLflow model I/O operations for ONNX models.
"""

import os
import sys
import time
import tempfile
import mlflow
import mlflow.onnx
import onnx
import numpy as np
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

try:
    from server.onnx_utils import weights_to_onnx, onnx_to_weights
except ImportError:
    from utils.onnx_utils import weights_to_onnx, onnx_to_weights

try:
    import shared.protocol as protocol
except ImportError:
    import protocol

from .client import get_client, get_run_id
from .registry import latest_registered_version, set_alias


def log_weights_as_onnx(
    weights: List[np.ndarray],
    run_id: str,
    model_name: str,
    artifact_path: str = "onnx_model",
    input_example: np.ndarray | None = None,
) -> str:
    """Convert weights → ONNX → log to MLflow and register.

    Returns the registered model version string.
    """
    onnx_model = weights_to_onnx(weights)
    client = get_client()

    # Build an optional MLflow signature from a dummy input sample
    signature = None
    if input_example is None:
        input_example = np.zeros((1, protocol.INPUT_SIZE), dtype=np.float32)
    try:
        from mlflow.models import infer_signature
        import onnxruntime as ort
        import io as _io

        buf = _io.BytesIO()
        buf.write(onnx_model.SerializeToString())
        buf.seek(0)
        sess = ort.InferenceSession(
            buf.read(),
            providers=["CPUExecutionProvider"],
        )
        dummy_out = sess.run(["output"], {"input": input_example})[0]
        signature = infer_signature(input_example, dummy_out)
    except Exception as e:
        print(f"  Signature inference skipped: {e}")

    # Bypass MLflow's native save_model which can generate UUID-named internal files.
    # Instead, create a clean directory with exactly 'model.onnx' and 'MLmodel'
    # so S3 overwrites the exact keys rather than accumulating randomly generated names.
    import yaml
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = os.path.join(tmp, "mlflow_model")
        os.makedirs(model_dir)

        # 1. Save raw ONNX file
        onnx_path = os.path.join(model_dir, "model.onnx")
        onnx.save(onnx_model, onnx_path)

        # 2. Write minimal MLmodel configuration
        mlmodel_content = {
            "flavors": {
                "onnx": {
                    "data": "model.onnx",
                    "onnx_version": onnx.__version__,
                },
                "python_function": {
                    "data": "model.onnx",
                    "env": {"conda": "conda.yaml", "virtualenv": "python_env.yaml"},
                    "loader_module": "mlflow.onnx",
                    "python_version": sys.version.split(" ")[0],
                }
            },
            "utc_time_created": time.strftime("%Y-%m-%d %H:%M:%S.%f")
        }
        if signature:
            mlmodel_content["signature"] = signature.to_dict()

        with open(os.path.join(model_dir, "MLmodel"), "w") as f:
            yaml.dump(mlmodel_content, f, sort_keys=False)

        # 3. Write minimal yaml environment files
        with open(os.path.join(model_dir, "conda.yaml"), "w") as f:
            yaml.dump({"name": "env", "dependencies": ["python", {"pip": ["onnx", "mlflow"]}]}, f)
        with open(os.path.join(model_dir, "python_env.yaml"), "w") as f:
            yaml.dump({"python": "3.11", "build_dependencies": [], "dependencies": ["onnx", "mlflow"]}, f)
        with open(os.path.join(model_dir, "requirements.txt"), "w") as f:
            f.write("onnx\nmlflow\n")

        # Upload the locked-down minimal directory
        client.log_artifacts(run_id, model_dir, artifact_path=artifact_path)

    run_info = client.get_run(run_id)
    artifact_uri = f"{run_info.info.artifact_uri}/{artifact_path}"

    # Ensure the registered model exists before creating a version
    try:
        client.create_registered_model(model_name)
        print(f"  Created registered model '{model_name}'")
    except Exception:
        pass  # Already exists — that's fine

    try:
        mv = client.create_model_version(
            name=model_name,
            source=artifact_uri,
            run_id=run_id,
        )
        version = mv.version
    except Exception as e:
        print(f"  create_model_version failed ({e}), polling...")
        version = None

    if version is None:
        for _ in range(15):
            version = latest_registered_version(model_name)
            if version:
                break
            time.sleep(2)

    print(f"  Logged ONNX model → version {version}")
    return version


def load_onnx_weights(model_name: str, alias: str) -> List[np.ndarray] | None:
    """Load weights from a registered ONNX model by alias.

    Returns ordered weight list (protocol layout) or None on failure.
    """
    uri = f"models:/{model_name}@{alias}"
    try:
        onnx_model = mlflow.onnx.load_model(uri)
        weights = onnx_to_weights(onnx_model)
        print(f"  ✓ Loaded ONNX weights from {uri}")
        return weights
    except Exception as e:
        print(f"  Could not load ONNX model from {uri}: {e}")
        return None


def load_onnx_model(model_name: str, alias: str) -> onnx.ModelProto | None:
    """Load a registered ONNX ModelProto by alias."""
    uri = f"models:/{model_name}@{alias}"
    try:
        return mlflow.onnx.load_model(uri)
    except Exception as e:
        print(f"  Could not load ONNX model from {uri}: {e}")
        return None


def save_model_to_mlflow(
    weights: List[np.ndarray],
    version_alias: str = "latest_model",
    model_name: str | None = None,
) -> str | None:
    """Save model weights to MLflow and set alias.
    
    Args:
        weights: Model weights to save
        version_alias: Alias to assign to the model version
        model_name: Model name (defaults to config.MODEL_NAME)
    
    Returns:
        Model version string
    """
    from .client import get_run_id, init_mlflow
    
    if model_name is None:
        from config import MODEL_NAME
        model_name = MODEL_NAME
    
    run_id = get_run_id()
    if run_id is None:
        init_mlflow()
        run_id = get_run_id()
    
    version = log_weights_as_onnx(weights, run_id, model_name)
    set_alias(model_name, version_alias, version)
    
    return version
