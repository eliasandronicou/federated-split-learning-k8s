"""
FL Experiment Dashboard — FastAPI Backend
Reads/writes k8s YAML configs and executes kubectl deployments.
"""
import asyncio, json, os, re, subprocess
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
K8S = ROOT / "k8s"
SERVER_YAML = K8S / "server-deployment.yaml"
DATASET_YAML = K8S / "dataset-prep-job.yaml"
CLIENTS_YAML = K8S / "clients-stateful.yaml"

app = FastAPI(title="FL Dashboard")

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class ConfigUpdate(BaseModel):
    config: dict[str, str]

class DeployRequest(BaseModel):
    target: str  # "server", "clients", "dataset-prep", "all"

# ---------------------------------------------------------------------------
# YAML helpers (regex-based to preserve formatting/anchors/comments)
# ---------------------------------------------------------------------------
def _read(path: Path) -> str:
    return path.read_text()

def _write(path: Path, content: str):
    path.write_text(content)

def _update_configmap_val(content: str, key: str, val: str) -> str:
    """Update KEY: "value" in ConfigMap data section."""
    pattern = rf'(^\s+{re.escape(key)}\s*:\s*)"[^"]*"'
    return re.sub(pattern, rf'\g<1>"{val}"', content, flags=re.MULTILINE)

def _update_env_val(content: str, name: str, val: str) -> str:
    """Update env var value: pair after a name: pair."""
    pattern = rf'(-\s*name:\s*{re.escape(name)}\s*\n\s*value:\s*)"[^"]*"'
    return re.sub(pattern, rf'\g<1>"{val}"', content)

def _update_replicas(content: str, ss_name: str, n: int) -> str:
    """Update replicas for a named StatefulSet."""
    pattern = rf'(name:\s*{re.escape(ss_name)}\s*\n\s*namespace:\s*mlflow\s*\n\s*spec:\s*\n\s*serviceName:\s*"[^"]*"\s*\n\s*replicas:\s*)\d+'
    return re.sub(pattern, rf'\g<1>{n}', content)

def _update_annotation(content: str, ss_name: str, ann_key: str, val: str) -> str:
    """Update an annotation value after a StatefulSet name match (within ~20 lines)."""
    lines = content.split('\n')
    in_target = False
    for i, line in enumerate(lines):
        if f'name: {ss_name}' in line and 'StatefulSet' not in line:
            in_target = True
        if in_target and f'{ann_key}:' in line:
            lines[i] = re.sub(rf'({re.escape(ann_key)}:\s*)"[^"]*"', rf'\1"{val}"', line)
            in_target = False
            break
        if in_target and i > 0 and 'apiVersion' in line:
            in_target = False
    return '\n'.join(lines)

# ---------------------------------------------------------------------------
# Config reading
# ---------------------------------------------------------------------------
CONFIGMAP_KEYS = [
    "DATASET", "CUT_LAYER", "AGGREGATION_STRATEGY", "ALPHA",
    "MAX_EPOCHS", "BATCH_SIZE", "LEARNING_RATE", "STARTUP_DELAY",
    "NUM_CLIENTS", "AGGREGATION_TIMEOUT", "TOTAL_ROUNDS", "EVAL_ROUNDS",
    "SERVER_LR", "FEDADAM_EPS", "USE_PROX", "MIN_ROUND_DURATION_S",
    "TRAINING_SELECTION_STRATEGY", "EVAL_SELECTION_STRATEGY",
    "SELECTION_M_FIXED", "SELECTION_K", "SELECTION_K_MIN",
    "SCORE_W_LOSS_DELTA", "SCORE_W_GRAD_NORM", "SCORE_W_RESOURCE",
    "UCB_BETA", "KALMAN_R", "KALMAN_P0",
    "BAT_MIN", "BW_MIN_MBPS", "P_TX_MIN_W", "P_TX_MAX_W",
    "SCORE_W_ENERGY", "SCORE_W_LOSS", "SCORE_W_TIME", "SCORE_W_FAIR",
    "STALENESS_EXP", "SCORE_ALPHA", "SCORE_W_AE", "WARM_START_PRIOR",
    "CONF_W_COV", "CONF_W_PRED", "CONF_W_RANK",
    "CONF_TAU_COV", "CONF_RANK_W", "UCB_CONF_THRESHOLD",
    "EXPERIMENT_NAME", "MODEL_NAME",
    "MAX_STATUS_TIMEOUT", "MIN_STATUS_TIMEOUT", "STARTUP_TIMEOUT_S",
]

def read_config() -> dict:
    cfg = {}
    # --- ConfigMap from server-deployment.yaml ---
    srv = _read(SERVER_YAML)
    for key in CONFIGMAP_KEYS:
        m = re.search(rf'^\s+{re.escape(key)}\s*:\s*"([^"]*)"', srv, re.MULTILINE)
        if m:
            cfg[key] = m.group(1)

    # --- dataset-prep-job.yaml ---
    ds = _read(DATASET_YAML)
    for key in ["ALPHA", "FORCE_REGEN"]:
        m = re.search(rf'-\s*name:\s*{key}\s*\n\s*value:\s*"([^"]*)"', ds)
        if m:
            cfg[f"PREP_{key}"] = m.group(1)

    # --- clients-stateful.yaml ---
    cl = _read(CLIENTS_YAML)
    for tier in ["low", "mid", "high"]:
        m = re.search(
            rf'name:\s*client-{tier}\s*\n\s*namespace:\s*mlflow\s*\n\s*spec:\s*\n\s*serviceName:\s*"client-{tier}"\s*\n\s*replicas:\s*(\d+)',
            cl,
        )
        if m:
            cfg[f"REPLICAS_{tier.upper()}"] = m.group(1)
    # CUT_LAYER override in client env
    m = re.search(r'-\s*name:\s*CUT_LAYER\s*\n\s*value:\s*"([^"]*)"', cl)
    if m:
        cfg["CLIENT_CUT_LAYER"] = m.group(1)

    return cfg

# ---------------------------------------------------------------------------
# Config writing
# ---------------------------------------------------------------------------
def write_config(updates: dict[str, str]):
    # --- server-deployment.yaml ConfigMap ---
    cm_updates = {k: v for k, v in updates.items() if k in CONFIGMAP_KEYS}
    if cm_updates:
        content = _read(SERVER_YAML)
        for k, v in cm_updates.items():
            content = _update_configmap_val(content, k, v)
        _write(SERVER_YAML, content)

    # --- dataset-prep-job.yaml ---
    prep_updates = {k.replace("PREP_", ""): v for k, v in updates.items() if k.startswith("PREP_")}
    if prep_updates:
        content = _read(DATASET_YAML)
        for k, v in prep_updates.items():
            content = _update_env_val(content, k, v)
        _write(DATASET_YAML, content)

    # --- clients-stateful.yaml ---
    cl_content = None
    for tier in ["LOW", "MID", "HIGH"]:
        key = f"REPLICAS_{tier}"
        if key in updates:
            if cl_content is None:
                cl_content = _read(CLIENTS_YAML)
            cl_content = _update_replicas(cl_content, f"client-{tier.lower()}", int(updates[key]))
    if "CLIENT_CUT_LAYER" in updates:
        if cl_content is None:
            cl_content = _read(CLIENTS_YAML)
        cl_content = _update_env_val(cl_content, "CUT_LAYER", updates["CLIENT_CUT_LAYER"])
    if cl_content is not None:
        _write(CLIENTS_YAML, cl_content)

# ---------------------------------------------------------------------------
# kubectl helpers
# ---------------------------------------------------------------------------
async def _kubectl(*args: str) -> dict:
    cmd = ["kubectl"] + list(args)
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await proc.communicate()
    return {
        "returncode": proc.returncode,
        "stdout": stdout.decode(),
        "stderr": stderr.decode(),
        "cmd": " ".join(cmd),
    }

async def deploy_server():
    r1 = await _kubectl("apply", "-f", str(SERVER_YAML))
    r2 = await _kubectl("rollout", "restart", "deployment/federated-server", "-n", "mlflow")
    return [r1, r2]

async def deploy_clients():
    r1 = await _kubectl("delete", "-f", str(CLIENTS_YAML), "--ignore-not-found")
    r2 = await _kubectl("apply", "-f", str(CLIENTS_YAML))
    return [r1, r2]

async def deploy_dataset_prep():
    r1 = await _kubectl("delete", "job", "dataset-prep", "-n", "mlflow", "--ignore-not-found")
    r2 = await _kubectl("apply", "-f", str(DATASET_YAML), "-n", "mlflow")
    return [r1, r2]

async def deploy_all():
    results = []
    results += await deploy_dataset_prep()
    results += await deploy_server()
    results += await deploy_clients()
    return results

# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.get("/api/config")
def get_config():
    return read_config()

@app.post("/api/config")
def update_config(body: ConfigUpdate):
    try:
        write_config(body.config)
        return {"status": "ok", "updated": list(body.config.keys())}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/api/deploy")
async def deploy(body: DeployRequest):
    dispatch = {
        "server": deploy_server,
        "clients": deploy_clients,
        "dataset-prep": deploy_dataset_prep,
        "all": deploy_all,
    }
    fn = dispatch.get(body.target)
    if not fn:
        raise HTTPException(400, f"Unknown target: {body.target}")
    results = await fn()
    ok = all(r["returncode"] == 0 for r in results)
    return {"status": "ok" if ok else "error", "results": results}

@app.get("/api/pods")
async def get_pods():
    r = await _kubectl("get", "pods", "-n", "mlflow", "-o", "json")
    if r["returncode"] != 0:
        return {"pods": [], "error": r["stderr"]}
    try:
        data = json.loads(r["stdout"])
        pods = []
        for item in data.get("items", []):
            name = item["metadata"]["name"]
            phase = item["status"].get("phase", "Unknown")
            ready = "0/0"
            cs = item["status"].get("containerStatuses", [])
            if cs:
                rdy = sum(1 for c in cs if c.get("ready"))
                ready = f"{rdy}/{len(cs)}"
            pods.append({"name": name, "phase": phase, "ready": ready})
        return {"pods": pods}
    except json.JSONDecodeError:
        return {"pods": [], "error": "Failed to parse kubectl output"}

# ---------------------------------------------------------------------------
# Static files & SPA fallback
# ---------------------------------------------------------------------------
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

@app.get("/")
def index():
    return FileResponse(str(STATIC / "index.html"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9090)
