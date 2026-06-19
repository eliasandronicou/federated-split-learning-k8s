"""
Run Summary Logging as a single accumulating HTML artifact.

MLflow renders HTML files natively in the Artifacts tab — no download needed.
Each time this is called, data is written to a single file `run_summary.html`
that overwrites itself in SeaweedFS/S3.

The HTML shows the final value for tracked metrics,
complete with summary tables and an embedded JSON.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Constants and configurations
# ---------------------------------------------------------------------------
_METRIC_CATEGORIES = {
    "model/": ["test_acc", "global_loss", "local_acc_selected", "local_loss_selected"],
    "energy/": ["server_E_total_cumulative", "client_E_total_cumulative", "server_E_train_cumulative", "client_E_train_cumulative", "server_E_comm_cumulative", "client_E_comm_cumulative", "E_train_cumulative", "E_comm_cumulative"],
    "latency/": ["T_round_wall", "T_round_simulated", "T_cumulative_wall", "T_cumulative_simulated"],
    "clients/": ["n_queried", "n_stragglers", "K_targeted", "K_actual"],
}

_HIGHER_IS_BETTER = {
    "test_acc", "local_acc_selected"
}
_LOWER_IS_BETTER = {
    "global_loss", "local_loss_selected", "n_stragglers"
}
_CUMULATIVE = {
    "server_E_total_cumulative", "client_E_total_cumulative", "server_E_train_cumulative", "client_E_train_cumulative", 
    "server_E_comm_cumulative", "client_E_comm_cumulative", "E_train_cumulative", "E_comm_cumulative", 
    "T_cumulative_wall", "T_cumulative_simulated"
}

# ---------------------------------------------------------------------------
# Module-level accumulators:
#   _log:  {round_id -> {metric_key -> value}}
#   _run_info: {key -> string}
# ---------------------------------------------------------------------------
_log: dict[int, dict[str, float]] = {}
_run_info: dict = {}
_latest_cm: list[list[int]] | None = None
_latest_cm_round: int | None = None

def reset_run_summary_log() -> None:
    """Clear accumulated data. Call when starting a new MLflow run."""
    global _log, _run_info, _latest_cm, _latest_cm_round
    _log = {}
    _run_info = {}
    _latest_cm = None
    _latest_cm_round = None


def log_run_summary_artifact(round_id: int, metrics_dict: dict[str, float]) -> None:
    """
    Accumulate metrics for round_id.
    """
    import mlflow
    global _log, _run_info

    tracked = {}
    for cat_prefix, mlist in _METRIC_CATEGORIES.items():
        for m in mlist:
            full_key = f"{cat_prefix}{m}"
            if full_key in metrics_dict:
                tracked[full_key] = metrics_dict[full_key]

    if not tracked:
        return

    if round_id not in _log:
        _log[round_id] = {}
    _log[round_id].update(tracked)

    # Bootstrap run info if not set
    if not _run_info:
        run = mlflow.active_run()
        if run:
            _run_info["run_id"] = run.info.run_id
            _run_info["run_name"] = run.info.run_name
            exp = mlflow.get_experiment(run.info.experiment_id)
            _run_info["experiment_name"] = exp.name if exp else "Unknown"
            if run.info.start_time:
                dt = datetime.fromtimestamp(run.info.start_time / 1000.0, tz=timezone.utc)
                _run_info["start_time"] = dt.strftime("%Y-%m-%d %H:%M UTC")


def log_confusion_matrix(round_id: int, cm: list[list[int]]) -> None:
    """Update the latest confusion matrix."""
    global _latest_cm, _latest_cm_round
    _latest_cm = cm
    _latest_cm_round = round_id


def generate_final_html() -> None:
    """Build and upload HTML artifact at the end of training."""
    import mlflow
    html = _build_html()
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".html", delete=False, prefix="runsum_", encoding="utf-8"
        ) as fh:
            fh.write(html)
            tmp_path = fh.name

        fixed_path = os.path.join(os.path.dirname(tmp_path), "run_summary.html")
        os.rename(tmp_path, fixed_path)
        tmp_path = fixed_path
        mlflow.log_artifact(tmp_path)
        print("  [MLflow] Final run summary HTML artifact uploaded successfully.")
    except Exception as exc:
        print(f"  [MLflow/run_summary] Failed to log summary artifact: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# HTML generation
# ---------------------------------------------------------------------------

_CSS = """
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 13px;
         background: #f5f7fa; color: #333; margin: 16px; }
  h1   { color: #2c3e50; margin-bottom: 4px; }
  .meta { color: #666; font-size: 12px; margin-bottom: 16px; }
  details { background: #fff; border: 1px solid #dde3ea;
            border-radius: 6px; margin-bottom: 12px;
            box-shadow: 0 1px 3px rgba(0,0,0,.06); }
  summary { padding: 10px 14px; font-weight: 600; cursor: pointer;
            background: #f0f4f8; border-radius: 6px 6px 0 0;
            list-style: none; display: flex; align-items: center; gap: 8px; }
  summary::-webkit-details-marker { display: none; }
  summary::before { content: "▶"; font-size: 10px; transition: transform .2s; }
  details[open] summary::before { transform: rotate(90deg); }
  table  { border-collapse: collapse; width: 100%; font-size: 13px; }
  th     { background: #e8edf2; color: #2c3e50; padding: 6px 10px;
            text-align: left; border-bottom: 2px solid #c8d0da; }
  td     { padding: 6px 10px; border-bottom: 1px solid #eef0f4; vertical-align: middle; }
  tr:hover td { background: #f7f9fc; }
  .na { color: #aaa; }
  .cm-table { width: auto; margin-top: 10px; border: 1px solid #c8d0da; }
  .cm-table th, .cm-table td { text-align: center; padding: 8px; width: 30px; height: 30px; border: 1px solid #eef0f4; }
  .cm-table th { background: #e8edf2; font-weight: bold; }
  .cm-cell { font-weight: bold; }
</style>
"""

def _fmt_val(val) -> str:
    if val is None or math.isnan(val) or math.isinf(val):
        return '<span class="na">—</span>'
    return f"{val:.4g}"

def _get_goal(base_m: str) -> str:
    if base_m in _HIGHER_IS_BETTER:
        return 'Higher is Better'
    if base_m in _LOWER_IS_BETTER:
        return 'Lower is Better'
    if base_m in _CUMULATIVE:
        return 'Cumulative Sum'
    return '<span class="na">—</span>'

def _build_html() -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    
    run_name = _run_info.get("run_name", "Unknown")
    run_id   = _run_info.get("run_id", "Unknown")
    exp_name = _run_info.get("experiment_name", "Unknown")
    start_t  = _run_info.get("start_time", "Unknown")
    
    # Pre-extract final values for metrics
    sorted_rounds = sorted(_log.keys())
    
    final_metrics = {}
    if sorted_rounds:
        for rnd in sorted_rounds:
            for m, v in _log[rnd].items():
                if v is not None and not math.isnan(v) and not math.isinf(v):
                    final_metrics[m] = v

    sections = []
    
    for cat_prefix, mlist in _METRIC_CATEGORIES.items():
        rows = []
        for base_m in mlist:
            full_key = f"{cat_prefix}{base_m}"
            if full_key not in final_metrics:
                rows.append(f"""<tr>
                    <td><code>{base_m}</code></td>
                    <td>{_fmt_val(None)}</td>
                    <td>{_get_goal(base_m)}</td>
                </tr>""")
                continue
                
            final_val = final_metrics[full_key]
            
            rows.append(f"""<tr>
                <td><strong>{base_m}</strong></td>
                <td>{_fmt_val(final_val)}</td>
                <td>{_get_goal(base_m)}</td>
            </tr>""")
            
        if rows:
            sections.append(f"""
            <details open>
              <summary>{cat_prefix.strip('/')}</summary>
              <table>
                <thead>
                  <tr>
                    <th width="40%">Metric</th>
                    <th width="30%">Final Value</th>
                    <th width="30%">Goal</th>
                  </tr>
                </thead>
                <tbody>
                  {"".join(rows)}
                </tbody>
              </table>
            </details>
            """)

    body = "\n".join(sections) if sections else "<p>No data yet.</p>"

    # Render confusion matrix if available
    cm_html = ""
    if _latest_cm is not None:
        n_classes = len(_latest_cm)
        cm_rows = []
        
        # Calculate max value for color scaling
        max_val = max((val for row in _latest_cm for val in row), default=1)
        if max_val == 0: max_val = 1
            
        for i in range(n_classes):
            cells = [f"<th>{i}</th>"]
            for j in range(n_classes):
                val = _latest_cm[i][j]
                # Light blue heatmap scale
                intensity = min(1.0, val / max_val)
                bg_color = f"rgba(44, 62, 80, {intensity * 0.7})" if val > 0 else "#fff"
                text_color = "#fff" if intensity > 0.5 else "#333"
                cells.append(f'<td class="cm-cell" style="background: {bg_color}; color: {text_color}">{val}</td>')
            cm_rows.append(f"<tr>{''.join(cells)}</tr>")
            
        header_cells = ["<th>T \ P</th>"] + [f"<th>{j}</th>" for j in range(n_classes)]
        cm_html = f"""
        <details open>
            <summary>Confusion Matrix (Round {_latest_cm_round})</summary>
            <div style="overflow-x: auto; padding: 10px;">
                <table class="cm-table">
                    <thead><tr>{''.join(header_cells)}</tr></thead>
                    <tbody>{''.join(cm_rows)}</tbody>
                </table>
            </div>
        </details>
        """

    # Ensure JSON data contains properly structured full logs
    json_data = json.dumps(_log)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Run Summary Log</title>
  {_CSS}
</head>
<body>
  <h1>Run Summary Log</h1>
  <p class="meta">
    Experiment: <strong>{exp_name}</strong> &nbsp;|&nbsp;
    Run Name: <strong>{run_name}</strong> <code>({run_id})</code> &nbsp;|&nbsp;
    Start: <strong>{start_t}</strong> &nbsp;|&nbsp;
    Last updated: <strong>{now}</strong>
  </p>
  
  {body}
  {cm_html}

  <script type="application/json" id="run-data">
    {json_data}
  </script>
</body>
</html>
"""
