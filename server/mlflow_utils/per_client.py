"""
Per-client data logging as a single accumulating HTML artifact.

MLflow renders HTML files natively in the Artifacts tab — no download needed.
Each round's data is written to a single file `per_client_log.html` that
overwrites itself in SeaweedFS/S3 (same S3 key = replace).

The HTML shows all rounds as collapsible sections (latest open by default),
with each client's metrics in a compact table.
"""

from __future__ import annotations

import math
import os
import tempfile
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Module-level accumulators:
#   _log:  {round_id -> {client_id -> {...}}}
#   _meta: {round_id -> {num_clients, n_received}}
# ---------------------------------------------------------------------------
_log:  dict[int, dict] = {}
_meta: dict[int, dict] = {}


def reset_per_client_log() -> None:
    """Clear accumulated round data. Call when starting a new MLflow run."""
    global _log, _meta
    _log  = {}
    _meta = {}


def log_per_client_artifact(
    round_id: int,
    clients: dict,
    num_clients: int = 0,
    n_received: int = 0,
) -> dict[str, float]:
    """
    Accumulate per-client data for round_id and overwrite the single HTML
    artifact `per_client_log.html` in the active MLflow run.

    Args:
        round_id:    Current round number.
        clients:     {client_id: {...}} dict (all queried clients).
        num_clients: Total registered clients (for the title line).
        n_received:  Number of clients whose gradient was accepted this round.

    Returns derived scalar metrics for log_round_metrics:
        clients/staleness_max, clients/staleness_mean, clients/sel_freq_std
    """
    import mlflow

    global _log, _meta
    derived: dict[str, float] = {}

    if not clients:
        return derived

    _log[round_id]  = clients
    _meta[round_id] = {
        "num_clients": num_clients or len(clients),
        "n_received":  n_received,
    }

    # --- Derived scalars ---
    staleness_ages: list[float] = []
    sel_freqs: list[float] = []
    for cdata in clients.values():
        age = cdata.get("staleness_age")
        if age is not None:
            staleness_ages.append(float(age))
        times_sel = cdata.get("times_selected_cumulative")
        if times_sel is not None:
            sel_freqs.append(float(times_sel) / max(round_id, 1))

    if staleness_ages:
        derived["clients/staleness_max"]  = float(max(staleness_ages))
        derived["clients/staleness_mean"] = float(sum(staleness_ages) / len(staleness_ages))
    if len(sel_freqs) >= 2:
        mean_f = sum(sel_freqs) / len(sel_freqs)
        var_f  = sum((f - mean_f) ** 2 for f in sel_freqs) / len(sel_freqs)
        derived["clients/sel_freq_std"] = float(math.sqrt(var_f))

    # --- Build and upload HTML ---
    html = _build_html()
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".html", delete=False, prefix="pclient_", encoding="utf-8"
        ) as fh:
            fh.write(html)
            tmp_path = fh.name

        fixed_path = os.path.join(os.path.dirname(tmp_path), "per_client_log.html")
        os.rename(tmp_path, fixed_path)
        tmp_path = fixed_path
        mlflow.log_artifact(tmp_path)   # same key each round → overwrites in S3
    except Exception as exc:
        print(f"  [MLflow/per_client] Failed to log HTML artifact for round {round_id}: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return derived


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
            border-radius: 6px; margin-bottom: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,.06); }
  summary { padding: 8px 12px; font-weight: 600; cursor: pointer;
            background: #f0f4f8; border-radius: 6px 6px 0 0;
            list-style: none; display: flex; align-items: center; gap: 8px; }
  summary::-webkit-details-marker { display: none; }
  summary::before { content: "▶"; font-size: 10px; transition: transform .2s; }
  details[open] summary::before { transform: rotate(90deg); }
  table  { border-collapse: collapse; width: 100%; font-size: 12px; }
  th     { background: #e8edf2; color: #2c3e50; padding: 5px 8px;
            text-align: left; border-bottom: 2px solid #c8d0da; }
  td     { padding: 4px 8px; border-bottom: 1px solid #eef0f4; }
  tr:hover td { background: #f7f9fc; }
  .badge-sel  { background: #d4edda; color: #155724; border-radius: 3px;
                padding: 1px 6px; font-size: 11px; font-weight: 600; }
  .badge-que  { background: #cce5ff; color: #004085; border-radius: 3px;
                padding: 1px 6px; font-size: 11px; }
  .badge-miss { background: #f8d7da; color: #721c24; border-radius: 3px;
                padding: 1px 6px; font-size: 11px; }
  .na { color: #aaa; }
</style>
"""

_COLUMNS = [
    ("client_id",                  "Client"),
    ("queried",                    "Queried"),
    ("selected",                   "Selected"),
    ("gradient_accepted",          "Received"),
    ("local_loss",                 "Loss"),
    ("T_actual",                   "T actual (s)"),
    ("T_predicted",                "T pred (s)"),
    ("tau_comp",                   "τ_comp (s)"),
    ("tau_comm",                   "τ_comm (s)"),
    ("battery",                    "Battery %"),
    ("cpu_free_pct",               "CPU free %"),
    ("mem_free_pct",               "Mem free %"),
    ("bandwidth_mbps",             "BW Mbps"),
    ("score",                      "Score"),
    ("staleness_age",              "Staleness"),
    ("times_selected_cumulative",  "Sel×total"),
    ("times_queried_cumulative",   "Que×total"),
]


def _fmt(key: str, val) -> str:
    if val is None:
        return '<span class="na">—</span>'
    if key == "selected":
        if val:
            return '<span class="badge-sel">✓ yes</span>'
        return '<span class="badge-miss">no</span>'
    if key == "queried":
        if val:
            return '<span class="badge-que">✓ yes</span>'
        return '<span class="na">no</span>'
    if key == "gradient_accepted":
        if val:
            return '<span class="badge-sel">✓</span>'
        return '<span class="badge-miss">✗</span>'
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return '<span class="na">—</span>'
        return f"{val:.3f}"
    return str(val)


def _build_html() -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total_rounds = len(_log)

    sections = []
    for rnd in sorted(_log.keys(), reverse=True):   # latest first
        clients    = _log[rnd]
        meta       = _meta.get(rnd, {})
        num_all    = meta.get("num_clients", len(clients))
        n_received = meta.get("n_received", 0)
        n_sel      = sum(1 for c in clients.values() if c.get("selected"))
        n_que      = sum(1 for c in clients.values() if c.get("queried"))

        rows = []
        for cid, cdata in sorted(clients.items()):
            cells = [f"<td><code>{cid}</code></td>"]
            for col_key, _ in _COLUMNS[1:]:           # skip client_id column
                cells.append(f"<td>{_fmt(col_key, cdata.get(col_key))}</td>")
            rows.append(f"<tr>{''.join(cells)}</tr>")

        header_cells = "".join(f"<th>{label}</th>" for _, label in _COLUMNS)
        open_attr = " open" if rnd == max(_log.keys()) else ""

        sections.append(f"""
<details{open_attr}>
  <summary>Round {rnd} &nbsp;·&nbsp; {num_all} clients
    &nbsp; <span class="badge-que">{n_que} queried</span>
    &nbsp; <span class="badge-sel">{n_sel} selected</span>
    &nbsp; <span class="badge-sel">{n_received} received</span>
  </summary>
  <table>
    <thead><tr>{header_cells}</tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
</details>""")

    body = "\n".join(sections) if sections else "<p>No data yet.</p>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Per-Client Log</title>
  {_CSS}
</head>
<body>
  <h1>Per-Client Log</h1>
  <p class="meta">
    Rounds logged: <strong>{total_rounds}</strong> &nbsp;|&nbsp;
    Last updated: <strong>{now}</strong> &nbsp;|&nbsp;
    Latest round open by default. Overwritten each round (1 file per run).
  </p>
  {body}
</body>
</html>
"""
