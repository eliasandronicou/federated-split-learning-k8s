"""
MLflow model registry operations.
"""

from .client import get_client


def get_alias_version(model_name: str, alias: str) -> str | None:
    """Get model version by alias."""
    try:
        mv = get_client().get_model_version_by_alias(model_name, alias)
        return mv.version
    except Exception:
        return None


def set_alias(model_name: str, alias: str, version: str | None) -> None:
    """Set alias for a model version."""
    if version is None:
        print(f"  WARNING: skipping set_alias('{alias}') — version is None")
        return
    get_client().set_registered_model_alias(model_name, alias, version)


def delete_alias(model_name: str, alias: str) -> None:
    """Delete an alias from a model."""
    try:
        get_client().delete_registered_model_alias(model_name, alias)
    except Exception:
        pass


def latest_registered_version(model_name: str) -> str | None:
    """Get the latest registered version of a model."""
    versions = get_client().search_model_versions(f"name='{model_name}'")
    if not versions:
        return None
    return max(versions, key=lambda v: int(v.version)).version


def promote_if_better(
    model_name: str,
    latest_v: str,
    latest_acc: float,
    champion_acc: float,
) -> bool:
    """Promote latest model to champion if it's better.
    
    Args:
        model_name: Name of the registered model
        latest_v: Version of the latest model
        latest_acc: Accuracy of the latest model
        champion_acc: Accuracy of the current champion
    
    Returns:
        True if promoted, False otherwise
    """
    if latest_acc <= champion_acc:
        print(
            f"  Latest ({latest_acc:.4f}) did not beat champion "
            f"({champion_acc:.4f}). No promotion."
        )
        return False

    old_champ = get_alias_version(model_name, "champion")
    delete_alias(model_name, "runner_up")
    if old_champ:
        set_alias(model_name, "runner_up", old_champ)
    set_alias(model_name, "champion", latest_v)
    print(
        f"  Promoted version {latest_v} to champion "
        f"({latest_acc:.4f} > {champion_acc:.4f})"
    )
    return True


def cleanup_old_versions(model_name: str, keep: int = 25) -> None:
    """Delete un-aliased model versions beyond the retention count."""
    client = get_client()
    try:
        all_versions = client.search_model_versions(f"name='{model_name}'")
    except Exception:
        return

    protected = set()
    for alias in ("champion", "runner_up", "latest_model"):
        v = get_alias_version(model_name, alias)
        if v:
            protected.add(str(v))

    unaliased = sorted(
        [v for v in all_versions if str(v.version) not in protected],
        key=lambda v: int(v.version),
        reverse=True,
    )
    for mv in unaliased[keep:]:
        try:
            client.delete_model_version(model_name, mv.version)
            print(f"  Cleaned up ONNX model version {mv.version}")
        except Exception as e:
            print(f"  Failed to clean version {mv.version}: {e}")


def cleanup_old_runs(model_name: str, keep: int = 25) -> None:
    """Delete old finished/failed runs beyond the retention count.

    Protects the current active run and any runs referenced by aliased
    model versions (champion, runner_up, latest_model).
    """
    import mlflow
    from .client import get_client, get_run_id
    
    client = get_client()
    experiment = client.get_experiment_by_name(
        mlflow.get_experiment(mlflow.active_run().info.experiment_id).name
        if mlflow.active_run()
        else "Default"
    )
    if experiment is None:
        return

    # Collect run IDs that must not be deleted
    protected_runs: set[str] = set()
    run_id = get_run_id()
    if run_id:
        protected_runs.add(run_id)

    for alias in ("champion", "runner_up", "latest_model"):
        v = get_alias_version(model_name, alias)
        if v:
            try:
                mv = client.get_model_version(model_name, v)
                if mv.run_id:
                    protected_runs.add(mv.run_id)
            except Exception:
                pass

    try:
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="",
            order_by=["start_time DESC"],
        )
    except Exception:
        return

    # Only consider terminated runs (FINISHED, FAILED, KILLED)
    deletable = [
        r for r in runs
        if r.info.run_id not in protected_runs
        and r.info.status in ("FINISHED", "FAILED", "KILLED")
    ]

    for run in deletable[keep:]:
        try:
            client.delete_run(run.info.run_id)
            print(f"  Cleaned up old run {run.info.run_id[:8]}...")
        except Exception as e:
            print(f"  Failed to clean run {run.info.run_id[:8]}...: {e}")
