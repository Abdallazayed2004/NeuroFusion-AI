"""Experiment tracking with MLflow and reliable local JSON/CSV fallback."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.logging import get_logger

logger = get_logger("neurofusion.tracker")


def _serialize(obj: Any) -> Any:
    if is_dataclass(obj):
        return {k: _serialize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


class ExperimentTracker:
    """Tracks training runs in MLflow (when available) and always persists local JSON/CSV logs."""

    def __init__(
        self,
        experiment_name: str,
        local_runs_file: str | Path,
        use_mlflow: bool = True,
        tracking_uri: Optional[str] = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.local_runs_file = Path(local_runs_file)
        self.local_runs_file.parent.mkdir(parents=True, exist_ok=True)
        self.csv_file = self.local_runs_file.with_suffix(".csv")
        self.use_mlflow = use_mlflow
        self._mlflow = None
        self._mlflow_run = None
        self._active_run: Optional[Dict[str, Any]] = None

        if self.use_mlflow:
            try:
                import mlflow

                if tracking_uri:
                    mlflow.set_tracking_uri(tracking_uri)
                else:
                    mlflow.set_tracking_uri((self.local_runs_file.parent.parent.parent / "mlruns").as_uri())
                mlflow.set_experiment(self.experiment_name)
                self._mlflow = mlflow
            except Exception as exc:
                logger.warning("MLflow unavailable (%s); using local JSON/CSV tracking only.", exc)
                self.use_mlflow = False

    def start_run(self, run_name: str, params: Dict[str, Any]) -> None:
        self._active_run = {
            "run_name": run_name,
            "experiment_name": self.experiment_name,
            "start_time": time.time(),
            "params": _serialize(params),
            "metrics_history": [],
            "final_metrics": {},
            "artifacts": {},
            "status": "running",
        }
        if self._mlflow is not None:
            try:
                self._mlflow_run = self._mlflow.start_run(run_name=run_name)
                flat_params = {}
                for k, v in _serialize(params).items():
                    if isinstance(v, dict):
                        for sk, sv in v.items():
                            flat_params[f"{k}.{sk}"] = str(sv)[:250]
                    else:
                        flat_params[str(k)] = str(v)[:250]
                self._mlflow.log_params(flat_params)
            except Exception as exc:
                logger.warning("MLflow start_run failed (%s); continuing locally.", exc)
                self._mlflow_run = None

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        clean = {k: float(v) for k, v in metrics.items()}
        if self._active_run is not None:
            entry = dict(clean)
            if step is not None:
                entry["step"] = step
            self._active_run["metrics_history"].append(entry)
        if self._mlflow is not None and self._mlflow_run is not None:
            try:
                self._mlflow.log_metrics(clean, step=step)
            except Exception:
                pass

    def log_artifact(self, key: str, path: str | Path) -> None:
        path_str = str(path)
        if self._active_run is not None:
            self._active_run["artifacts"][key] = path_str
        if self._mlflow is not None and self._mlflow_run is not None and Path(path).exists():
            try:
                self._mlflow.log_artifact(path_str)
            except Exception:
                pass

    def end_run(self, final_metrics: Optional[Dict[str, Any]] = None, status: str = "completed") -> None:
        if self._active_run is None:
            return
        duration = time.time() - self._active_run["start_time"]
        self._active_run["duration_seconds"] = round(duration, 2)
        self._active_run["status"] = status
        if final_metrics:
            self._active_run["final_metrics"] = _serialize(final_metrics)

        if self._mlflow is not None and self._mlflow_run is not None:
            try:
                numeric_finals = {
                    k: float(v)
                    for k, v in (final_metrics or {}).items()
                    if isinstance(v, (int, float))
                }
                numeric_finals["duration_seconds"] = duration
                self._mlflow.log_metrics(numeric_finals)
                self._mlflow.end_run()
            except Exception:
                pass
            finally:
                self._mlflow_run = None

        self._persist_local_run(self._active_run)
        self._active_run = None

    def _persist_local_run(self, run_record: Dict[str, Any]) -> None:
        runs = []
        if self.local_runs_file.exists():
            try:
                with open(self.local_runs_file, "r", encoding="utf-8") as f:
                    runs = json.load(f)
            except Exception:
                runs = []
        runs = [r for r in runs if r.get("run_name") != run_record.get("run_name")]
        runs.append(run_record)
        with open(self.local_runs_file, "w", encoding="utf-8") as f:
            json.dump(runs, f, indent=2)

        # Also maintain a compact CSV summary
        fieldnames = [
            "run_name",
            "status",
            "duration_seconds",
            "model_name",
            "best_val_dice",
            "best_val_loss",
            "best_epoch",
            "checkpoint_path",
        ]
        rows = []
        for r in runs:
            fm = r.get("final_metrics", {})
            params = r.get("params", {})
            rows.append(
                {
                    "run_name": r.get("run_name", ""),
                    "status": r.get("status", ""),
                    "duration_seconds": r.get("duration_seconds", ""),
                    "model_name": params.get("model_name", ""),
                    "best_val_dice": fm.get("best_val_dice", ""),
                    "best_val_loss": fm.get("best_val_loss", ""),
                    "best_epoch": fm.get("best_epoch", ""),
                    "checkpoint_path": r.get("artifacts", {}).get("best_checkpoint", ""),
                }
            )
        with open(self.csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
