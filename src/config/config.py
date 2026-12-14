"""Typed configuration loader for NeuroFusion AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


@dataclass
class SplitRatios:
    train: float = 0.70
    val: float = 0.15
    test: float = 0.15


@dataclass
class DataConfig:
    dataset_name: str = "LGG MRI Segmentation (TCIA)"
    kaggle_handle: str = "mateuszbuda/lgg-mri-segmentation"
    raw_dir: str = "data/raw/lgg-mri-segmentation"
    processed_dir: str = "data/processed"
    splits_file: str = "artifacts/metrics/patient_splits.json"
    dataset_summary_file: str = "artifacts/metrics/dataset_summary.json"
    image_size: int = 256
    in_channels: int = 3
    split_ratios: SplitRatios = field(default_factory=SplitRatios)
    foreground_oversample_prob: float = 0.65


@dataclass
class LossConfig:
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    smooth: float = 1e-5


@dataclass
class SchedulerConfig:
    type: str = "cosine"
    warmup_epochs: int = 2


@dataclass
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 16
    num_workers: int = 2
    learning_rate: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 6
    use_amp: bool = True
    loss: LossConfig = field(default_factory=LossConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)


@dataclass
class EvaluationConfig:
    default_threshold: float = 0.5
    optimize_threshold_on_val: bool = True
    threshold_grid: List[float] = field(
        default_factory=lambda: [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    )
    empty_mask_convention: str = "both_empty_is_one"


@dataclass
class ArtifactConfig:
    root_dir: str = "artifacts"
    checkpoints_dir: str = "artifacts/checkpoints"
    metrics_dir: str = "artifacts/metrics"
    figures_dir: str = "artifacts/figures"
    reports_dir: str = "artifacts/reports"


@dataclass
class TrackingConfig:
    use_mlflow: bool = True
    experiment_name: str = "NeuroFusion-LGG-Segmentation"
    local_runs_file: str = "artifacts/metrics/experiment_runs.json"


@dataclass
class HostingConfig:
    hf_repo_id: str = ""
    checkpoint_urls: Dict[str, str] = field(default_factory=dict)


@dataclass
class ProjectConfig:
    name: str = "NeuroFusion AI"
    subtitle: str = "Hybrid CNN-Transformer Brain Tumor Segmentation System"
    seed: int = 42
    research_disclaimer: str = (
        "Research prototype for educational purposes only; not clinically validated."
    )
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    artifacts: ArtifactConfig = field(default_factory=ArtifactConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    hosting: HostingConfig = field(default_factory=HostingConfig)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        """Resolve a path relative to the project root if it is not absolute."""
        p = Path(rel_or_abs)
        return p if p.is_absolute() else get_project_root() / p


def _merge_dict(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(config_path: Optional[str | Path] = None) -> ProjectConfig:
    """Load YAML configuration and apply environment overrides."""
    root = get_project_root()
    path = Path(config_path) if config_path else root / "config.yaml"
    raw: Dict[str, Any] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    proj = raw.get("project", {})
    data_raw = raw.get("data", {})
    train_raw = raw.get("training", {})
    eval_raw = raw.get("evaluation", {})
    art_raw = raw.get("artifacts", {})
    track_raw = raw.get("tracking", {})
    host_raw = raw.get("hosting", {})

    split_ratios = SplitRatios(**data_raw.get("split_ratios", {}))
    data_cfg = DataConfig(
        dataset_name=data_raw.get("dataset_name", DataConfig.dataset_name),
        kaggle_handle=data_raw.get("kaggle_handle", DataConfig.kaggle_handle),
        raw_dir=os.environ.get("NEUROFUSION_DATA_DIR") or data_raw.get("raw_dir", DataConfig.raw_dir),
        processed_dir=data_raw.get("processed_dir", DataConfig.processed_dir),
        splits_file=data_raw.get("splits_file", DataConfig.splits_file),
        dataset_summary_file=data_raw.get("dataset_summary_file", DataConfig.dataset_summary_file),
        image_size=int(data_raw.get("image_size", DataConfig.image_size)),
        in_channels=int(data_raw.get("in_channels", DataConfig.in_channels)),
        split_ratios=split_ratios,
        foreground_oversample_prob=float(
            data_raw.get("foreground_oversample_prob", DataConfig.foreground_oversample_prob)
        ),
    )

    loss_cfg = LossConfig(**train_raw.get("loss", {}))
    sched_cfg = SchedulerConfig(**train_raw.get("scheduler", {}))
    train_cfg = TrainingConfig(
        epochs=int(train_raw.get("epochs", TrainingConfig.epochs)),
        batch_size=int(train_raw.get("batch_size", TrainingConfig.batch_size)),
        num_workers=int(train_raw.get("num_workers", TrainingConfig.num_workers)),
        learning_rate=float(train_raw.get("learning_rate", TrainingConfig.learning_rate)),
        min_lr=float(train_raw.get("min_lr", TrainingConfig.min_lr)),
        weight_decay=float(train_raw.get("weight_decay", TrainingConfig.weight_decay)),
        grad_clip_norm=float(train_raw.get("grad_clip_norm", TrainingConfig.grad_clip_norm)),
        early_stopping_patience=int(
            train_raw.get("early_stopping_patience", TrainingConfig.early_stopping_patience)
        ),
        use_amp=bool(train_raw.get("use_amp", TrainingConfig.use_amp)),
        loss=loss_cfg,
        scheduler=sched_cfg,
    )

    eval_cfg = EvaluationConfig(**eval_raw) if eval_raw else EvaluationConfig()
    art_cfg = ArtifactConfig(**art_raw) if art_raw else ArtifactConfig()
    track_cfg = TrackingConfig(**track_raw) if track_raw else TrackingConfig()

    urls = dict(host_raw.get("checkpoint_urls", {}))
    for key in ("unet", "transunet", "neurofusion"):
        env_val = os.environ.get(f"NEUROFUSION_{key.upper()}_URL")
        if env_val:
            urls[key] = env_val
    host_cfg = HostingConfig(
        hf_repo_id=os.environ.get("NEUROFUSION_HF_REPO_ID") or host_raw.get("hf_repo_id", ""),
        checkpoint_urls=urls,
    )

    return ProjectConfig(
        name=proj.get("name", ProjectConfig.name),
        subtitle=proj.get("subtitle", ProjectConfig.subtitle),
        seed=int(proj.get("seed", ProjectConfig.seed)),
        research_disclaimer=proj.get("research_disclaimer", ProjectConfig.research_disclaimer),
        data=data_cfg,
        training=train_cfg,
        evaluation=eval_cfg,
        artifacts=art_cfg,
        tracking=track_cfg,
        hosting=host_cfg,
    )
