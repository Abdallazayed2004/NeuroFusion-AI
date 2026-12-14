"""Training framework components: losses, optimizers, schedulers, early stopping, and trainer."""

from src.training.early_stopping import EarlyStopping
from src.training.losses import BCEDiceLoss, DiceLoss, build_loss
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.training.trainer import SegmentationTrainer

__all__ = [
    "BCEDiceLoss",
    "DiceLoss",
    "EarlyStopping",
    "SegmentationTrainer",
    "build_loss",
    "build_optimizer",
    "build_scheduler",
]
