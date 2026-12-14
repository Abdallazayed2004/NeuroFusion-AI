"""Evaluation metrics, test-set evaluator, and comparative reporting."""

from src.evaluation.comparison import build_comparison_table, generate_comparison_report
from src.evaluation.evaluator import evaluate_model_on_loader, optimize_threshold_on_validation
from src.evaluation.metrics import SegmentationMetricsAccumulator, compute_binary_segmentation_metrics

__all__ = [
    "SegmentationMetricsAccumulator",
    "build_comparison_table",
    "compute_binary_segmentation_metrics",
    "evaluate_model_on_loader",
    "generate_comparison_report",
    "optimize_threshold_on_validation",
]
