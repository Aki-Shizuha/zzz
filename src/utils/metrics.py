"""
Evaluation metrics for blendshape prediction.
"""

import torch
import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error


def compute_mse(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute Mean Squared Error.

    Args:
        predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)
        targets: Target blendshapes (batch, seq_len, num_blendshapes)

    Returns:
        MSE value
    """
    return torch.mean((predictions - targets) ** 2).item()


def compute_mae(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute Mean Absolute Error.

    Args:
        predictions: Predicted blendshapes
        targets: Target blendshapes

    Returns:
        MAE value
    """
    return torch.mean(torch.abs(predictions - targets)).item()


def compute_rmse(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute Root Mean Squared Error.

    Args:
        predictions: Predicted blendshapes
        targets: Target blendshapes

    Returns:
        RMSE value
    """
    return torch.sqrt(torch.mean((predictions - targets) ** 2)).item()


def compute_per_blendshape_error(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    metric: str = 'mae'
) -> torch.Tensor:
    """
    Compute error for each blendshape separately.

    Args:
        predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)
        targets: Target blendshapes (batch, seq_len, num_blendshapes)
        metric: Error metric ('mae', 'mse', 'rmse')

    Returns:
        Per-blendshape errors of shape (num_blendshapes,)
    """
    if metric == 'mae':
        errors = torch.mean(torch.abs(predictions - targets), dim=(0, 1))
    elif metric == 'mse':
        errors = torch.mean((predictions - targets) ** 2, dim=(0, 1))
    elif metric == 'rmse':
        errors = torch.sqrt(torch.mean((predictions - targets) ** 2, dim=(0, 1)))
    else:
        raise ValueError(f"Unknown metric: {metric}")

    return errors


def compute_temporal_consistency(predictions: torch.Tensor) -> float:
    """
    Measure temporal consistency (smoothness) of predictions.

    Lower values indicate smoother predictions.

    Args:
        predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)

    Returns:
        Temporal consistency score
    """
    # First-order differences
    diffs = predictions[:, 1:, :] - predictions[:, :-1, :]
    consistency = torch.mean(diffs ** 2).item()

    return consistency


def compute_symmetry_error(
    predictions: torch.Tensor,
    symmetric_pairs: List[tuple]
) -> float:
    """
    Measure symmetry error for symmetric blendshape pairs.

    Args:
        predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)
        symmetric_pairs: List of (left_idx, right_idx) tuples

    Returns:
        Symmetry error
    """
    total_error = 0.0
    num_pairs = len(symmetric_pairs)

    for left_idx, right_idx in symmetric_pairs:
        if left_idx < predictions.shape[-1] and right_idx < predictions.shape[-1]:
            left = predictions[..., left_idx]
            right = predictions[..., right_idx]
            total_error += torch.mean(torch.abs(left - right)).item()

    return total_error / num_pairs if num_pairs > 0 else 0.0


def compute_correlation(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute Pearson correlation coefficient.

    Args:
        predictions: Predicted blendshapes
        targets: Target blendshapes

    Returns:
        Correlation coefficient
    """
    pred_flat = predictions.flatten()
    target_flat = targets.flatten()

    pred_mean = torch.mean(pred_flat)
    target_mean = torch.mean(target_flat)

    numerator = torch.sum((pred_flat - pred_mean) * (target_flat - target_mean))
    denominator = torch.sqrt(
        torch.sum((pred_flat - pred_mean) ** 2) *
        torch.sum((target_flat - target_mean) ** 2)
    )

    correlation = numerator / (denominator + 1e-8)
    return correlation.item()


def compute_all_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    symmetric_pairs: Optional[List[tuple]] = None
) -> Dict[str, float]:
    """
    Compute all evaluation metrics.

    Args:
        predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)
        targets: Target blendshapes (batch, seq_len, num_blendshapes)
        symmetric_pairs: Optional list of symmetric pairs for symmetry error

    Returns:
        Dictionary of metrics
    """
    metrics = {
        'mse': compute_mse(predictions, targets),
        'mae': compute_mae(predictions, targets),
        'rmse': compute_rmse(predictions, targets),
        'correlation': compute_correlation(predictions, targets),
        'temporal_consistency': compute_temporal_consistency(predictions)
    }

    if symmetric_pairs is not None:
        metrics['symmetry_error'] = compute_symmetry_error(predictions, symmetric_pairs)

    return metrics


class MetricsTracker:
    """
    Tracks metrics over multiple batches/epochs.
    """

    def __init__(self):
        self.metrics = {}
        self.counts = {}

    def update(self, metrics: Dict[str, float], count: int = 1):
        """
        Update tracked metrics with new values.

        Args:
            metrics: Dictionary of metric values
            count: Number of samples contributing to these metrics
        """
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = 0.0
                self.counts[key] = 0

            self.metrics[key] += value * count
            self.counts[key] += count

    def compute_average(self) -> Dict[str, float]:
        """
        Compute average metrics.

        Returns:
            Dictionary of averaged metrics
        """
        avg_metrics = {}
        for key in self.metrics:
            if self.counts[key] > 0:
                avg_metrics[key] = self.metrics[key] / self.counts[key]
            else:
                avg_metrics[key] = 0.0

        return avg_metrics

    def reset(self):
        """
        Reset all tracked metrics.
        """
        self.metrics = {}
        self.counts = {}

    def get_summary_string(self) -> str:
        """
        Get a formatted string summarizing all metrics.

        Returns:
            Summary string
        """
        avg_metrics = self.compute_average()
        summary_parts = []

        for key, value in avg_metrics.items():
            summary_parts.append(f"{key}: {value:.6f}")

        return " | ".join(summary_parts)
