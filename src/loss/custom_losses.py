"""
Custom Loss Functions for Landmark-to-Blendshape Training

Includes:
1. Symmetry Loss - Ensures left-right facial symmetry
2. Temporal Smoothing Loss - Penalizes jitter and sudden changes
3. Physical Constraint Loss - Enforces realistic blendshape relationships
4. Combined Loss - Weighted combination of all losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict


class SymmetryLoss(nn.Module):
    """
    Enforces left-right symmetry on facial blendshapes.

    Unless intentionally asymmetric (e.g., wink), symmetric facial features
    (left/right eyes, eyebrows, cheeks) should have similar activations.

    Args:
        symmetric_pairs: List of (left_idx, right_idx) pairs
        weight: Loss weight coefficient
    """

    def __init__(
        self,
        symmetric_pairs: Optional[List[Tuple[int, int]]] = None,
        weight: float = 1.0
    ):
        super().__init__()
        self.weight = weight

        if symmetric_pairs is None:
            # Default ARKit symmetric pairs
            self.symmetric_pairs = [
                (0, 1),   # eyeBlinkLeft, eyeBlinkRight
                (2, 3),   # eyeLookDownLeft, eyeLookDownRight
                (4, 5),   # eyeLookInLeft, eyeLookInRight
                (6, 7),   # eyeLookOutLeft, eyeLookOutRight
                (8, 9),   # eyeLookUpLeft, eyeLookUpRight
                (10, 11), # eyeSquintLeft, eyeSquintRight
                (12, 13), # eyeWideLeft, eyeWideRight
                (14, 15), # browDownLeft, browDownRight
                (16, 17), # browInnerUp (symmetric)
                (18, 19), # browOuterUpLeft, browOuterUpRight
                (20, 21), # cheekPuff (symmetric but may have left/right)
                (22, 23), # cheekSquintLeft, cheekSquintRight
                # Add more pairs as needed
            ]
        else:
            self.symmetric_pairs = symmetric_pairs

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute symmetry loss.

        Args:
            predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)
            targets: Target blendshapes (batch, seq_len, num_blendshapes)

        Returns:
            Symmetry loss (scalar)
        """
        loss = 0.0
        num_pairs = len(self.symmetric_pairs)

        for left_idx, right_idx in self.symmetric_pairs:
            # Check if indices are valid
            if left_idx >= predictions.shape[-1] or right_idx >= predictions.shape[-1]:
                continue

            # Compute difference between symmetric pairs
            pred_diff = torch.abs(
                predictions[..., left_idx] - predictions[..., right_idx]
            )
            target_diff = torch.abs(
                targets[..., left_idx] - targets[..., right_idx]
            )

            # Penalize if prediction asymmetry doesn't match target asymmetry
            loss += F.mse_loss(pred_diff, target_diff)

        return self.weight * (loss / num_pairs) if num_pairs > 0 else torch.tensor(0.0)


class TemporalSmoothingLoss(nn.Module):
    """
    Penalizes sudden changes in blendshape values across frames.

    This ensures smooth, natural-looking animations without jitter.
    Uses both first-order (velocity) and second-order (acceleration) differences.

    Args:
        weight_velocity: Weight for first-order smoothing (default: 1.0)
        weight_acceleration: Weight for second-order smoothing (default: 0.5)
    """

    def __init__(
        self,
        weight_velocity: float = 1.0,
        weight_acceleration: float = 0.5
    ):
        super().__init__()
        self.weight_velocity = weight_velocity
        self.weight_acceleration = weight_acceleration

    def forward(self, predictions: torch.Tensor) -> torch.Tensor:
        """
        Compute temporal smoothing loss.

        Args:
            predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)

        Returns:
            Smoothing loss (scalar)
        """
        if predictions.shape[1] < 2:
            return torch.tensor(0.0, device=predictions.device)

        # First-order difference (velocity)
        velocity = predictions[:, 1:, :] - predictions[:, :-1, :]
        velocity_loss = torch.mean(velocity ** 2)

        # Second-order difference (acceleration)
        if predictions.shape[1] >= 3:
            acceleration = velocity[:, 1:, :] - velocity[:, :-1, :]
            acceleration_loss = torch.mean(acceleration ** 2)
        else:
            acceleration_loss = torch.tensor(0.0, device=predictions.device)

        total_loss = (
            self.weight_velocity * velocity_loss +
            self.weight_acceleration * acceleration_loss
        )

        return total_loss


class PhysicalConstraintLoss(nn.Module):
    """
    Enforces physical constraints and realistic relationships between blendshapes.

    Examples:
    - Mouth cannot be fully open and fully closed simultaneously
    - Eye blink and eye wide are mutually exclusive
    - Certain combinations are anatomically impossible

    Args:
        constraint_pairs: List of (idx1, idx2, constraint_type) tuples
        weight: Loss weight coefficient
    """

    def __init__(
        self,
        constraint_pairs: Optional[List[Tuple[int, int, str]]] = None,
        weight: float = 0.5
    ):
        super().__init__()
        self.weight = weight

        if constraint_pairs is None:
            # Default constraints (mutually exclusive pairs)
            self.constraint_pairs = [
                (0, 12, 'exclusive'),  # eyeBlinkLeft vs eyeWideLeft
                (1, 13, 'exclusive'),  # eyeBlinkRight vs eyeWideRight
                # Add more constraints as needed
            ]
        else:
            self.constraint_pairs = constraint_pairs

    def forward(self, predictions: torch.Tensor) -> torch.Tensor:
        """
        Compute physical constraint loss.

        Args:
            predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)

        Returns:
            Constraint loss (scalar)
        """
        loss = 0.0
        num_constraints = len(self.constraint_pairs)

        for idx1, idx2, constraint_type in self.constraint_pairs:
            if idx1 >= predictions.shape[-1] or idx2 >= predictions.shape[-1]:
                continue

            if constraint_type == 'exclusive':
                # Penalize when both are active simultaneously
                product = predictions[..., idx1] * predictions[..., idx2]
                loss += torch.mean(product)

            # Add other constraint types as needed (e.g., 'require', 'limit_sum')

        return self.weight * (loss / num_constraints) if num_constraints > 0 else torch.tensor(0.0)


class PerceptualBlendshapeLoss(nn.Module):
    """
    Weights different blendshapes by perceptual importance.

    Some blendshapes (eyes, mouth) are more visually important than others
    (subtle cheek movements). This loss applies different weights accordingly.

    Args:
        blendshape_weights: Tensor of shape (num_blendshapes,) with importance weights
        base_loss: Base loss function (default: MSE)
    """

    def __init__(
        self,
        blendshape_weights: Optional[torch.Tensor] = None,
        base_loss: str = 'mse'
    ):
        super().__init__()

        self.blendshape_weights = blendshape_weights
        self.base_loss = base_loss

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute perceptual loss.

        Args:
            predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)
            targets: Target blendshapes (batch, seq_len, num_blendshapes)

        Returns:
            Weighted loss (scalar)
        """
        if self.base_loss == 'mse':
            elementwise_loss = (predictions - targets) ** 2
        elif self.base_loss == 'mae':
            elementwise_loss = torch.abs(predictions - targets)
        else:
            elementwise_loss = F.mse_loss(predictions, targets, reduction='none')

        if self.blendshape_weights is not None:
            # Apply importance weights
            weights = self.blendshape_weights.to(predictions.device)
            elementwise_loss = elementwise_loss * weights.unsqueeze(0).unsqueeze(0)

        return torch.mean(elementwise_loss)


class CombinedBlendshapeLoss(nn.Module):
    """
    Combined loss function that integrates all custom losses.

    This is the main loss function used during training.

    Args:
        reconstruction_weight: Weight for base reconstruction loss (MSE/MAE)
        symmetry_weight: Weight for symmetry loss
        smoothing_weight: Weight for temporal smoothing loss
        constraint_weight: Weight for physical constraint loss
        perceptual_weight: Weight for perceptual importance weighting
        symmetric_pairs: Pairs for symmetry loss
        blendshape_weights: Importance weights for perceptual loss
    """

    def __init__(
        self,
        reconstruction_weight: float = 1.0,
        symmetry_weight: float = 0.5,
        smoothing_weight: float = 0.3,
        constraint_weight: float = 0.2,
        perceptual_weight: float = 0.5,
        symmetric_pairs: Optional[List[Tuple[int, int]]] = None,
        blendshape_weights: Optional[torch.Tensor] = None,
        reconstruction_loss_type: str = 'mse'
    ):
        super().__init__()

        self.reconstruction_weight = reconstruction_weight
        self.symmetry_weight = symmetry_weight
        self.smoothing_weight = smoothing_weight
        self.constraint_weight = constraint_weight
        self.perceptual_weight = perceptual_weight

        # Base reconstruction loss
        if reconstruction_loss_type == 'mse':
            self.reconstruction_loss = nn.MSELoss()
        elif reconstruction_loss_type == 'mae':
            self.reconstruction_loss = nn.L1Loss()
        elif reconstruction_loss_type == 'smooth_l1':
            self.reconstruction_loss = nn.SmoothL1Loss()
        else:
            self.reconstruction_loss = nn.MSELoss()

        # Custom losses
        self.symmetry_loss = SymmetryLoss(symmetric_pairs, weight=1.0)
        self.smoothing_loss = TemporalSmoothingLoss()
        self.constraint_loss = PhysicalConstraintLoss()
        self.perceptual_loss = PerceptualBlendshapeLoss(
            blendshape_weights, base_loss=reconstruction_loss_type
        )

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        return_components: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.

        Args:
            predictions: Predicted blendshapes (batch, seq_len, num_blendshapes)
            targets: Target blendshapes (batch, seq_len, num_blendshapes)
            return_components: If True, returns individual loss components

        Returns:
            Dictionary with 'total' loss and optionally individual components
        """
        # Compute individual losses
        recon_loss = self.reconstruction_loss(predictions, targets)
        sym_loss = self.symmetry_loss(predictions, targets)
        smooth_loss = self.smoothing_loss(predictions)
        const_loss = self.constraint_loss(predictions)
        percept_loss = self.perceptual_loss(predictions, targets)

        # Weighted combination
        total_loss = (
            self.reconstruction_weight * recon_loss +
            self.symmetry_weight * sym_loss +
            self.smoothing_weight * smooth_loss +
            self.constraint_weight * const_loss +
            self.perceptual_weight * percept_loss
        )

        result = {'total': total_loss}

        if return_components:
            result.update({
                'reconstruction': recon_loss,
                'symmetry': sym_loss,
                'smoothing': smooth_loss,
                'constraint': const_loss,
                'perceptual': percept_loss
            })

        return result


class AdaptiveLossWeighting(nn.Module):
    """
    Automatically learns loss weights during training.

    Based on "Multi-Task Learning Using Uncertainty to Weigh Losses"
    (Kendall et al., 2018)

    Args:
        num_losses: Number of loss components
    """

    def __init__(self, num_losses: int = 5):
        super().__init__()
        # Log variance parameters (learnable)
        self.log_vars = nn.Parameter(torch.zeros(num_losses))

    def forward(self, losses: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute weighted loss with learned uncertainty.

        Args:
            losses: List of individual loss values

        Returns:
            Combined weighted loss
        """
        total_loss = 0.0

        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total_loss += precision * loss + self.log_vars[i]

        return total_loss
