"""
VRC-specific loss functions for Unified Expressions training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List

from ..model.vrc_unified_expressions import (
    get_ue_symmetric_pair_indices,
    get_ue_importance_weights_tensor,
    get_tongue_parameter_indices,
    get_eye_look_parameter_indices
)


class VRCUnifiedExpressionLoss(nn.Module):
    """
    Combined loss function for VRC Unified Expressions training.

    Includes:
    - Weighted reconstruction loss (emphasizes important parameters)
    - Symmetry loss for UE symmetric pairs
    - Temporal smoothing
    - Tongue-specific loss
    - Eye gaze accuracy loss
    """

    def __init__(
        self,
        reconstruction_weight: float = 1.0,
        symmetry_weight: float = 0.3,  # Lower for R18 asymmetry
        smoothing_weight: float = 0.5,  # Higher for VRC stability
        tongue_weight: float = 0.8,     # Important for VRC
        gaze_weight: float = 0.7,       # Important for immersion
        use_importance_weighting: bool = True
    ):
        super().__init__()

        self.reconstruction_weight = reconstruction_weight
        self.symmetry_weight = symmetry_weight
        self.smoothing_weight = smoothing_weight
        self.tongue_weight = tongue_weight
        self.gaze_weight = gaze_weight
        self.use_importance_weighting = use_importance_weighting

        # Get symmetric pairs for UE
        self.symmetric_pairs = get_ue_symmetric_pair_indices()

        # Get importance weights
        if use_importance_weighting:
            importance_weights = torch.from_numpy(
                get_ue_importance_weights_tensor()
            ).float()
            self.register_buffer('importance_weights', importance_weights)
        else:
            self.register_buffer('importance_weights', None)

        # Get tongue and eye look indices
        tongue_indices = get_tongue_parameter_indices()
        eye_look_indices = get_eye_look_parameter_indices()

        # Create masks for specialized losses
        num_params = len(get_ue_importance_weights_tensor())
        tongue_mask = torch.zeros(num_params)
        gaze_mask = torch.zeros(num_params)

        for idx in tongue_indices:
            if idx < num_params:
                tongue_mask[idx] = 1.0

        for idx in eye_look_indices:
            if idx < num_params:
                gaze_mask[idx] = 1.0

        self.register_buffer('tongue_mask', tongue_mask)
        self.register_buffer('gaze_mask', gaze_mask)

    def reconstruction_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Weighted reconstruction loss.

        Args:
            predictions: (batch, seq_len, num_params)
            targets: (batch, seq_len, num_params)

        Returns:
            Loss value
        """
        # Compute element-wise error
        error = (predictions - targets) ** 2

        # Apply importance weighting
        if self.importance_weights is not None:
            weights = self.importance_weights.unsqueeze(0).unsqueeze(0)
            error = error * weights

        return torch.mean(error)

    def symmetry_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Symmetry loss for symmetric parameter pairs.

        Args:
            predictions: (batch, seq_len, num_params)
            targets: (batch, seq_len, num_params)

        Returns:
            Loss value
        """
        if len(self.symmetric_pairs) == 0:
            return torch.tensor(0.0, device=predictions.device)

        loss = 0.0
        for left_idx, right_idx in self.symmetric_pairs:
            # Compute predicted asymmetry
            pred_diff = torch.abs(
                predictions[..., left_idx] - predictions[..., right_idx]
            )
            # Compute target asymmetry
            target_diff = torch.abs(
                targets[..., left_idx] - targets[..., right_idx]
            )
            # Penalize mismatch
            loss += F.mse_loss(pred_diff, target_diff)

        return loss / len(self.symmetric_pairs)

    def temporal_smoothing_loss(self, predictions: torch.Tensor) -> torch.Tensor:
        """
        Temporal smoothing loss to prevent jitter.

        Args:
            predictions: (batch, seq_len, num_params)

        Returns:
            Loss value
        """
        if predictions.shape[1] < 2:
            return torch.tensor(0.0, device=predictions.device)

        # First-order differences
        velocity = predictions[:, 1:, :] - predictions[:, :-1, :]
        velocity_loss = torch.mean(velocity ** 2)

        # Second-order differences (acceleration)
        if predictions.shape[1] >= 3:
            acceleration = velocity[:, 1:, :] - velocity[:, :-1, :]
            acceleration_loss = torch.mean(acceleration ** 2)
            return velocity_loss + 0.5 * acceleration_loss
        else:
            return velocity_loss

    def tongue_specific_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Specialized loss for tongue parameters.

        Args:
            predictions: (batch, seq_len, num_params)
            targets: (batch, seq_len, num_params)

        Returns:
            Loss value
        """
        # Extract tongue parameters using mask
        tongue_pred = predictions * self.tongue_mask.unsqueeze(0).unsqueeze(0)
        tongue_target = targets * self.tongue_mask.unsqueeze(0).unsqueeze(0)

        # Compute MSE only on tongue parameters
        error = (tongue_pred - tongue_target) ** 2
        tongue_error = torch.sum(error) / (torch.sum(self.tongue_mask) + 1e-6)

        return tongue_error

    def gaze_accuracy_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Specialized loss for eye gaze parameters.

        Args:
            predictions: (batch, seq_len, num_params)
            targets: (batch, seq_len, num_params)

        Returns:
            Loss value
        """
        # Extract gaze parameters using mask
        gaze_pred = predictions * self.gaze_mask.unsqueeze(0).unsqueeze(0)
        gaze_target = targets * self.gaze_mask.unsqueeze(0).unsqueeze(0)

        # Compute MSE only on gaze parameters
        error = (gaze_pred - gaze_target) ** 2
        gaze_error = torch.sum(error) / (torch.sum(self.gaze_mask) + 1e-6)

        return gaze_error

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        return_components: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined VRC loss.

        Args:
            predictions: (batch, seq_len, num_params)
            targets: (batch, seq_len, num_params)
            return_components: Whether to return individual loss components

        Returns:
            Dictionary with 'total' loss and optionally components
        """
        # Compute individual losses
        recon_loss = self.reconstruction_loss(predictions, targets)
        sym_loss = self.symmetry_loss(predictions, targets)
        smooth_loss = self.temporal_smoothing_loss(predictions)
        tongue_loss = self.tongue_specific_loss(predictions, targets)
        gaze_loss = self.gaze_accuracy_loss(predictions, targets)

        # Weighted combination
        total_loss = (
            self.reconstruction_weight * recon_loss +
            self.symmetry_weight * sym_loss +
            self.smoothing_weight * smooth_loss +
            self.tongue_weight * tongue_loss +
            self.gaze_weight * gaze_loss
        )

        result = {'total': total_loss}

        if return_components:
            result.update({
                'reconstruction': recon_loss,
                'symmetry': sym_loss,
                'smoothing': smooth_loss,
                'tongue': tongue_loss,
                'gaze': gaze_loss
            })

        return result


class TongueActivationLoss(nn.Module):
    """
    Binary cross-entropy loss for tongue activation detection.

    Used in conjunction with tongue detector branch.
    """

    def __init__(self, positive_weight: float = 2.0):
        super().__init__()
        self.positive_weight = positive_weight

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute tongue activation loss.

        Args:
            predictions: Predicted activation probabilities (batch, seq_len, 1)
            targets: Target activation labels (batch, seq_len, 1) - 0 or 1

        Returns:
            BCE loss
        """
        # Weighted BCE loss (emphasize positive samples)
        weights = torch.where(
            targets > 0.5,
            torch.ones_like(targets) * self.positive_weight,
            torch.ones_like(targets)
        )

        loss = F.binary_cross_entropy(predictions, targets, weight=weights)
        return loss


class MultiAngleConsistencyLoss(nn.Module):
    """
    Consistency loss for multi-angle training data.

    Ensures predictions from different camera angles result in
    similar blendshape values.
    """

    def __init__(self, consistency_weight: float = 0.5):
        super().__init__()
        self.consistency_weight = consistency_weight

    def forward(
        self,
        predictions_angle1: torch.Tensor,
        predictions_angle2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute consistency loss between two angle predictions.

        Args:
            predictions_angle1: Predictions from angle 1 (batch, seq_len, num_params)
            predictions_angle2: Predictions from angle 2 (batch, seq_len, num_params)

        Returns:
            Consistency loss
        """
        # L2 distance between predictions
        consistency_loss = F.mse_loss(predictions_angle1, predictions_angle2)

        return self.consistency_weight * consistency_loss


class IRISGuidedLoss(nn.Module):
    """
    Loss function that uses iris position to guide eye look predictions.

    Helps enforce physical plausibility of eye gaze.
    """

    def __init__(self, guidance_weight: float = 0.3):
        super().__init__()
        self.guidance_weight = guidance_weight

    def forward(
        self,
        eye_look_predictions: torch.Tensor,
        iris_positions: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute iris-guided loss.

        Args:
            eye_look_predictions: (batch, seq_len, 12) - Eye look parameters
            iris_positions: (batch, seq_len, 4) - [left_x, left_y, right_x, right_y]

        Returns:
            Guidance loss
        """
        # Extract left/right x/y components
        left_iris_x = iris_positions[..., 0]
        left_iris_y = iris_positions[..., 1]
        right_iris_x = iris_positions[..., 2]
        right_iris_y = iris_positions[..., 3]

        # Map iris position to expected eye look parameters
        # This is a simplified mapping - could be more sophisticated

        # Left eye look
        expected_left_out = torch.clamp(left_iris_x - 0.5, 0, 1)  # Iris left -> look out
        expected_left_in = torch.clamp(0.5 - left_iris_x, 0, 1)   # Iris right -> look in
        expected_left_up = torch.clamp(0.5 - left_iris_y, 0, 1)   # Iris up -> look up
        expected_left_down = torch.clamp(left_iris_y - 0.5, 0, 1) # Iris down -> look down

        # Right eye look
        expected_right_out = torch.clamp(0.5 - right_iris_x, 0, 1)
        expected_right_in = torch.clamp(right_iris_x - 0.5, 0, 1)
        expected_right_up = torch.clamp(0.5 - right_iris_y, 0, 1)
        expected_right_down = torch.clamp(right_iris_y - 0.5, 0, 1)

        # Extract corresponding predictions (assuming standard ordering)
        # EyeLookOutLeft, EyeLookOutRight, EyeLookInLeft, EyeLookInRight,
        # EyeLookUpLeft, EyeLookUpRight, EyeLookDownLeft, EyeLookDownRight

        pred_left_out = eye_look_predictions[..., 0]
        pred_left_in = eye_look_predictions[..., 2]
        pred_left_up = eye_look_predictions[..., 4]
        pred_left_down = eye_look_predictions[..., 6]

        pred_right_out = eye_look_predictions[..., 1]
        pred_right_in = eye_look_predictions[..., 3]
        pred_right_up = eye_look_predictions[..., 5]
        pred_right_down = eye_look_predictions[..., 7]

        # Compute guidance loss
        loss = (
            F.mse_loss(pred_left_out, expected_left_out) +
            F.mse_loss(pred_left_in, expected_left_in) +
            F.mse_loss(pred_left_up, expected_left_up) +
            F.mse_loss(pred_left_down, expected_left_down) +
            F.mse_loss(pred_right_out, expected_right_out) +
            F.mse_loss(pred_right_in, expected_right_in) +
            F.mse_loss(pred_right_up, expected_right_up) +
            F.mse_loss(pred_right_down, expected_right_down)
        ) / 8.0

        return self.guidance_weight * loss
