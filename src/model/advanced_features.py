"""
Advanced feature extractors for VRC-specific tracking.

This module includes:
- Enhanced landmark feature extraction
- Tongue detector
- Iris tracking
- Eye tremor detection
- Mouth contour analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Dict


class EnhancedLandmarkFeatures(nn.Module):
    """
    Extract enhanced features from facial landmarks for VRC.

    Extracts:
    - Relative distances (view-invariant)
    - Eye center offset
    - Mouth contour aspect ratio
    - Iris position
    - Mouth region color (for tongue detection)
    """

    def __init__(
        self,
        num_landmarks: int = 468,
        include_color_features: bool = True
    ):
        super().__init__()

        self.num_landmarks = num_landmarks
        self.include_color_features = include_color_features

        # MediaPipe landmark indices (for 468-point model)
        if num_landmarks == 468:
            self.left_eye_indices = [33, 133, 160, 159, 158, 157, 173]
            self.right_eye_indices = [362, 263, 385, 386, 387, 388, 398]
            self.left_iris_indices = [468, 469, 470, 471, 472]  # Left iris center
            self.right_iris_indices = [473, 474, 475, 476, 477]  # Right iris center
            self.mouth_outer_indices = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
            self.mouth_inner_indices = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
            self.tongue_region_indices = list(range(13, 15)) + list(range(312, 315))
        else:
            # Default to simple indices for other models
            self.left_eye_indices = list(range(10))
            self.right_eye_indices = list(range(10, 20))
            self.mouth_outer_indices = list(range(40, 50))
            self.mouth_inner_indices = list(range(50, 60))

    def _compute_eye_center_offset(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Compute eye center offset from neutral position.

        Args:
            landmarks: (batch, num_landmarks, 3)

        Returns:
            Eye center offsets (batch, 4) - [left_x, left_y, right_x, right_y]
        """
        batch_size = landmarks.shape[0]
        device = landmarks.device

        # Get eye landmarks
        left_eye = landmarks[:, self.left_eye_indices, :]  # (batch, num_pts, 3)
        right_eye = landmarks[:, self.right_eye_indices, :]

        # Compute eye centers
        left_center = torch.mean(left_eye, dim=1)  # (batch, 3)
        right_center = torch.mean(right_eye, dim=1)

        # Get eye corners for normalization
        if len(self.left_eye_indices) > 0:
            left_inner = landmarks[:, self.left_eye_indices[0], :]
            left_outer = landmarks[:, self.left_eye_indices[-1], :]
            right_inner = landmarks[:, self.right_eye_indices[0], :]
            right_outer = landmarks[:, self.right_eye_indices[-1], :]

            # Normalize by eye width
            left_width = torch.norm(left_outer - left_inner, dim=1, keepdim=True) + 1e-6
            right_width = torch.norm(right_outer - right_inner, dim=1, keepdim=True) + 1e-6

            # Compute offset from center
            left_offset = (left_center[:, :2] - left_inner[:, :2]) / left_width
            right_offset = (right_center[:, :2] - right_inner[:, :2]) / right_width

            offsets = torch.cat([left_offset, right_offset], dim=1)  # (batch, 4)
        else:
            offsets = torch.zeros(batch_size, 4, device=device)

        return offsets

    def _compute_mouth_contour_ratio(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Compute mouth width-to-height ratio.

        Args:
            landmarks: (batch, num_landmarks, 3)

        Returns:
            Mouth aspect ratios (batch, 2) - [width/height, openness]
        """
        batch_size = landmarks.shape[0]
        device = landmarks.device

        if len(self.mouth_outer_indices) == 0:
            return torch.zeros(batch_size, 2, device=device)

        # Get mouth landmarks
        mouth_pts = landmarks[:, self.mouth_outer_indices, :]  # (batch, num_pts, 3)

        # Compute width (left to right)
        mouth_left = mouth_pts[:, 0, :]
        mouth_right = mouth_pts[:, -1, :]
        width = torch.norm(mouth_right - mouth_left, dim=1)  # (batch,)

        # Compute height (top to bottom)
        mouth_top = torch.min(mouth_pts[:, :, 1], dim=1)[0]
        mouth_bottom = torch.max(mouth_pts[:, :, 1], dim=1)[0]
        height = torch.abs(mouth_bottom - mouth_top) + 1e-6

        # Compute aspect ratio
        aspect_ratio = width / height

        # Compute openness (inner vs outer)
        if len(self.mouth_inner_indices) > 0:
            inner_pts = landmarks[:, self.mouth_inner_indices, :]
            inner_height = torch.abs(
                torch.max(inner_pts[:, :, 1], dim=1)[0] -
                torch.min(inner_pts[:, :, 1], dim=1)[0]
            )
            openness = inner_height / (height + 1e-6)
        else:
            openness = torch.zeros_like(aspect_ratio)

        return torch.stack([aspect_ratio, openness], dim=1)  # (batch, 2)

    def _compute_iris_position(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Compute iris position relative to eye corners.

        Args:
            landmarks: (batch, num_landmarks, 3)

        Returns:
            Iris positions (batch, 4) - [left_x, left_y, right_x, right_y]
        """
        batch_size = landmarks.shape[0]
        device = landmarks.device

        # Check if iris landmarks are available
        if (hasattr(self, 'left_iris_indices') and
            len(self.left_iris_indices) > 0 and
            self.left_iris_indices[0] < landmarks.shape[1]):

            # Get iris centers
            left_iris = landmarks[:, self.left_iris_indices[0], :]  # (batch, 3)
            right_iris = landmarks[:, self.right_iris_indices[0], :]

            # Get eye bounding box
            left_eye = landmarks[:, self.left_eye_indices, :]
            right_eye = landmarks[:, self.right_eye_indices, :]

            # Normalize iris position
            left_eye_min = torch.min(left_eye, dim=1)[0]
            left_eye_max = torch.max(left_eye, dim=1)[0]
            right_eye_min = torch.min(right_eye, dim=1)[0]
            right_eye_max = torch.max(right_eye, dim=1)[0]

            # Compute relative position (0-1)
            left_pos = (left_iris[:, :2] - left_eye_min[:, :2]) / (
                left_eye_max[:, :2] - left_eye_min[:, :2] + 1e-6
            )
            right_pos = (right_iris[:, :2] - right_eye_min[:, :2]) / (
                right_eye_max[:, :2] - right_eye_min[:, :2] + 1e-6
            )

            iris_pos = torch.cat([left_pos, right_pos], dim=1)  # (batch, 4)
        else:
            iris_pos = torch.zeros(batch_size, 4, device=device)

        return iris_pos

    def forward(
        self,
        landmarks: torch.Tensor,
        color_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Extract all enhanced features.

        Args:
            landmarks: (batch, num_landmarks, 3)
            color_features: Optional (batch, num_landmarks, 3) RGB colors

        Returns:
            Dictionary of feature tensors
        """
        # Basic features
        eye_offset = self._compute_eye_center_offset(landmarks)
        mouth_ratio = self._compute_mouth_contour_ratio(landmarks)
        iris_pos = self._compute_iris_position(landmarks)

        features = {
            'eye_offset': eye_offset,           # (batch, 4)
            'mouth_ratio': mouth_ratio,         # (batch, 2)
            'iris_position': iris_pos,          # (batch, 4)
        }

        # Color features (for tongue detection)
        if color_features is not None and self.include_color_features:
            # Extract mouth region color
            mouth_colors = color_features[:, self.mouth_inner_indices, :]
            avg_color = torch.mean(mouth_colors, dim=1)  # (batch, 3)
            features['mouth_color'] = avg_color

        return features


class TongueDetector(nn.Module):
    """
    Dedicated tongue detection network.

    Detects presence and position of tongue in mouth region.
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 128
    ):
        super().__init__()

        # Detection network
        self.detector = nn.Sequential(
            nn.Linear(input_dim + 3, hidden_dim),  # +3 for color
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 19)  # 18 tongue parameters + 1 activation signal
        )

        # Tongue activation classifier
        self.activation_head = nn.Linear(hidden_dim // 2, 1)

    def forward(
        self,
        features: torch.Tensor,
        mouth_color: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Detect tongue and predict tongue parameters.

        Args:
            features: Main feature embedding (batch, input_dim)
            mouth_color: Optional mouth region color (batch, 3)

        Returns:
            Dictionary with:
            - 'tongue_params': Tongue parameter predictions (batch, 18)
            - 'tongue_activation': Probability of tongue being visible (batch, 1)
        """
        # Combine features
        if mouth_color is not None:
            combined = torch.cat([features, mouth_color], dim=1)
        else:
            # Use zeros if color not available
            combined = torch.cat([
                features,
                torch.zeros(features.shape[0], 3, device=features.device)
            ], dim=1)

        # Detect tongue
        tongue_features = self.detector[:-1](combined)  # Get intermediate features
        tongue_params = self.detector[-1](tongue_features)

        # Predict activation (sigmoid for probability)
        activation = torch.sigmoid(self.activation_head(tongue_features))

        return {
            'tongue_params': tongue_params,
            'tongue_activation': activation
        }


class IrisTracker(nn.Module):
    """
    Dedicated iris tracking network for accurate eye gaze.

    Predicts eye look parameters from iris position.
    """

    def __init__(
        self,
        input_dim: int = 4,  # [left_x, left_y, right_x, right_y]
        hidden_dim: int = 64
    ):
        super().__init__()

        self.tracker = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 12)  # 12 eye look parameters
        )

    def forward(self, iris_position: torch.Tensor) -> torch.Tensor:
        """
        Predict eye look parameters from iris position.

        Args:
            iris_position: (batch, 4) - [left_x, left_y, right_x, right_y]

        Returns:
            Eye look parameters (batch, 12)
        """
        return self.tracker(iris_position)


class EyeTremorDetector(nn.Module):
    """
    Detect eye tremors and micro-movements.

    Useful for R18 expressions like "lost focus" or "rolled eyes".
    """

    def __init__(
        self,
        seq_len: int = 15,
        feature_dim: int = 4
    ):
        super().__init__()

        self.seq_len = seq_len

        # Temporal convolutional network
        self.conv1 = nn.Conv1d(feature_dim, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64, 32, kernel_size=3, padding=1)

        # Output layer
        self.fc = nn.Linear(32 * seq_len, 4)  # 4 tremor parameters

    def forward(self, eye_offset_sequence: torch.Tensor) -> torch.Tensor:
        """
        Detect tremors from eye position sequence.

        Args:
            eye_offset_sequence: (batch, seq_len, 4)

        Returns:
            Tremor parameters (batch, 4)
        """
        # Reshape for conv1d: (batch, feature_dim, seq_len)
        x = eye_offset_sequence.permute(0, 2, 1)

        # Convolutional layers
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten and predict
        x = x.reshape(x.shape[0], -1)
        tremor_params = self.fc(x)

        return tremor_params


class MouthContourAnalyzer(nn.Module):
    """
    Analyze mouth contour for detailed mouth shape prediction.

    Extracts features for:
    - Pucker vs funnel
    - Smile asymmetry
    - Lip compression
    """

    def __init__(
        self,
        num_mouth_landmarks: int = 20,
        output_dim: int = 32
    ):
        super().__init__()

        self.num_mouth_landmarks = num_mouth_landmarks

        # Pointwise feature extraction
        self.point_encoder = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 32)
        )

        # Aggregate features
        self.aggregator = nn.Sequential(
            nn.Linear(32 * num_mouth_landmarks, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, output_dim)
        )

    def forward(self, mouth_landmarks: torch.Tensor) -> torch.Tensor:
        """
        Analyze mouth contour.

        Args:
            mouth_landmarks: (batch, num_mouth_landmarks, 3)

        Returns:
            Mouth contour features (batch, output_dim)
        """
        batch_size = mouth_landmarks.shape[0]

        # Encode each point
        point_features = self.point_encoder(mouth_landmarks.reshape(-1, 3))
        point_features = point_features.reshape(batch_size, -1)

        # Aggregate
        contour_features = self.aggregator(point_features)

        return contour_features
