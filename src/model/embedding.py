"""
Feature Embedding Layer for Landmark-to-Blendshape Transformer
Converts 3D facial landmarks into high-dimensional feature representations.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Optional


class LandmarkFeatureEmbedding(nn.Module):
    """
    Embeds facial landmarks into high-dimensional feature space.

    This layer computes relative distances between key facial points to achieve
    view-invariance and maps them to a high-dimensional representation.

    Args:
        num_landmarks: Number of facial landmarks (e.g., 468 for MediaPipe, 70 for OpenSeeFace)
        embed_dim: Dimension of the embedding space (default: 256)
        key_point_pairs: Optional list of landmark index pairs for distance computation
        include_raw_coords: Whether to include raw (x,y,z) coordinates
    """

    def __init__(
        self,
        num_landmarks: int = 468,
        embed_dim: int = 256,
        key_point_pairs: Optional[List[Tuple[int, int]]] = None,
        include_raw_coords: bool = True
    ):
        super().__init__()

        self.num_landmarks = num_landmarks
        self.embed_dim = embed_dim
        self.include_raw_coords = include_raw_coords

        # Define key facial feature pairs for distance calculation
        # These capture important facial features (eyes, mouth, nose, etc.)
        if key_point_pairs is None:
            self.key_point_pairs = self._get_default_pairs()
        else:
            self.key_point_pairs = key_point_pairs

        # Calculate input feature dimension
        num_distances = len(self.key_point_pairs)
        coord_dim = num_landmarks * 3 if include_raw_coords else 0
        input_dim = num_distances + coord_dim

        # Feature embedding network
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim)
        )

        # Positional encoding for temporal information
        self.register_buffer('pe_cache', None)

    def _get_default_pairs(self) -> List[Tuple[int, int]]:
        """
        Returns default landmark pairs for MediaPipe/OpenSeeFace landmarks.
        These pairs capture important facial features.
        """
        # Example pairs (adjust based on your landmark model)
        pairs = []

        # Eyes (assuming standard landmark indices)
        # Left eye width, height
        pairs.extend([(33, 133), (159, 145)])
        # Right eye width, height
        pairs.extend([(362, 263), (386, 374)])

        # Mouth
        # Mouth width, height, corners
        pairs.extend([
            (61, 291),   # Outer mouth width
            (13, 14),    # Upper to lower lip
            (78, 308),   # Mouth corners to center
        ])

        # Nose
        pairs.extend([
            (1, 4),      # Nose bridge
            (98, 327),   # Nose width
        ])

        # Face shape
        pairs.extend([
            (10, 152),   # Face height
            (234, 454),  # Face width
        ])

        # Eyebrows
        pairs.extend([
            (70, 63),    # Left eyebrow
            (300, 293),  # Right eyebrow
        ])

        return pairs

    def _compute_relative_distances(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Compute Euclidean distances between key landmark pairs.

        Args:
            landmarks: Shape (batch, num_landmarks, 3)

        Returns:
            distances: Shape (batch, num_pairs)
        """
        batch_size = landmarks.shape[0]
        num_pairs = len(self.key_point_pairs)
        distances = torch.zeros(batch_size, num_pairs, device=landmarks.device)

        for i, (idx1, idx2) in enumerate(self.key_point_pairs):
            if idx1 < self.num_landmarks and idx2 < self.num_landmarks:
                p1 = landmarks[:, idx1, :]  # (batch, 3)
                p2 = landmarks[:, idx2, :]  # (batch, 3)
                distances[:, i] = torch.norm(p2 - p1, dim=1)

        return distances

    def _get_positional_encoding(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Generate sinusoidal positional encoding for temporal sequences.

        Args:
            seq_len: Sequence length
            device: Device to create tensor on

        Returns:
            Positional encoding of shape (seq_len, embed_dim)
        """
        if self.pe_cache is not None and self.pe_cache.shape[0] >= seq_len:
            return self.pe_cache[:seq_len]

        position = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.embed_dim, 2, dtype=torch.float32, device=device) *
            -(np.log(10000.0) / self.embed_dim)
        )

        pe = torch.zeros(seq_len, self.embed_dim, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe_cache', pe)
        return pe

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the embedding layer.

        Args:
            landmarks: Shape (batch, seq_len, num_landmarks, 3)
                      3D coordinates of facial landmarks for each frame

        Returns:
            embeddings: Shape (batch, seq_len, embed_dim)
                       High-dimensional feature embeddings
        """
        batch_size, seq_len, num_landmarks, _ = landmarks.shape

        # Flatten to (batch * seq_len, num_landmarks, 3) for batch processing
        landmarks_flat = landmarks.view(-1, num_landmarks, 3)

        # Compute relative distances
        distances = self._compute_relative_distances(landmarks_flat)  # (batch*seq, num_pairs)

        # Optionally include raw coordinates
        if self.include_raw_coords:
            coords_flat = landmarks_flat.view(-1, num_landmarks * 3)  # (batch*seq, num_landmarks*3)
            features = torch.cat([distances, coords_flat], dim=1)
        else:
            features = distances

        # Embed features to high-dimensional space
        embeddings_flat = self.embedding(features)  # (batch*seq, embed_dim)

        # Reshape back to sequence
        embeddings = embeddings_flat.view(batch_size, seq_len, self.embed_dim)

        # Add positional encoding for temporal information
        pe = self._get_positional_encoding(seq_len, landmarks.device)
        embeddings = embeddings + pe.unsqueeze(0)

        return embeddings


class AdaptiveFeatureEmbedding(LandmarkFeatureEmbedding):
    """
    Advanced embedding layer with learned attention on landmark pairs.

    This variant learns which landmark pairs are most important for
    predicting blendshapes, providing better adaptability.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Learnable attention weights for landmark pairs
        num_pairs = len(self.key_point_pairs)
        self.pair_attention = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def _compute_relative_distances(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        Compute distances with learned attention weights.
        """
        distances = super()._compute_relative_distances(landmarks)

        # Apply learned attention to each distance
        batch_size, num_pairs = distances.shape
        distances_weighted = torch.zeros_like(distances)

        for i in range(num_pairs):
            dist = distances[:, i:i+1]  # (batch, 1)
            weight = self.pair_attention(dist)
            distances_weighted[:, i] = (dist * weight).squeeze(1)

        return distances_weighted
