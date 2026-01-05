"""
Stylization Head with Residual Blocks for R18/Exaggerated Expressions
Outputs blendshape corrections with style-specific adjustments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class StylizationHead(nn.Module):
    """
    Residual-based output head for blendshape prediction with stylization support.

    This module predicts corrections to base blendshapes rather than absolute values,
    allowing for better handling of exaggerated expressions (R18, anime-style).

    Features:
    - Residual blocks inspired by ResNet
    - Style conditioning for different expression intensities
    - Separate outputs for standard ARKit (52) and custom blendshapes
    - Built-in clamping and normalization

    Args:
        input_dim: Dimension of input features from transformer (e.g., 256)
        num_arkit_blendshapes: Number of standard ARKit blendshapes (default: 52)
        num_custom_blendshapes: Number of custom blendshapes for R18/special effects
        style_dim: Dimension of style conditioning vector (default: 16)
        num_residual_blocks: Number of residual blocks (default: 4)
        dropout: Dropout rate (default: 0.1)
    """

    def __init__(
        self,
        input_dim: int = 256,
        num_arkit_blendshapes: int = 52,
        num_custom_blendshapes: int = 20,
        style_dim: int = 16,
        num_residual_blocks: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_arkit_blendshapes = num_arkit_blendshapes
        self.num_custom_blendshapes = num_custom_blendshapes
        self.total_blendshapes = num_arkit_blendshapes + num_custom_blendshapes

        # Style embedding (for controlling exaggeration level)
        self.style_embedding = nn.Embedding(10, style_dim)  # 10 style levels
        self.style_proj = nn.Linear(style_dim, input_dim)

        # Residual processing blocks
        hidden_dim = input_dim
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout)
            for _ in range(num_residual_blocks)
        ])

        # Separate prediction heads for ARKit and custom blendshapes
        self.arkit_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_arkit_blendshapes)
        )

        self.custom_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_custom_blendshapes)
        )

        # Base blendshape values (learned neutral expression)
        self.register_buffer(
            'base_blendshapes',
            torch.zeros(self.total_blendshapes)
        )

    def forward(
        self,
        x: torch.Tensor,
        style_level: Optional[torch.Tensor] = None,
        return_residuals: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass to predict blendshape weights.

        Args:
            x: Input features from transformer of shape (batch, seq_len, input_dim)
            style_level: Optional style conditioning of shape (batch,) with values 0-9
                        Higher values = more exaggerated expressions
            return_residuals: If True, returns residual corrections separately

        Returns:
            Dictionary containing:
            - 'blendshapes': Full blendshape weights (batch, seq_len, total_blendshapes)
            - 'arkit': ARKit blendshapes only (batch, seq_len, 52)
            - 'custom': Custom blendshapes only (batch, seq_len, num_custom)
            - 'residuals': (optional) Residual corrections
        """
        batch_size, seq_len, _ = x.shape

        # Apply style conditioning if provided
        if style_level is not None:
            style_embed = self.style_embedding(style_level)  # (batch, style_dim)
            style_feat = self.style_proj(style_embed)  # (batch, input_dim)
            # Broadcast and add to all frames
            x = x + style_feat.unsqueeze(1)

        # Process through residual blocks
        for block in self.residual_blocks:
            x = block(x)

        # Predict residual corrections for ARKit and custom blendshapes
        arkit_residuals = self.arkit_head(x)  # (batch, seq_len, 52)
        custom_residuals = self.custom_head(x)  # (batch, seq_len, num_custom)

        # Combine residuals
        residuals = torch.cat([arkit_residuals, custom_residuals], dim=-1)

        # Add to base blendshapes (learned neutral expression)
        base = self.base_blendshapes.unsqueeze(0).unsqueeze(0)
        blendshapes = base + residuals

        # Clamp to valid range [0, 1] for most blendshapes
        # Some custom blendshapes might need different ranges
        blendshapes_clamped = torch.clamp(blendshapes, 0.0, 1.0)

        result = {
            'blendshapes': blendshapes_clamped,
            'arkit': blendshapes_clamped[..., :self.num_arkit_blendshapes],
            'custom': blendshapes_clamped[..., self.num_arkit_blendshapes:],
        }

        if return_residuals:
            result['residuals'] = residuals

        return result


class ResidualBlock(nn.Module):
    """
    Residual block with pre-activation and layer normalization.

    Inspired by ResNet, this allows gradients to flow smoothly and
    enables the model to learn identity mappings when needed.
    """

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim * 2)
        self.activation = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim * 2)
        self.linear2 = nn.Linear(dim * 2, dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with skip connection.
        """
        identity = x

        # First sublayer
        out = self.norm1(x)
        out = self.linear1(out)
        out = self.activation(out)
        out = self.dropout1(out)

        # Second sublayer
        out = self.norm2(out)
        out = self.linear2(out)
        out = self.dropout2(out)

        # Skip connection
        out = out + identity

        return out


class AdaptiveStylizationHead(StylizationHead):
    """
    Advanced stylization head with learned style-specific transformations.

    This variant learns separate transformation matrices for different style levels,
    providing finer control over expression exaggeration.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Style-specific transformation matrices
        num_styles = 10
        self.style_transforms = nn.ModuleList([
            nn.Linear(self.input_dim, self.input_dim, bias=False)
            for _ in range(num_styles)
        ])

        # Style interpolation network
        self.style_interpolator = nn.Sequential(
            nn.Linear(self.input_dim, num_styles),
            nn.Softmax(dim=-1)
        )

    def forward(
        self,
        x: torch.Tensor,
        style_level: Optional[torch.Tensor] = None,
        return_residuals: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with adaptive style transformation.
        """
        batch_size, seq_len, _ = x.shape

        if style_level is not None:
            # Get style interpolation weights
            style_weights = F.one_hot(style_level, num_classes=10).float()  # (batch, 10)

            # Apply weighted combination of style transformations
            transformed = torch.zeros_like(x)
            for i, transform in enumerate(self.style_transforms):
                weight = style_weights[:, i].unsqueeze(1).unsqueeze(2)  # (batch, 1, 1)
                transformed = transformed + weight * transform(x)

            x = transformed

        # Continue with standard stylization head processing
        return super().forward(x, None, return_residuals)


class SymmetryAwareHead(StylizationHead):
    """
    Stylization head with built-in left-right symmetry enforcement.

    Ensures that symmetric blendshapes (left/right eye, eyebrow, etc.)
    maintain coherent relationships unless explicitly asymmetric input.
    """

    def __init__(self, *args, symmetric_pairs=None, **kwargs):
        super().__init__(*args, **kwargs)

        # Define symmetric blendshape pairs (indices)
        # Example: [(left_eye_blink, right_eye_blink), ...]
        if symmetric_pairs is None:
            self.symmetric_pairs = self._get_default_symmetric_pairs()
        else:
            self.symmetric_pairs = symmetric_pairs

    def _get_default_symmetric_pairs(self):
        """
        Returns default ARKit symmetric blendshape pairs.
        """
        # ARKit blendshape indices (example)
        return [
            (0, 1),   # eyeBlinkLeft, eyeBlinkRight
            (2, 3),   # eyeLookDownLeft, eyeLookDownRight
            (4, 5),   # eyeLookInLeft, eyeLookInRight
            # Add more pairs as needed
        ]

    def _enforce_symmetry(self, blendshapes: torch.Tensor) -> torch.Tensor:
        """
        Soft symmetry enforcement on blendshape predictions.
        """
        for left_idx, right_idx in self.symmetric_pairs:
            if left_idx < blendshapes.shape[-1] and right_idx < blendshapes.shape[-1]:
                # Average the predictions for symmetric pairs
                avg = (blendshapes[..., left_idx] + blendshapes[..., right_idx]) / 2
                blendshapes[..., left_idx] = avg
                blendshapes[..., right_idx] = avg

        return blendshapes

    def forward(
        self,
        x: torch.Tensor,
        style_level: Optional[torch.Tensor] = None,
        return_residuals: bool = False,
        enforce_symmetry: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with optional symmetry enforcement.
        """
        result = super().forward(x, style_level, return_residuals)

        if enforce_symmetry:
            result['blendshapes'] = self._enforce_symmetry(result['blendshapes'])
            result['arkit'] = result['blendshapes'][..., :self.num_arkit_blendshapes]
            result['custom'] = result['blendshapes'][..., self.num_arkit_blendshapes:]

        return result
