"""
Complete Landmark-to-Blendshape Transformer Model
Integrates all components into a unified architecture.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple

from .embedding import LandmarkFeatureEmbedding, AdaptiveFeatureEmbedding
from .transformer import TemporalTransformerEncoder, CausalTransformerEncoder
from .stylization_head import StylizationHead, AdaptiveStylizationHead, SymmetryAwareHead


class LandmarkBlendshapeTransformer(nn.Module):
    """
    Full pipeline: Landmarks → Features → Transformer → Blendshapes

    This is the main model that combines:
    1. Feature embedding (view-invariant landmark encoding)
    2. Temporal transformer (learns correlations and temporal smoothing)
    3. Stylization head (predicts blendshape corrections with style control)

    Args:
        num_landmarks: Number of facial landmarks (468 for MediaPipe, 70 for OpenSeeFace)
        embed_dim: Embedding dimension (default: 256)
        num_transformer_layers: Number of transformer layers (default: 6)
        num_heads: Number of attention heads (default: 8)
        num_arkit_blendshapes: Number of ARKit blendshapes (default: 52)
        num_custom_blendshapes: Number of custom blendshapes (default: 20)
        dropout: Dropout rate (default: 0.1)
        bidirectional: Use bidirectional transformer for offline processing
        use_adaptive_features: Use adaptive feature embedding with attention
        use_adaptive_style: Use adaptive stylization head
        use_symmetry: Enforce left-right symmetry in predictions
    """

    def __init__(
        self,
        num_landmarks: int = 468,
        embed_dim: int = 256,
        num_transformer_layers: int = 6,
        num_heads: int = 8,
        num_arkit_blendshapes: int = 52,
        num_custom_blendshapes: int = 20,
        dropout: float = 0.1,
        bidirectional: bool = False,
        use_adaptive_features: bool = False,
        use_adaptive_style: bool = False,
        use_symmetry: bool = True
    ):
        super().__init__()

        self.num_landmarks = num_landmarks
        self.embed_dim = embed_dim
        self.bidirectional = bidirectional

        # 1. Feature Embedding Layer
        embedding_class = AdaptiveFeatureEmbedding if use_adaptive_features else LandmarkFeatureEmbedding
        self.feature_embedding = embedding_class(
            num_landmarks=num_landmarks,
            embed_dim=embed_dim,
            include_raw_coords=True
        )

        # 2. Temporal Transformer Encoder
        self.transformer = TemporalTransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_transformer_layers,
            dropout=dropout,
            bidirectional=bidirectional
        )

        # 3. Stylization Head
        if use_symmetry:
            head_class = SymmetryAwareHead
        elif use_adaptive_style:
            head_class = AdaptiveStylizationHead
        else:
            head_class = StylizationHead

        self.stylization_head = head_class(
            input_dim=embed_dim,
            num_arkit_blendshapes=num_arkit_blendshapes,
            num_custom_blendshapes=num_custom_blendshapes,
            dropout=dropout
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """
        Initialize model weights using Xavier/Kaiming initialization.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        landmarks: torch.Tensor,
        style_level: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the complete model.

        Args:
            landmarks: Input landmarks of shape (batch, seq_len, num_landmarks, 3)
            style_level: Optional style conditioning (batch,) with values 0-9
            return_attention: If True, returns attention weights from transformer
            return_features: If True, returns intermediate features

        Returns:
            Dictionary containing:
            - 'blendshapes': Predicted blendshape weights (batch, seq_len, total_blendshapes)
            - 'arkit': ARKit blendshapes (batch, seq_len, 52)
            - 'custom': Custom blendshapes (batch, seq_len, num_custom)
            - 'attention': (optional) Attention weights
            - 'features': (optional) Intermediate features
        """
        # 1. Embed landmarks into high-dimensional features
        features = self.feature_embedding(landmarks)  # (batch, seq_len, embed_dim)

        # 2. Process through transformer
        if return_attention:
            transformed, attention_weights = self.transformer(
                features, return_attention=True
            )
        else:
            transformed = self.transformer(features)

        # 3. Predict blendshapes
        predictions = self.stylization_head(
            transformed,
            style_level=style_level,
            return_residuals=False
        )

        # Add optional returns
        if return_attention:
            predictions['attention'] = attention_weights

        if return_features:
            predictions['features'] = transformed

        return predictions

    def predict(
        self,
        landmarks: torch.Tensor,
        style_level: Optional[int] = None,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Simplified prediction interface for inference.

        Args:
            landmarks: Input landmarks of shape (batch, seq_len, num_landmarks, 3)
            style_level: Style level (0-9) for all samples in batch
            device: Device to run inference on

        Returns:
            Blendshape predictions of shape (batch, seq_len, total_blendshapes)
        """
        self.eval()

        if device is None:
            device = next(self.parameters()).device

        landmarks = landmarks.to(device)

        if style_level is not None:
            batch_size = landmarks.shape[0]
            style_tensor = torch.full((batch_size,), style_level, dtype=torch.long, device=device)
        else:
            style_tensor = None

        with torch.no_grad():
            result = self.forward(landmarks, style_level=style_tensor)

        return result['blendshapes']

    def get_num_parameters(self) -> int:
        """
        Returns the total number of trainable parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_size_mb(self) -> float:
        """
        Returns approximate model size in megabytes.
        """
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        total_size = param_size + buffer_size
        return total_size / (1024 ** 2)


class StreamingLandmarkBlendshapeTransformer(LandmarkBlendshapeTransformer):
    """
    Streaming variant for real-time applications.

    Uses causal masking and maintains a sliding window of past frames
    for efficient real-time inference.
    """

    def __init__(self, window_size: int = 15, *args, **kwargs):
        # Force bidirectional=False for streaming
        kwargs['bidirectional'] = False
        super().__init__(*args, **kwargs)

        self.window_size = window_size

        # Replace transformer with causal version
        self.transformer = CausalTransformerEncoder(
            embed_dim=self.embed_dim,
            num_heads=kwargs.get('num_heads', 8),
            num_layers=kwargs.get('num_transformer_layers', 6),
            dropout=kwargs.get('dropout', 0.1)
        )

        # Buffer for maintaining context
        self.register_buffer('context_buffer', None)

    def update_streaming(
        self,
        new_landmarks: torch.Tensor,
        style_level: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Process new frame(s) in streaming mode.

        Args:
            new_landmarks: New landmarks of shape (batch, num_new_frames, num_landmarks, 3)
            style_level: Optional style conditioning

        Returns:
            Blendshape predictions for new frames only
        """
        batch_size = new_landmarks.shape[0]
        num_new_frames = new_landmarks.shape[1]

        # Initialize or update context buffer
        if self.context_buffer is None or self.context_buffer.shape[0] != batch_size:
            # Initialize with zeros
            self.context_buffer = torch.zeros(
                batch_size, self.window_size, self.num_landmarks, 3,
                device=new_landmarks.device
            )

        # Concatenate with context
        combined = torch.cat([self.context_buffer, new_landmarks], dim=1)

        # Keep only last window_size frames
        combined = combined[:, -self.window_size:, :, :]

        # Update context buffer
        self.context_buffer = combined.clone()

        # Run inference
        with torch.no_grad():
            result = self.forward(combined, style_level)

        # Return only predictions for new frames
        return result['blendshapes'][:, -num_new_frames:, :]

    def reset_context(self):
        """
        Reset the context buffer (e.g., when switching to a new video/stream).
        """
        self.context_buffer = None


def create_model(config: Dict) -> LandmarkBlendshapeTransformer:
    """
    Factory function to create model from configuration dictionary.

    Args:
        config: Configuration dictionary with model parameters

    Returns:
        Instantiated model
    """
    model_type = config.get('model_type', 'standard')

    if model_type == 'streaming':
        model = StreamingLandmarkBlendshapeTransformer(
            num_landmarks=config.get('num_landmarks', 468),
            embed_dim=config.get('embed_dim', 256),
            num_transformer_layers=config.get('num_transformer_layers', 6),
            num_heads=config.get('num_heads', 8),
            num_arkit_blendshapes=config.get('num_arkit_blendshapes', 52),
            num_custom_blendshapes=config.get('num_custom_blendshapes', 20),
            dropout=config.get('dropout', 0.1),
            use_adaptive_features=config.get('use_adaptive_features', False),
            use_adaptive_style=config.get('use_adaptive_style', False),
            use_symmetry=config.get('use_symmetry', True),
            window_size=config.get('window_size', 15)
        )
    else:
        model = LandmarkBlendshapeTransformer(
            num_landmarks=config.get('num_landmarks', 468),
            embed_dim=config.get('embed_dim', 256),
            num_transformer_layers=config.get('num_transformer_layers', 6),
            num_heads=config.get('num_heads', 8),
            num_arkit_blendshapes=config.get('num_arkit_blendshapes', 52),
            num_custom_blendshapes=config.get('num_custom_blendshapes', 20),
            dropout=config.get('dropout', 0.1),
            bidirectional=config.get('bidirectional', False),
            use_adaptive_features=config.get('use_adaptive_features', False),
            use_adaptive_style=config.get('use_adaptive_style', False),
            use_symmetry=config.get('use_symmetry', True)
        )

    return model
