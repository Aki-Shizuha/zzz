"""
VRC-Specific Transformer for Unified Expressions.

This model is optimized for VRChat avatar control with:
- Unified Expressions (142 parameters)
- Tongue detection and control
- Iris tracking for accurate gaze
- Eye tremor detection
- Multi-angle view robustness
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple

from .embedding import LandmarkFeatureEmbedding
from .transformer import TemporalTransformerEncoder
from .advanced_features import (
    EnhancedLandmarkFeatures,
    TongueDetector,
    IrisTracker,
    EyeTremorDetector,
    MouthContourAnalyzer
)
from .vrc_unified_expressions import (
    NUM_UNIFIED_EXPRESSIONS,
    get_tongue_parameter_indices,
    get_eye_look_parameter_indices,
    get_ue_importance_weights_tensor
)


class VRCTransformer(nn.Module):
    """
    Complete VRC-specific transformer model.

    Architecture:
    1. Enhanced feature extraction (landmarks + advanced features)
    2. Temporal transformer encoder
    3. Multiple specialized heads:
       - Main UE prediction head
       - Tongue detector head
       - Iris tracker head
       - Eye tremor detector head
    4. Feature fusion and output
    """

    def __init__(
        self,
        num_landmarks: int = 468,
        embed_dim: int = 320,  # Larger for VRC complexity
        num_transformer_layers: int = 8,  # More layers for VRC
        num_heads: int = 10,
        seq_len: int = 20,  # Longer sequences for VRC
        dropout: float = 0.15,
        bidirectional: bool = False,
        use_tongue_detector: bool = True,
        use_iris_tracker: bool = True,
        use_tremor_detector: bool = True
    ):
        super().__init__()

        self.num_landmarks = num_landmarks
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.use_tongue_detector = use_tongue_detector
        self.use_iris_tracker = use_iris_tracker
        self.use_tremor_detector = use_tremor_detector

        # 1. Enhanced feature extraction
        self.enhanced_features = EnhancedLandmarkFeatures(
            num_landmarks=num_landmarks,
            include_color_features=True
        )

        # 2. Base embedding layer
        self.base_embedding = LandmarkFeatureEmbedding(
            num_landmarks=num_landmarks,
            embed_dim=embed_dim,
            include_raw_coords=True
        )

        # Additional feature projection
        # eye_offset(4) + mouth_ratio(2) + iris_pos(4) + mouth_color(3) = 13
        self.feature_projection = nn.Linear(13, embed_dim // 4)

        # Combined embedding fusion
        self.embedding_fusion = nn.Sequential(
            nn.Linear(embed_dim + embed_dim // 4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )

        # 3. Temporal transformer encoder
        self.transformer = TemporalTransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_transformer_layers,
            dropout=dropout,
            bidirectional=bidirectional
        )

        # 4. Specialized heads

        # Main UE prediction head
        self.ue_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, NUM_UNIFIED_EXPRESSIONS)
        )

        # Tongue detector
        if use_tongue_detector:
            self.tongue_detector = TongueDetector(
                input_dim=embed_dim,
                hidden_dim=128
            )

        # Iris tracker
        if use_iris_tracker:
            self.iris_tracker = IrisTracker(
                input_dim=4,
                hidden_dim=64
            )

        # Eye tremor detector
        if use_tremor_detector:
            self.tremor_detector = EyeTremorDetector(
                seq_len=seq_len,
                feature_dim=4
            )

        # Feature importance weights (for weighted fusion)
        importance_weights = torch.from_numpy(
            get_ue_importance_weights_tensor()
        ).float()
        self.register_buffer('importance_weights', importance_weights)

        # Tongue and eye look indices
        self.tongue_indices = torch.LongTensor(get_tongue_parameter_indices())
        self.eye_look_indices = torch.LongTensor(get_eye_look_parameter_indices())

    def _fuse_predictions(
        self,
        main_pred: torch.Tensor,
        tongue_pred: Optional[torch.Tensor] = None,
        eye_look_pred: Optional[torch.Tensor] = None,
        tongue_activation: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Fuse predictions from different heads.

        Args:
            main_pred: Main UE predictions (batch, seq_len, num_ue)
            tongue_pred: Tongue parameters (batch, seq_len, 18)
            eye_look_pred: Eye look parameters (batch, seq_len, 12)
            tongue_activation: Tongue activation probability (batch, seq_len, 1)

        Returns:
            Fused predictions (batch, seq_len, num_ue)
        """
        fused = main_pred.clone()

        # Fuse tongue predictions
        if tongue_pred is not None and len(self.tongue_indices) > 0:
            # Weight by activation probability
            if tongue_activation is not None:
                tongue_pred = tongue_pred * tongue_activation

            # Only update tongue indices
            for i, idx in enumerate(self.tongue_indices):
                if i < tongue_pred.shape[-1]:
                    # Weighted combination
                    alpha = 0.7  # Weight for specialized head
                    fused[..., idx] = (
                        alpha * tongue_pred[..., i] +
                        (1 - alpha) * fused[..., idx]
                    )

        # Fuse eye look predictions
        if eye_look_pred is not None and len(self.eye_look_indices) > 0:
            for i, idx in enumerate(self.eye_look_indices):
                if i < eye_look_pred.shape[-1]:
                    alpha = 0.8  # Higher weight for iris tracker
                    fused[..., idx] = (
                        alpha * eye_look_pred[..., i] +
                        (1 - alpha) * fused[..., idx]
                    )

        return fused

    def forward(
        self,
        landmarks: torch.Tensor,
        color_features: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        return_auxiliary: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through VRC transformer.

        Args:
            landmarks: (batch, seq_len, num_landmarks, 3)
            color_features: Optional (batch, seq_len, num_landmarks, 3) RGB values
            return_attention: Whether to return attention weights
            return_auxiliary: Whether to return auxiliary outputs

        Returns:
            Dictionary containing:
            - 'unified_expressions': Main output (batch, seq_len, 142)
            - 'tongue_activation': (optional) Tongue visibility
            - 'attention': (optional) Attention weights
            - 'features': (optional) Intermediate features
        """
        batch_size, seq_len, num_landmarks, _ = landmarks.shape

        # Process each frame
        enhanced_feature_list = []
        base_embedding_list = []

        for t in range(seq_len):
            frame_landmarks = landmarks[:, t, :, :]  # (batch, num_landmarks, 3)
            frame_colors = color_features[:, t, :, :] if color_features is not None else None

            # Extract enhanced features
            enhanced = self.enhanced_features(frame_landmarks, frame_colors)

            # Concatenate all enhanced features
            feature_vec = torch.cat([
                enhanced['eye_offset'],
                enhanced['mouth_ratio'],
                enhanced['iris_position'],
                enhanced.get('mouth_color', torch.zeros(batch_size, 3, device=landmarks.device))
            ], dim=1)  # (batch, 13)

            enhanced_feature_list.append(feature_vec)

        # Stack enhanced features
        enhanced_features_seq = torch.stack(enhanced_feature_list, dim=1)  # (batch, seq_len, 13)

        # Base embedding
        base_embeddings = self.base_embedding(landmarks)  # (batch, seq_len, embed_dim)

        # Project enhanced features
        projected_features = self.feature_projection(enhanced_features_seq)  # (batch, seq_len, embed_dim//4)

        # Fuse embeddings
        combined_embeddings = torch.cat([base_embeddings, projected_features], dim=-1)
        fused_embeddings = self.embedding_fusion(combined_embeddings)  # (batch, seq_len, embed_dim)

        # Transformer encoding
        if return_attention:
            encoded, attention = self.transformer(fused_embeddings, return_attention=True)
        else:
            encoded = self.transformer(fused_embeddings)

        # Main UE predictions
        main_predictions = self.ue_head(encoded)  # (batch, seq_len, num_ue)

        # Clamp to valid range
        main_predictions = torch.clamp(main_predictions, 0.0, 1.0)

        # Auxiliary predictions
        tongue_pred = None
        tongue_activation = None
        eye_look_pred = None
        tremor_pred = None

        if self.use_tongue_detector:
            # Get mouth color for each frame
            mouth_colors = enhanced_features_seq[..., -3:]  # Last 3 dims are color

            # Detect tongue for each frame
            tongue_outputs_list = []
            tongue_activation_list = []

            for t in range(seq_len):
                tongue_out = self.tongue_detector(
                    encoded[:, t, :],
                    mouth_colors[:, t, :]
                )
                tongue_outputs_list.append(tongue_out['tongue_params'])
                tongue_activation_list.append(tongue_out['tongue_activation'])

            tongue_pred = torch.stack(tongue_outputs_list, dim=1)  # (batch, seq_len, 18)
            tongue_activation = torch.stack(tongue_activation_list, dim=1)  # (batch, seq_len, 1)

            # Clamp tongue parameters
            tongue_pred = torch.clamp(tongue_pred, 0.0, 1.0)

        if self.use_iris_tracker:
            # Track iris for each frame
            iris_positions = enhanced_features_seq[..., 4:8]  # iris_position features

            eye_look_outputs = []
            for t in range(seq_len):
                eye_look_out = self.iris_tracker(iris_positions[:, t, :])
                eye_look_outputs.append(eye_look_out)

            eye_look_pred = torch.stack(eye_look_outputs, dim=1)  # (batch, seq_len, 12)
            eye_look_pred = torch.clamp(eye_look_pred, 0.0, 1.0)

        if self.use_tremor_detector:
            # Detect tremors from eye offset sequence
            eye_offsets = enhanced_features_seq[..., :4]  # eye_offset features
            tremor_pred = self.tremor_detector(eye_offsets)

        # Fuse all predictions
        final_predictions = self._fuse_predictions(
            main_predictions,
            tongue_pred,
            eye_look_pred,
            tongue_activation
        )

        # Prepare output
        result = {
            'unified_expressions': final_predictions
        }

        if return_auxiliary:
            result['tongue_params'] = tongue_pred
            result['tongue_activation'] = tongue_activation
            result['eye_look'] = eye_look_pred
            result['eye_tremor'] = tremor_pred
            result['features'] = encoded

        if return_attention:
            result['attention'] = attention

        return result

    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_size_mb(self) -> float:
        """Get approximate model size in MB."""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        return (param_size + buffer_size) / (1024 ** 2)


def create_vrc_model(config: Dict) -> VRCTransformer:
    """
    Factory function to create VRC model from config.

    Args:
        config: Configuration dictionary

    Returns:
        VRCTransformer model
    """
    model = VRCTransformer(
        num_landmarks=config.get('num_landmarks', 468),
        embed_dim=config.get('embed_dim', 320),
        num_transformer_layers=config.get('num_transformer_layers', 8),
        num_heads=config.get('num_heads', 10),
        seq_len=config.get('seq_len', 20),
        dropout=config.get('dropout', 0.15),
        bidirectional=config.get('bidirectional', False),
        use_tongue_detector=config.get('use_tongue_detector', True),
        use_iris_tracker=config.get('use_iris_tracker', True),
        use_tremor_detector=config.get('use_tremor_detector', True)
    )

    return model
