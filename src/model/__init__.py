"""
Landmark-to-Blendshape Transformer Model Package
"""

from .embedding import LandmarkFeatureEmbedding, AdaptiveFeatureEmbedding
from .transformer import TemporalTransformerEncoder, CausalTransformerEncoder
from .stylization_head import StylizationHead, AdaptiveStylizationHead, SymmetryAwareHead
from .full_model import (
    LandmarkBlendshapeTransformer,
    StreamingLandmarkBlendshapeTransformer,
    create_model
)

# VRC-specific imports
from .vrc_unified_expressions import (
    UNIFIED_EXPRESSIONS,
    NUM_UNIFIED_EXPRESSIONS,
    get_ue_parameter_index,
    convert_arkit_to_ue
)
from .advanced_features import (
    EnhancedLandmarkFeatures,
    TongueDetector,
    IrisTracker,
    EyeTremorDetector,
    MouthContourAnalyzer
)
from .vrc_transformer import VRCTransformer, create_vrc_model

__all__ = [
    # Base components
    'LandmarkFeatureEmbedding',
    'AdaptiveFeatureEmbedding',
    'TemporalTransformerEncoder',
    'CausalTransformerEncoder',
    'StylizationHead',
    'AdaptiveStylizationHead',
    'SymmetryAwareHead',
    'LandmarkBlendshapeTransformer',
    'StreamingLandmarkBlendshapeTransformer',
    'create_model',

    # VRC components
    'UNIFIED_EXPRESSIONS',
    'NUM_UNIFIED_EXPRESSIONS',
    'get_ue_parameter_index',
    'convert_arkit_to_ue',
    'EnhancedLandmarkFeatures',
    'TongueDetector',
    'IrisTracker',
    'EyeTremorDetector',
    'MouthContourAnalyzer',
    'VRCTransformer',
    'create_vrc_model'
]
