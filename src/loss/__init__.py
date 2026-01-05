"""
Custom Loss Functions Package
"""

from .custom_losses import (
    SymmetryLoss,
    TemporalSmoothingLoss,
    PhysicalConstraintLoss,
    PerceptualBlendshapeLoss,
    CombinedBlendshapeLoss,
    AdaptiveLossWeighting
)

from .vrc_losses import (
    VRCUnifiedExpressionLoss,
    TongueActivationLoss,
    MultiAngleConsistencyLoss,
    IRISGuidedLoss
)

__all__ = [
    # Base losses
    'SymmetryLoss',
    'TemporalSmoothingLoss',
    'PhysicalConstraintLoss',
    'PerceptualBlendshapeLoss',
    'CombinedBlendshapeLoss',
    'AdaptiveLossWeighting',

    # VRC losses
    'VRCUnifiedExpressionLoss',
    'TongueActivationLoss',
    'MultiAngleConsistencyLoss',
    'IRISGuidedLoss'
]
