"""
Unified Expressions (UE) Standard for VRChat

This module defines the Unified Expressions standard used in VRChat,
which extends ARKit with additional parameters for tongue control,
eye tremors, and more detailed mouth shapes.

Total parameters: 142 (vs ARKit's 52)
"""

from typing import List, Dict, Tuple
import numpy as np


# Unified Expressions parameter names
UNIFIED_EXPRESSIONS = [
    # Eye parameters (32 total)
    "EyeClosedLeft", "EyeClosedRight",
    "EyeSquintLeft", "EyeSquintRight",
    "EyeWideLeft", "EyeWideRight",
    "EyeDilationLeft", "EyeDilationRight",
    "EyeConstrictLeft", "EyeConstrictRight",

    # Eye Look (8 directions per eye)
    "EyeLookDownLeft", "EyeLookDownRight",
    "EyeLookInLeft", "EyeLookInRight",
    "EyeLookOutLeft", "EyeLookOutRight",
    "EyeLookUpLeft", "EyeLookUpRight",

    # Eye position (for VR tracking)
    "EyesClosedAmount",
    "EyesLookingUp",
    "EyesLookingDown",
    "EyesLookingLeft",
    "EyesLookingRight",

    # Eyelid control
    "LidTightenLeft", "LidTightenRight",

    # Brow parameters (10 total)
    "BrowInnerUpLeft", "BrowInnerUpRight",
    "BrowOuterUpLeft", "BrowOuterUpRight",
    "BrowLowererLeft", "BrowLowererRight",
    "BrowPinchLeft", "BrowPinchRight",
    "BrowDownLeft", "BrowDownRight",

    # Nose parameters (4 total)
    "NoseSneerLeft", "NoseSneerRight",
    "NasolabialFurrowLeft", "NasolabialFurrowRight",

    # Cheek parameters (4 total)
    "CheekSquintLeft", "CheekSquintRight",
    "CheekPuffSuckLeft", "CheekPuffSuckRight",

    # Jaw parameters (7 total)
    "JawOpen",
    "JawForward",
    "JawLeft", "JawRight",
    "JawClench",
    "JawMandibleRaise",
    "ChinRaiserBottom",

    # Mouth parameters (45 total)
    "MouthClosed",
    "MouthUpperUpLeft", "MouthUpperUpRight",
    "MouthLowerDownLeft", "MouthLowerDownRight",
    "MouthSmileLeft", "MouthSmileRight",
    "MouthSadLeft", "MouthSadRight",
    "MouthFrownLeft", "MouthFrownRight",
    "MouthDimpleLeft", "MouthDimpleRight",
    "MouthRaiserUpper",
    "MouthRaiserLower",
    "MouthCornerPullLeft", "MouthCornerPullRight",
    "MouthCornerSlantLeft", "MouthCornerSlantRight",
    "MouthStretchLeft", "MouthStretchRight",
    "MouthTightenLeft", "MouthTightenRight",
    "MouthFunnelUpper", "MouthFunnelLower",
    "MouthPuckerUpper", "MouthPuckerLower",
    "MouthPressLeft", "MouthPressRight",
    "MouthUpperLeft", "MouthUpperRight",
    "MouthLowerLeft", "MouthLowerRight",
    "MouthShrugUpper", "MouthShrugLower",
    "MouthRollUpper", "MouthRollLower",
    "MouthLipsBiteUpper", "MouthLipsBiteLower",
    "MouthLipSuckUpper", "MouthLipSuckLower",
    "MouthLipsToward",
    "MouthLipsPart",

    # Tongue parameters (18 total - THIS IS THE KEY FOR VRC!)
    "TongueOut",
    "TongueCurlUp",
    "TongueUp", "TongueDown",
    "TongueLeft", "TongueRight",
    "TongueRoll",
    "TongueBendDown",
    "TongueMorphUpLeft", "TongueMorphUpRight",
    "TongueMorphDownLeft", "TongueMorphDownRight",
    "TongueSquish",
    "TongueFlat",
    "TongueTwistLeft", "TongueTwistRight",
    "TongueLongStep1", "TongueLongStep2",

    # Soft Palate
    "SoftPalateClose",

    # Throat
    "ThroatSwallow",

    # Additional expressions for VRC
    "LipsToward",
    "LipsFunnel",
    "LipsPucker",
    "LipsSuckUpper", "LipsSuckLower",

    # Ears (for kemono/furry avatars)
    "EarUpLeft", "EarUpRight",

    # Whiskers (for furry avatars)
    "WhiskerLeft", "WhiskerRight",
]


# ARKit to UE mapping
ARKIT_TO_UE_MAPPING = {
    # ARKit -> Unified Expression
    "eyeBlinkLeft": "EyeClosedLeft",
    "eyeBlinkRight": "EyeClosedRight",
    "eyeSquintLeft": "EyeSquintLeft",
    "eyeSquintRight": "EyeSquintRight",
    "eyeWideLeft": "EyeWideLeft",
    "eyeWideRight": "EyeWideRight",
    "eyeLookDownLeft": "EyeLookDownLeft",
    "eyeLookDownRight": "EyeLookDownRight",
    "eyeLookInLeft": "EyeLookInLeft",
    "eyeLookInRight": "EyeLookInRight",
    "eyeLookOutLeft": "EyeLookOutLeft",
    "eyeLookOutRight": "EyeLookOutRight",
    "eyeLookUpLeft": "EyeLookUpLeft",
    "eyeLookUpRight": "EyeLookUpRight",
    "browInnerUp": "BrowInnerUpLeft",  # ARKit doesn't separate left/right
    "browDownLeft": "BrowDownLeft",
    "browDownRight": "BrowDownRight",
    "browOuterUpLeft": "BrowOuterUpLeft",
    "browOuterUpRight": "BrowOuterUpRight",
    "noseSneerLeft": "NoseSneerLeft",
    "noseSneerRight": "NoseSneerRight",
    "cheekSquintLeft": "CheekSquintLeft",
    "cheekSquintRight": "CheekSquintRight",
    "cheekPuff": "CheekPuffSuckLeft",  # Average to both sides
    "jawOpen": "JawOpen",
    "jawForward": "JawForward",
    "jawLeft": "JawLeft",
    "jawRight": "JawRight",
    "mouthClose": "MouthClosed",
    "mouthFunnel": "MouthFunnelUpper",
    "mouthPucker": "MouthPuckerUpper",
    "mouthLeft": "MouthUpperLeft",
    "mouthRight": "MouthUpperRight",
    "mouthSmileLeft": "MouthSmileLeft",
    "mouthSmileRight": "MouthSmileRight",
    "mouthFrownLeft": "MouthFrownLeft",
    "mouthFrownRight": "MouthFrownRight",
    "mouthDimpleLeft": "MouthDimpleLeft",
    "mouthDimpleRight": "MouthDimpleRight",
    "mouthStretchLeft": "MouthStretchLeft",
    "mouthStretchRight": "MouthStretchRight",
    "mouthRollLower": "MouthRollLower",
    "mouthRollUpper": "MouthRollUpper",
    "mouthShrugLower": "MouthShrugLower",
    "mouthShrugUpper": "MouthShrugUpper",
    "mouthPressLeft": "MouthPressLeft",
    "mouthPressRight": "MouthPressRight",
    "mouthLowerDownLeft": "MouthLowerDownLeft",
    "mouthLowerDownRight": "MouthLowerDownRight",
    "mouthUpperUpLeft": "MouthUpperUpLeft",
    "mouthUpperUpRight": "MouthUpperUpRight",
    "tongueOut": "TongueOut",
}


# Symmetric parameter pairs for symmetry loss
UE_SYMMETRIC_PAIRS = [
    # Eyes
    ("EyeClosedLeft", "EyeClosedRight"),
    ("EyeSquintLeft", "EyeSquintRight"),
    ("EyeWideLeft", "EyeWideRight"),
    ("EyeDilationLeft", "EyeDilationRight"),
    ("EyeLookDownLeft", "EyeLookDownRight"),
    ("EyeLookInLeft", "EyeLookInRight"),
    ("EyeLookOutLeft", "EyeLookOutRight"),
    ("EyeLookUpLeft", "EyeLookUpRight"),

    # Brows
    ("BrowInnerUpLeft", "BrowInnerUpRight"),
    ("BrowOuterUpLeft", "BrowOuterUpRight"),
    ("BrowLowererLeft", "BrowLowererRight"),
    ("BrowDownLeft", "BrowDownRight"),

    # Nose
    ("NoseSneerLeft", "NoseSneerRight"),

    # Cheeks
    ("CheekSquintLeft", "CheekSquintRight"),
    ("CheekPuffSuckLeft", "CheekPuffSuckRight"),

    # Mouth
    ("MouthUpperUpLeft", "MouthUpperUpRight"),
    ("MouthLowerDownLeft", "MouthLowerDownRight"),
    ("MouthSmileLeft", "MouthSmileRight"),
    ("MouthFrownLeft", "MouthFrownRight"),
    ("MouthDimpleLeft", "MouthDimpleRight"),
    ("MouthStretchLeft", "MouthStretchRight"),
]


# Perceptual importance weights (0-1, higher = more important)
UE_IMPORTANCE_WEIGHTS = {
    # Eyes are very important
    "EyeClosedLeft": 1.0, "EyeClosedRight": 1.0,
    "EyeLookDownLeft": 0.9, "EyeLookDownRight": 0.9,
    "EyeLookUpLeft": 0.9, "EyeLookUpRight": 0.9,

    # Mouth is very important
    "JawOpen": 1.0,
    "MouthSmileLeft": 0.95, "MouthSmileRight": 0.95,
    "MouthFrownLeft": 0.9, "MouthFrownRight": 0.9,

    # Tongue is important for R18/VRC
    "TongueOut": 0.95,
    "TongueUp": 0.8, "TongueDown": 0.8,
    "TongueLeft": 0.7, "TongueRight": 0.7,

    # Brows are moderately important
    "BrowInnerUpLeft": 0.7, "BrowInnerUpRight": 0.7,

    # Default weight for others
    "__default__": 0.5
}


def get_ue_parameter_index(param_name: str) -> int:
    """
    Get index of a UE parameter.

    Args:
        param_name: Name of parameter

    Returns:
        Index in UNIFIED_EXPRESSIONS list, or -1 if not found
    """
    try:
        return UNIFIED_EXPRESSIONS.index(param_name)
    except ValueError:
        return -1


def get_ue_importance_weight(param_name: str) -> float:
    """
    Get perceptual importance weight for a parameter.

    Args:
        param_name: Name of parameter

    Returns:
        Importance weight (0-1)
    """
    return UE_IMPORTANCE_WEIGHTS.get(param_name, UE_IMPORTANCE_WEIGHTS["__default__"])


def get_ue_importance_weights_tensor() -> np.ndarray:
    """
    Get importance weights as numpy array aligned with UNIFIED_EXPRESSIONS.

    Returns:
        Array of shape (num_params,) with importance weights
    """
    weights = np.array([
        get_ue_importance_weight(param)
        for param in UNIFIED_EXPRESSIONS
    ])
    return weights


def convert_arkit_to_ue(arkit_values: Dict[str, float]) -> Dict[str, float]:
    """
    Convert ARKit blendshapes to Unified Expressions.

    Args:
        arkit_values: Dictionary mapping ARKit parameter names to values

    Returns:
        Dictionary mapping UE parameter names to values
    """
    ue_values = {param: 0.0 for param in UNIFIED_EXPRESSIONS}

    for arkit_name, value in arkit_values.items():
        if arkit_name in ARKIT_TO_UE_MAPPING:
            ue_name = ARKIT_TO_UE_MAPPING[arkit_name]
            ue_values[ue_name] = value

            # Handle parameters that map to both left and right
            if arkit_name == "browInnerUp":
                ue_values["BrowInnerUpRight"] = value
            elif arkit_name == "cheekPuff":
                ue_values["CheekPuffSuckRight"] = value

    return ue_values


def get_ue_symmetric_pair_indices() -> List[Tuple[int, int]]:
    """
    Get symmetric parameter pair indices.

    Returns:
        List of (left_idx, right_idx) tuples
    """
    pairs = []
    for left_name, right_name in UE_SYMMETRIC_PAIRS:
        left_idx = get_ue_parameter_index(left_name)
        right_idx = get_ue_parameter_index(right_name)
        if left_idx >= 0 and right_idx >= 0:
            pairs.append((left_idx, right_idx))
    return pairs


# Physical constraint pairs (mutually exclusive or related)
UE_CONSTRAINT_PAIRS = [
    # Eyes
    ("EyeClosedLeft", "EyeWideLeft", "exclusive"),
    ("EyeClosedRight", "EyeWideRight", "exclusive"),

    # Mouth
    ("MouthClosed", "JawOpen", "exclusive"),
    ("MouthPuckerUpper", "MouthFunnelUpper", "exclusive"),

    # Tongue (can't be out and rolled at the same time)
    ("TongueOut", "TongueRoll", "limit_sum"),
]


def get_ue_constraint_triplets() -> List[Tuple[int, int, str]]:
    """
    Get physical constraint triplets.

    Returns:
        List of (idx1, idx2, constraint_type) tuples
    """
    triplets = []
    for param1, param2, constraint_type in UE_CONSTRAINT_PAIRS:
        idx1 = get_ue_parameter_index(param1)
        idx2 = get_ue_parameter_index(param2)
        if idx1 >= 0 and idx2 >= 0:
            triplets.append((idx1, idx2, constraint_type))
    return triplets


# Tongue-specific parameters
TONGUE_PARAMETERS = [
    "TongueOut", "TongueCurlUp", "TongueUp", "TongueDown",
    "TongueLeft", "TongueRight", "TongueRoll", "TongueBendDown",
    "TongueMorphUpLeft", "TongueMorphUpRight",
    "TongueMorphDownLeft", "TongueMorphDownRight",
    "TongueSquish", "TongueFlat",
    "TongueTwistLeft", "TongueTwistRight",
    "TongueLongStep1", "TongueLongStep2"
]


def get_tongue_parameter_indices() -> List[int]:
    """
    Get indices of all tongue parameters.

    Returns:
        List of tongue parameter indices
    """
    return [get_ue_parameter_index(param) for param in TONGUE_PARAMETERS]


# Eye look parameters for iris tracking
EYE_LOOK_PARAMETERS = [
    "EyeLookDownLeft", "EyeLookDownRight",
    "EyeLookInLeft", "EyeLookInRight",
    "EyeLookOutLeft", "EyeLookOutRight",
    "EyeLookUpLeft", "EyeLookUpRight",
    "EyesLookingUp", "EyesLookingDown",
    "EyesLookingLeft", "EyesLookingRight",
]


def get_eye_look_parameter_indices() -> List[int]:
    """
    Get indices of all eye look parameters.

    Returns:
        List of eye look parameter indices
    """
    return [get_ue_parameter_index(param) for param in EYE_LOOK_PARAMETERS]


# Total number of parameters
NUM_UNIFIED_EXPRESSIONS = len(UNIFIED_EXPRESSIONS)
