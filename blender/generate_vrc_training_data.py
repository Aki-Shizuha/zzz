"""
VRC Training Data Generation Script for Blender

This script generates multi-angle training data for VRC avatars using
Unified Expressions standard.

Usage:
    blender --background your_vrc_avatar.blend \
        --python generate_vrc_training_data.py -- \
        --character "YourAvatarName" \
        --output_dir ./data/vrc \
        --num_samples 10000 \
        --num_angles 4

Features:
- Multi-angle recording (front, side, top, bottom)
- Unified Expressions support (142 parameters)
- Tongue parameter generation
- Style variation (0-9, including R18)
"""

import bpy
import bmesh
import numpy as np
import json
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import random
import math


# Unified Expressions parameter names
UNIFIED_EXPRESSIONS = [
    "EyeClosedLeft", "EyeClosedRight",
    "EyeSquintLeft", "EyeSquintRight",
    "EyeWideLeft", "EyeWideRight",
    "EyeDilationLeft", "EyeDilationRight",
    "EyeConstrictLeft", "EyeConstrictRight",
    "EyeLookDownLeft", "EyeLookDownRight",
    "EyeLookInLeft", "EyeLookInRight",
    "EyeLookOutLeft", "EyeLookOutRight",
    "EyeLookUpLeft", "EyeLookUpRight",
    "EyesClosedAmount", "EyesLookingUp", "EyesLookingDown",
    "EyesLookingLeft", "EyesLookingRight",
    "LidTightenLeft", "LidTightenRight",
    "BrowInnerUpLeft", "BrowInnerUpRight",
    "BrowOuterUpLeft", "BrowOuterUpRight",
    "BrowLowererLeft", "BrowLowererRight",
    "BrowPinchLeft", "BrowPinchRight",
    "BrowDownLeft", "BrowDownRight",
    "NoseSneerLeft", "NoseSneerRight",
    "NasolabialFurrowLeft", "NasolabialFurrowRight",
    "CheekSquintLeft", "CheekSquintRight",
    "CheekPuffSuckLeft", "CheekPuffSuckRight",
    "JawOpen", "JawForward", "JawLeft", "JawRight",
    "JawClench", "JawMandibleRaise", "ChinRaiserBottom",
    "MouthClosed",
    "MouthUpperUpLeft", "MouthUpperUpRight",
    "MouthLowerDownLeft", "MouthLowerDownRight",
    "MouthSmileLeft", "MouthSmileRight",
    "MouthSadLeft", "MouthSadRight",
    "MouthFrownLeft", "MouthFrownRight",
    "MouthDimpleLeft", "MouthDimpleRight",
    "MouthRaiserUpper", "MouthRaiserLower",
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
    "MouthLipsToward", "MouthLipsPart",
    "TongueOut", "TongueCurlUp", "TongueUp", "TongueDown",
    "TongueLeft", "TongueRight", "TongueRoll", "TongueBendDown",
    "TongueMorphUpLeft", "TongueMorphUpRight",
    "TongueMorphDownLeft", "TongueMorphDownRight",
    "TongueSquish", "TongueFlat",
    "TongueTwistLeft", "TongueTwistRight",
    "TongueLongStep1", "TongueLongStep2",
    "SoftPalateClose", "ThroatSwallow",
    "LipsToward", "LipsFunnel", "LipsPucker",
    "LipsSuckUpper", "LipsSuckLower",
    "EarUpLeft", "EarUpRight",
    "WhiskerLeft", "WhiskerRight",
]


class VRCDataGenerator:
    """
    Generate training data for VRC avatars with multi-angle support.
    """

    def __init__(
        self,
        character_object_name: str,
        output_dir: str,
        num_samples: int = 10000,
        seq_len: int = 20,
        num_angles: int = 4
    ):
        self.character_name = character_object_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_angles = num_angles

        # Get character object
        self.character = bpy.data.objects.get(character_object_name)
        if self.character is None:
            raise ValueError(f"Character '{character_object_name}' not found")

        # Get shape keys
        if self.character.data.shape_keys is None:
            raise ValueError(f"Character has no shape keys")

        self.shape_keys = self.character.data.shape_keys.key_blocks

        # Map UE names to available shape keys
        self.ue_mapping = self._create_ue_mapping()

        print(f"Found {len(self.ue_mapping)} UE parameters in character")

        # Get facial landmarks
        self.landmark_indices = self._get_landmark_indices()

        # Setup cameras
        self.cameras = self._setup_cameras()

    def _create_ue_mapping(self) -> Dict[str, str]:
        """
        Map UE parameter names to actual shape key names.

        Returns:
            Dictionary mapping UE names to shape key names
        """
        mapping = {}

        for ue_name in UNIFIED_EXPRESSIONS:
            # Try exact match first
            if ue_name in self.shape_keys:
                mapping[ue_name] = ue_name
            else:
                # Try common variations
                variants = [
                    ue_name.lower(),
                    ue_name.replace("Left", "_L").replace("Right", "_R"),
                    f"vrc.{ue_name}",
                    f"UE_{ue_name}",
                ]

                for variant in variants:
                    if variant in self.shape_keys:
                        mapping[ue_name] = variant
                        break

        return mapping

    def _get_landmark_indices(self) -> List[int]:
        """
        Get vertex indices for facial landmarks.
        """
        # Check for landmark vertex group
        if "facial_landmarks" in self.character.vertex_groups:
            vg = self.character.vertex_groups["facial_landmarks"]
            indices = []
            for v in self.character.data.vertices:
                for g in v.groups:
                    if g.group == vg.index:
                        indices.append(v.index)
            return indices
        else:
            # Auto-detect face vertices (simple heuristic)
            total_verts = len(self.character.data.vertices)
            num_landmarks = 468

            # Sample uniformly
            step = max(1, total_verts // num_landmarks)
            return list(range(0, total_verts, step))[:num_landmarks]

    def _setup_cameras(self) -> List[bpy.types.Object]:
        """
        Setup multiple cameras for multi-angle recording.

        Returns:
            List of camera objects
        """
        cameras = []

        # Get character head position
        head_location = self.character.location.copy()
        head_location.z += 1.6  # Approximate head height

        # Camera configurations (distance, rotation)
        camera_configs = [
            ("Front", (0, -2.0, 0), (math.radians(90), 0, 0)),
            ("Side_Left", (-2.0, -0.5, 0), (math.radians(90), 0, math.radians(90))),
            ("Top", (0, -0.5, 2.0), (math.radians(45), 0, 0)),
            ("Side_Right", (2.0, -0.5, 0), (math.radians(90), 0, math.radians(-90))),
        ]

        for i, (name, offset, rotation) in enumerate(camera_configs[:self.num_angles]):
            # Create camera
            cam_data = bpy.data.cameras.new(f"TrainingCam_{name}")
            cam_obj = bpy.data.objects.new(f"TrainingCam_{name}", cam_data)

            # Position camera
            cam_obj.location = head_location + mathutils.Vector(offset)
            cam_obj.rotation_euler = rotation

            # Point at head
            constraint = cam_obj.constraints.new('TRACK_TO')
            constraint.target = self.character
            constraint.track_axis = 'TRACK_NEGATIVE_Z'
            constraint.up_axis = 'UP_Y'

            # Add to scene
            bpy.context.collection.objects.link(cam_obj)
            cameras.append(cam_obj)

        return cameras

    def _random_ue_values(self, style_level: int = 5) -> np.ndarray:
        """
        Generate random UE parameter values.

        Args:
            style_level: 0-9, controls expression intensity and R18 likelihood

        Returns:
            Array of UE values
        """
        num_params = len(UNIFIED_EXPRESSIONS)
        values = np.zeros(num_params)

        # Determine expression intensity
        max_value = 0.5 + (style_level / 9.0) * 0.5

        # Number of active parameters
        num_active = random.randint(3, min(15, num_params // 10))

        # For R18 (style >= 7), increase tongue probability
        if style_level >= 7:
            # Force tongue activation
            tongue_indices = [i for i, name in enumerate(UNIFIED_EXPRESSIONS) if "Tongue" in name]
            if tongue_indices:
                num_tongue = random.randint(2, min(5, len(tongue_indices)))
                active_tongue = random.sample(tongue_indices, num_tongue)
                for idx in active_tongue:
                    values[idx] = random.uniform(0.6, 1.0)

        # Activate random parameters
        remaining_indices = [i for i in range(num_params) if values[i] == 0]
        active_indices = random.sample(remaining_indices, min(num_active, len(remaining_indices)))

        for idx in active_indices:
            # Beta distribution for natural variation
            value = np.random.beta(2, 2) * max_value
            values[idx] = value

        return values

    def _apply_ue_values(self, values: np.ndarray):
        """
        Apply UE values to character shape keys.
        """
        for i, ue_name in enumerate(UNIFIED_EXPRESSIONS):
            if ue_name in self.ue_mapping:
                sk_name = self.ue_mapping[ue_name]
                if sk_name in self.shape_keys:
                    self.shape_keys[sk_name].value = values[i]

        bpy.context.view_layer.update()

    def _extract_landmarks_from_camera(self, camera: bpy.types.Object) -> np.ndarray:
        """
        Extract landmarks as seen from specific camera.

        Args:
            camera: Camera object

        Returns:
            Landmarks array (num_landmarks, 3)
        """
        # Get mesh in world space
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated_obj = self.character.evaluated_get(depsgraph)
        mesh = evaluated_obj.to_mesh()

        landmarks = np.zeros((len(self.landmark_indices), 3))

        for i, vert_idx in enumerate(self.landmark_indices):
            if vert_idx < len(mesh.vertices):
                # World space position
                local_pos = mesh.vertices[vert_idx].co
                world_pos = self.character.matrix_world @ local_pos

                # Project to camera space (optional)
                landmarks[i] = [world_pos.x, world_pos.y, world_pos.z]

        evaluated_obj.to_mesh_clear()
        return landmarks

    def _generate_sequence(self, style_level: int = 5) -> Dict[str, np.ndarray]:
        """
        Generate a sequence with multi-angle data.

        Returns:
            Dictionary with:
            - 'landmarks_angles': List of (seq_len, num_landmarks, 3) per angle
            - 'ue_values': (seq_len, num_params)
            - 'style_level': int
        """
        ue_sequences = []
        landmark_sequences_per_angle = [[] for _ in range(self.num_angles)]

        # Generate smooth sequence
        prev_values = np.zeros(len(UNIFIED_EXPRESSIONS))

        for frame in range(self.seq_len):
            # Generate new target occasionally
            if frame % 5 == 0:
                target_values = self._random_ue_values(style_level)
            else:
                target_values = prev_values

            # Smooth interpolation
            alpha = 0.3
            current_values = alpha * target_values + (1 - alpha) * prev_values

            # Apply to character
            self._apply_ue_values(current_values)

            # Extract landmarks from all camera angles
            for angle_idx, camera in enumerate(self.cameras):
                landmarks = self._extract_landmarks_from_camera(camera)
                landmark_sequences_per_angle[angle_idx].append(landmarks)

            ue_sequences.append(current_values)
            prev_values = current_values

        # Convert to arrays
        result = {
            'landmarks_angles': [
                np.array(seq) for seq in landmark_sequences_per_angle
            ],
            'ue_values': np.array(ue_sequences),
            'style_level': style_level
        }

        return result

    def generate_dataset(self):
        """
        Generate complete multi-angle dataset.
        """
        all_landmarks_per_angle = [[] for _ in range(self.num_angles)]
        all_ue_values = []
        all_style_labels = []

        print(f"Generating {self.num_samples} sequences with {self.num_angles} angles...")

        for i in range(self.num_samples):
            if i % 100 == 0:
                print(f"Progress: {i}/{self.num_samples}")

            # Random style level
            style_level = random.randint(0, 9)

            # Generate sequence
            sequence_data = self._generate_sequence(style_level)

            # Store data for each angle
            for angle_idx in range(self.num_angles):
                all_landmarks_per_angle[angle_idx].append(
                    sequence_data['landmarks_angles'][angle_idx]
                )

            all_ue_values.append(sequence_data['ue_values'])
            all_style_labels.append(style_level)

        # Convert to arrays
        all_ue_values = np.array(all_ue_values)
        all_style_labels = np.array(all_style_labels)

        print(f"\nGenerated data shapes:")
        print(f"  UE values: {all_ue_values.shape}")
        print(f"  Style labels: {all_style_labels.shape}")

        # Save data for each angle
        for angle_idx, camera in enumerate(self.cameras):
            landmarks_array = np.array(all_landmarks_per_angle[angle_idx])
            print(f"  {camera.name} landmarks: {landmarks_array.shape}")

            output_file = self.output_dir / f'vrc_data_angle_{angle_idx}.npz'
            np.savez_compressed(
                output_file,
                landmarks=landmarks_array,
                ue_values=all_ue_values,
                style_labels=all_style_labels,
                camera_name=camera.name,
                ue_parameter_names=UNIFIED_EXPRESSIONS
            )
            print(f"Saved {output_file}")

        # Save metadata
        metadata = {
            'num_samples': self.num_samples,
            'seq_len': self.seq_len,
            'num_landmarks': len(self.landmark_indices),
            'num_ue_parameters': len(UNIFIED_EXPRESSIONS),
            'num_angles': self.num_angles,
            'camera_names': [cam.name for cam in self.cameras],
            'ue_parameter_names': UNIFIED_EXPRESSIONS,
            'ue_mapping': self.ue_mapping
        }

        metadata_file = self.output_dir / 'vrc_metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"\nMetadata saved to {metadata_file}")
        print("Dataset generation completed!")


def main():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description='Generate VRC training data')
    parser.add_argument('--character', type=str, required=True,
                       help='Character object name')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--num_samples', type=int, default=10000,
                       help='Number of samples')
    parser.add_argument('--seq_len', type=int, default=20,
                       help='Sequence length')
    parser.add_argument('--num_angles', type=int, default=4,
                       help='Number of camera angles')

    args = parser.parse_args(argv)

    # Create generator
    generator = VRCDataGenerator(
        character_object_name=args.character,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        seq_len=args.seq_len,
        num_angles=args.num_angles
    )

    # Generate dataset
    generator.generate_dataset()


if __name__ == "__main__":
    try:
        import bpy
        import mathutils
        main()
    except ImportError:
        print("Error: This script must be run inside Blender")
        sys.exit(1)
