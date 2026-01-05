"""
Blender script for generating synthetic landmark-blendshape training data.

This script should be run inside Blender using:
    blender --background --python generate_synthetic_data.py -- [args]

Requirements:
- Blender 3.0+
- A 3D character model with ARKit-compatible blendshapes
- VRM or FBX model with facial rig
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


class SyntheticDataGenerator:
    """
    Generate synthetic training data by:
    1. Randomly activating blendshapes
    2. Extracting facial landmark positions
    3. Storing blendshape-landmark pairs
    """

    def __init__(
        self,
        character_object_name: str,
        output_dir: str,
        num_samples: int = 10000,
        seq_len: int = 15
    ):
        self.character_name = character_object_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_samples = num_samples
        self.seq_len = seq_len

        # Get character object
        self.character = bpy.data.objects.get(character_object_name)
        if self.character is None:
            raise ValueError(f"Character '{character_object_name}' not found in scene")

        # Get shape keys (blendshapes)
        if self.character.data.shape_keys is None:
            raise ValueError(f"Character '{character_object_name}' has no shape keys")

        self.shape_keys = self.character.data.shape_keys.key_blocks
        self.blendshape_names = [sk.name for sk in self.shape_keys if sk.name != 'Basis']

        print(f"Found {len(self.blendshape_names)} blendshapes")

        # Define facial landmark vertices (must be set based on your model)
        self.landmark_indices = self._get_landmark_indices()

    def _get_landmark_indices(self) -> List[int]:
        """
        Get vertex indices for facial landmarks.

        This should be customized based on your character model.
        For a standard face mesh, you need to identify vertices that correspond
        to key facial features (eyes, nose, mouth, etc.)

        Returns:
            List of vertex indices for landmarks
        """
        # Example: Select vertices using vertex groups or manual selection
        # You may need to create a vertex group called "facial_landmarks" in Blender

        if "facial_landmarks" in self.character.vertex_groups:
            vg = self.character.vertex_groups["facial_landmarks"]
            indices = []
            for v in self.character.data.vertices:
                for g in v.groups:
                    if g.group == vg.index:
                        indices.append(v.index)
            return indices
        else:
            # Default: Select uniformly spaced vertices on face
            # This is a placeholder - should be customized for your model
            total_verts = len(self.character.data.vertices)
            num_landmarks = 468  # MediaPipe uses 468 landmarks

            # Simple uniform sampling (not ideal, but works as fallback)
            step = max(1, total_verts // num_landmarks)
            return list(range(0, total_verts, step))[:num_landmarks]

    def _random_blendshape_values(self, exaggeration_level: int = 5) -> np.ndarray:
        """
        Generate random blendshape values.

        Args:
            exaggeration_level: 0-9, controls expression intensity

        Returns:
            Array of blendshape values
        """
        num_blendshapes = len(self.blendshape_names)
        values = np.zeros(num_blendshapes)

        # Randomly activate subset of blendshapes
        num_active = random.randint(1, min(5, num_blendshapes))
        active_indices = random.sample(range(num_blendshapes), num_active)

        # Scale factor based on exaggeration level
        max_value = 0.5 + (exaggeration_level / 9.0) * 0.5  # Range: 0.5 to 1.0

        for idx in active_indices:
            # Random value with bias towards middle values
            value = np.random.beta(2, 2) * max_value
            values[idx] = value

        return values

    def _apply_blendshapes(self, values: np.ndarray):
        """
        Apply blendshape values to character.

        Args:
            values: Array of blendshape values
        """
        for i, name in enumerate(self.blendshape_names):
            if name in self.shape_keys:
                self.shape_keys[name].value = values[i]

        # Update scene
        bpy.context.view_layer.update()

    def _extract_landmarks(self) -> np.ndarray:
        """
        Extract 3D positions of facial landmarks.

        Returns:
            Array of shape (num_landmarks, 3)
        """
        # Get mesh in world space
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated_obj = self.character.evaluated_get(depsgraph)
        mesh = evaluated_obj.to_mesh()

        # Extract landmark positions
        landmarks = np.zeros((len(self.landmark_indices), 3))

        for i, vert_idx in enumerate(self.landmark_indices):
            if vert_idx < len(mesh.vertices):
                # Get world space position
                local_pos = mesh.vertices[vert_idx].co
                world_pos = self.character.matrix_world @ local_pos
                landmarks[i] = [world_pos.x, world_pos.y, world_pos.z]

        evaluated_obj.to_mesh_clear()

        return landmarks

    def _generate_sequence(self, style_level: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a sequence of blendshape-landmark pairs.

        Args:
            style_level: Exaggeration level (0-9)

        Returns:
            Tuple of (landmarks_seq, blendshapes_seq)
            - landmarks_seq: (seq_len, num_landmarks, 3)
            - blendshapes_seq: (seq_len, num_blendshapes)
        """
        landmarks_seq = []
        blendshapes_seq = []

        # Generate smooth transition between expressions
        prev_values = np.zeros(len(self.blendshape_names))

        for frame in range(self.seq_len):
            # Generate new target values occasionally
            if frame % 5 == 0:
                target_values = self._random_blendshape_values(style_level)
            else:
                target_values = prev_values

            # Smooth interpolation
            alpha = 0.3
            current_values = alpha * target_values + (1 - alpha) * prev_values

            # Apply and extract
            self._apply_blendshapes(current_values)
            landmarks = self._extract_landmarks()

            landmarks_seq.append(landmarks)
            blendshapes_seq.append(current_values)

            prev_values = current_values

        return np.array(landmarks_seq), np.array(blendshapes_seq)

    def generate_dataset(self):
        """
        Generate complete dataset.
        """
        all_landmarks = []
        all_blendshapes = []
        all_style_labels = []

        print(f"Generating {self.num_samples} sequences...")

        for i in range(self.num_samples):
            if i % 100 == 0:
                print(f"Progress: {i}/{self.num_samples}")

            # Random style level
            style_level = random.randint(0, 9)

            # Generate sequence
            landmarks_seq, blendshapes_seq = self._generate_sequence(style_level)

            all_landmarks.append(landmarks_seq)
            all_blendshapes.append(blendshapes_seq)
            all_style_labels.append(style_level)

        # Convert to arrays
        all_landmarks = np.array(all_landmarks)
        all_blendshapes = np.array(all_blendshapes)
        all_style_labels = np.array(all_style_labels)

        print(f"Generated data shapes:")
        print(f"  Landmarks: {all_landmarks.shape}")
        print(f"  Blendshapes: {all_blendshapes.shape}")
        print(f"  Style labels: {all_style_labels.shape}")

        # Save to file
        output_file = self.output_dir / 'synthetic_data.npz'
        np.savez_compressed(
            output_file,
            landmarks=all_landmarks,
            blendshapes=all_blendshapes,
            style_labels=all_style_labels,
            blendshape_names=self.blendshape_names,
            landmark_indices=self.landmark_indices
        )

        print(f"Data saved to {output_file}")

        # Save metadata
        metadata = {
            'num_samples': self.num_samples,
            'seq_len': self.seq_len,
            'num_landmarks': len(self.landmark_indices),
            'num_blendshapes': len(self.blendshape_names),
            'blendshape_names': self.blendshape_names
        }

        metadata_file = self.output_dir / 'metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Metadata saved to {metadata_file}")

        return all_landmarks, all_blendshapes, all_style_labels


def main():
    # Parse arguments (Blender uses -- to separate its args from script args)
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description='Generate synthetic training data in Blender')
    parser.add_argument('--character', type=str, required=True,
                       help='Name of character object in Blender scene')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for generated data')
    parser.add_argument('--num_samples', type=int, default=10000,
                       help='Number of samples to generate')
    parser.add_argument('--seq_len', type=int, default=15,
                       help='Length of each sequence')

    args = parser.parse_args(argv)

    # Create generator and run
    generator = SyntheticDataGenerator(
        character_object_name=args.character,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        seq_len=args.seq_len
    )

    generator.generate_dataset()

    print("\nDataset generation completed!")


if __name__ == "__main__":
    # Check if running in Blender
    try:
        import bpy
        main()
    except ImportError:
        print("Error: This script must be run inside Blender")
        print("Usage: blender --background --python generate_synthetic_data.py -- --character MyCharacter --output_dir ./data")
        sys.exit(1)
