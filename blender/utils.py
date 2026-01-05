"""
Utility functions for Blender data generation.

These functions can be used in Blender Python scripts.
"""

import bpy
import numpy as np
from typing import List, Dict, Tuple, Optional


def get_mesh_object(name: str) -> Optional[bpy.types.Object]:
    """
    Get mesh object by name.

    Args:
        name: Name of object

    Returns:
        Blender object or None if not found
    """
    obj = bpy.data.objects.get(name)
    if obj and obj.type == 'MESH':
        return obj
    return None


def get_blendshape_names(obj: bpy.types.Object) -> List[str]:
    """
    Get list of blendshape (shape key) names from object.

    Args:
        obj: Blender mesh object

    Returns:
        List of blendshape names
    """
    if obj.data.shape_keys is None:
        return []

    names = []
    for key in obj.data.shape_keys.key_blocks:
        if key.name != 'Basis':  # Skip the basis shape
            names.append(key.name)

    return names


def set_blendshape_values(obj: bpy.types.Object, values: Dict[str, float]):
    """
    Set blendshape values on object.

    Args:
        obj: Blender mesh object
        values: Dictionary mapping blendshape names to values (0-1)
    """
    if obj.data.shape_keys is None:
        print(f"Warning: Object '{obj.name}' has no shape keys")
        return

    for name, value in values.items():
        if name in obj.data.shape_keys.key_blocks:
            obj.data.shape_keys.key_blocks[name].value = np.clip(value, 0.0, 1.0)
        else:
            print(f"Warning: Blendshape '{name}' not found on object '{obj.name}'")

    bpy.context.view_layer.update()


def get_blendshape_values(obj: bpy.types.Object) -> Dict[str, float]:
    """
    Get current blendshape values from object.

    Args:
        obj: Blender mesh object

    Returns:
        Dictionary mapping blendshape names to current values
    """
    if obj.data.shape_keys is None:
        return {}

    values = {}
    for key in obj.data.shape_keys.key_blocks:
        if key.name != 'Basis':
            values[key.name] = key.value

    return values


def reset_blendshapes(obj: bpy.types.Object):
    """
    Reset all blendshapes to zero.

    Args:
        obj: Blender mesh object
    """
    if obj.data.shape_keys is None:
        return

    for key in obj.data.shape_keys.key_blocks:
        if key.name != 'Basis':
            key.value = 0.0

    bpy.context.view_layer.update()


def extract_vertex_positions(
    obj: bpy.types.Object,
    vertex_indices: Optional[List[int]] = None,
    world_space: bool = True
) -> np.ndarray:
    """
    Extract vertex positions from mesh.

    Args:
        obj: Blender mesh object
        vertex_indices: Optional list of vertex indices to extract. If None, extracts all.
        world_space: If True, returns world space coordinates. Otherwise local space.

    Returns:
        Array of shape (num_vertices, 3)
    """
    # Get evaluated mesh
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated_obj = obj.evaluated_get(depsgraph)
    mesh = evaluated_obj.to_mesh()

    # Determine vertices to extract
    if vertex_indices is None:
        indices = range(len(mesh.vertices))
    else:
        indices = vertex_indices

    # Extract positions
    positions = np.zeros((len(indices), 3))

    for i, vert_idx in enumerate(indices):
        if vert_idx < len(mesh.vertices):
            local_pos = mesh.vertices[vert_idx].co

            if world_space:
                world_pos = obj.matrix_world @ local_pos
                positions[i] = [world_pos.x, world_pos.y, world_pos.z]
            else:
                positions[i] = [local_pos.x, local_pos.y, local_pos.z]

    evaluated_obj.to_mesh_clear()

    return positions


def create_landmark_vertex_group(
    obj: bpy.types.Object,
    vertex_indices: List[int],
    group_name: str = "facial_landmarks"
):
    """
    Create a vertex group for facial landmarks.

    Args:
        obj: Blender mesh object
        vertex_indices: List of vertex indices to include in group
        group_name: Name for the vertex group
    """
    # Remove existing group if it exists
    if group_name in obj.vertex_groups:
        obj.vertex_groups.remove(obj.vertex_groups[group_name])

    # Create new group
    vg = obj.vertex_groups.new(name=group_name)

    # Add vertices to group
    vg.add(vertex_indices, 1.0, 'REPLACE')

    print(f"Created vertex group '{group_name}' with {len(vertex_indices)} vertices")


def add_noise_to_landmarks(
    landmarks: np.ndarray,
    noise_level: float = 0.005,
    occlusion_prob: float = 0.0
) -> np.ndarray:
    """
    Add noise to landmark positions for data augmentation.

    Args:
        landmarks: Array of shape (num_landmarks, 3)
        noise_level: Standard deviation of Gaussian noise
        occlusion_prob: Probability of "occluding" a landmark (setting to NaN)

    Returns:
        Noisy landmarks
    """
    noisy = landmarks.copy()

    # Add Gaussian noise
    noise = np.random.normal(0, noise_level, landmarks.shape)
    noisy += noise

    # Simulate occlusions
    if occlusion_prob > 0:
        mask = np.random.random(len(noisy)) < occlusion_prob
        noisy[mask] = np.nan

    return noisy


def interpolate_blendshapes(
    values_start: Dict[str, float],
    values_end: Dict[str, float],
    alpha: float
) -> Dict[str, float]:
    """
    Linearly interpolate between two sets of blendshape values.

    Args:
        values_start: Starting blendshape values
        values_end: Ending blendshape values
        alpha: Interpolation factor (0 = start, 1 = end)

    Returns:
        Interpolated blendshape values
    """
    result = {}

    all_keys = set(values_start.keys()) | set(values_end.keys())

    for key in all_keys:
        start_val = values_start.get(key, 0.0)
        end_val = values_end.get(key, 0.0)
        result[key] = (1 - alpha) * start_val + alpha * end_val

    return result


def render_frame(
    output_path: str,
    resolution: Tuple[int, int] = (1920, 1080),
    samples: int = 128
):
    """
    Render current frame to image.

    Args:
        output_path: Path to save rendered image
        resolution: (width, height) of output
        samples: Number of samples for rendering (higher = better quality)
    """
    scene = bpy.context.scene

    # Set render settings
    scene.render.resolution_x = resolution[0]
    scene.render.resolution_y = resolution[1]
    scene.render.filepath = output_path

    # Set samples if using Cycles
    if scene.render.engine == 'CYCLES':
        scene.cycles.samples = samples

    # Render
    bpy.ops.render.render(write_still=True)


def setup_camera_for_face(
    obj: bpy.types.Object,
    camera_name: str = "Camera",
    distance: float = 0.5
):
    """
    Position camera to focus on character's face.

    Args:
        obj: Character object
        camera_name: Name of camera
        distance: Distance from face
    """
    camera = bpy.data.objects.get(camera_name)
    if camera is None:
        print(f"Warning: Camera '{camera_name}' not found")
        return

    # Get face center (approximate)
    # This assumes the face is at the top of the character
    bbox = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    center = sum(bbox, Vector()) / len(bbox)

    # Position camera
    camera.location = center + Vector((0, -distance, 0.2))

    # Point at face
    direction = center - camera.location
    rot_quat = direction.to_track_quat('-Z', 'Y')
    camera.rotation_euler = rot_quat.to_euler()

    print(f"Camera '{camera_name}' positioned to focus on face")


# ARKit blendshape names for reference
ARKIT_BLENDSHAPE_NAMES = [
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker",
    "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight",
    "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight",
    "tongueOut"
]
