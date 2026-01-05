"""
Inference script for Landmark-to-Blendshape Transformer.

Supports both batch inference and real-time streaming.
"""

import os
import sys
import argparse
from pathlib import Path
import json
import numpy as np

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import create_model
from src.data.preprocessing import load_mediapipe_landmarks, load_openseface_landmarks


def load_landmarks_from_file(file_path: str, landmark_type: str = 'mediapipe'):
    """
    Load landmarks from file.

    Args:
        file_path: Path to landmark file
        landmark_type: Type of landmarks ('mediapipe' or 'openseface')

    Returns:
        Landmarks array of shape (num_frames, num_landmarks, 3)
    """
    if landmark_type == 'mediapipe':
        return load_mediapipe_landmarks(file_path)
    elif landmark_type == 'openseface':
        return load_openseface_landmarks(file_path)
    else:
        # Assume numpy file
        return np.load(file_path)


def create_sequences(landmarks: np.ndarray, seq_len: int, stride: int = 1):
    """
    Create overlapping sequences from landmarks.

    Args:
        landmarks: Array of shape (num_frames, num_landmarks, 3)
        seq_len: Sequence length
        stride: Stride between sequences

    Returns:
        Sequences array of shape (num_sequences, seq_len, num_landmarks, 3)
    """
    num_frames = len(landmarks)
    num_sequences = (num_frames - seq_len) // stride + 1

    sequences = []
    for i in range(num_sequences):
        start_idx = i * stride
        end_idx = start_idx + seq_len
        sequences.append(landmarks[start_idx:end_idx])

    return np.array(sequences)


def reconstruct_from_sequences(predictions: np.ndarray, stride: int = 1):
    """
    Reconstruct full prediction from overlapping sequences.

    Args:
        predictions: Array of shape (num_sequences, seq_len, num_blendshapes)
        stride: Stride used to create sequences

    Returns:
        Reconstructed array of shape (total_frames, num_blendshapes)
    """
    num_sequences, seq_len, num_blendshapes = predictions.shape
    total_frames = (num_sequences - 1) * stride + seq_len

    # Use weighted averaging for overlapping frames
    result = np.zeros((total_frames, num_blendshapes))
    weights = np.zeros(total_frames)

    for i in range(num_sequences):
        start_idx = i * stride
        for j in range(seq_len):
            frame_idx = start_idx + j
            # Weight decreases from center of sequence
            weight = 1.0 - abs(j - seq_len // 2) / (seq_len // 2)
            result[frame_idx] += predictions[i, j] * weight
            weights[frame_idx] += weight

    # Normalize by weights
    result /= (weights[:, np.newaxis] + 1e-8)

    return result


def batch_inference(
    model,
    landmarks: np.ndarray,
    seq_len: int,
    batch_size: int = 32,
    stride: int = 1,
    style_level: int = None,
    device: str = 'cuda'
):
    """
    Perform batch inference on landmark sequences.

    Args:
        model: Trained model
        landmarks: Landmarks array of shape (num_frames, num_landmarks, 3)
        seq_len: Sequence length
        batch_size: Batch size for inference
        stride: Stride for sequence creation
        style_level: Optional style level (0-9)
        device: Device to run on

    Returns:
        Blendshape predictions of shape (num_frames, num_blendshapes)
    """
    model.eval()
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Create sequences
    sequences = create_sequences(landmarks, seq_len, stride)
    num_sequences = len(sequences)

    all_predictions = []

    # Process in batches
    with torch.no_grad():
        for i in tqdm(range(0, num_sequences, batch_size), desc="Inference"):
            batch = sequences[i:i+batch_size]
            batch_tensor = torch.from_numpy(batch).float().to(device)

            # Prepare style level
            if style_level is not None:
                style_tensor = torch.full(
                    (len(batch),), style_level, dtype=torch.long, device=device
                )
            else:
                style_tensor = None

            # Forward pass
            outputs = model(batch_tensor, style_level=style_tensor)
            predictions = outputs['blendshapes'].cpu().numpy()

            all_predictions.append(predictions)

    # Concatenate all predictions
    all_predictions = np.concatenate(all_predictions, axis=0)

    # Reconstruct full sequence
    result = reconstruct_from_sequences(all_predictions, stride)

    return result


def streaming_inference(
    model,
    landmarks: np.ndarray,
    window_size: int = 15,
    style_level: int = None,
    device: str = 'cuda'
):
    """
    Perform streaming inference (frame by frame).

    Args:
        model: Streaming model
        landmarks: Landmarks array of shape (num_frames, num_landmarks, 3)
        window_size: Window size for streaming
        style_level: Optional style level
        device: Device to run on

    Returns:
        Blendshape predictions of shape (num_frames, num_blendshapes)
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    num_frames = len(landmarks)
    predictions = []

    # Initialize context with first frame
    if hasattr(model, 'reset_context'):
        model.reset_context()

    with torch.no_grad():
        for i in tqdm(range(num_frames), desc="Streaming inference"):
            # Get current frame
            frame = landmarks[i:i+1]  # (1, num_landmarks, 3)
            frame_tensor = torch.from_numpy(frame).unsqueeze(0).float().to(device)  # (1, 1, num_landmarks, 3)

            # Prepare style level
            if style_level is not None:
                style_tensor = torch.tensor([style_level], dtype=torch.long, device=device)
            else:
                style_tensor = None

            # Forward pass
            if hasattr(model, 'update_streaming'):
                output = model.update_streaming(frame_tensor, style_level=style_tensor)
            else:
                output = model(frame_tensor, style_level=style_tensor)['blendshapes']

            predictions.append(output[0, -1].cpu().numpy())

    return np.array(predictions)


def save_blendshapes(output_path: str, blendshapes: np.ndarray, format: str = 'npy'):
    """
    Save blendshape predictions to file.

    Args:
        output_path: Output file path
        blendshapes: Blendshape array of shape (num_frames, num_blendshapes)
        format: Output format ('npy', 'json', 'csv')
    """
    output_path = Path(output_path)

    if format == 'npy':
        np.save(output_path, blendshapes)
    elif format == 'json':
        data = {'blendshapes': blendshapes.tolist()}
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
    elif format == 'csv':
        np.savetxt(output_path, blendshapes, delimiter=',')
    else:
        raise ValueError(f"Unknown format: {format}")

    print(f"Blendshapes saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Inference for Landmark-to-Blendshape Transformer')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Path to input landmarks')
    parser.add_argument('--output', type=str, required=True, help='Path to output blendshapes')
    parser.add_argument('--landmark_type', type=str, default='mediapipe',
                       choices=['mediapipe', 'openseface', 'numpy'],
                       help='Type of input landmarks')
    parser.add_argument('--mode', type=str, default='batch',
                       choices=['batch', 'streaming'],
                       help='Inference mode')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for batch mode')
    parser.add_argument('--stride', type=int, default=1, help='Stride for sequence creation')
    parser.add_argument('--style_level', type=int, default=None, help='Style level (0-9)')
    parser.add_argument('--output_format', type=str, default='npy',
                       choices=['npy', 'json', 'csv'],
                       help='Output format')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    args = parser.parse_args()

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Create model
    config = checkpoint['config']
    model = create_model(config['model'])
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded successfully")

    # Load landmarks
    print(f"Loading landmarks from {args.input}")
    landmarks = load_landmarks_from_file(args.input, args.landmark_type)
    print(f"Loaded {len(landmarks)} frames")

    # Run inference
    seq_len = config['model'].get('seq_len', 15)

    if args.mode == 'batch':
        print(f"Running batch inference with seq_len={seq_len}, stride={args.stride}")
        blendshapes = batch_inference(
            model,
            landmarks,
            seq_len=seq_len,
            batch_size=args.batch_size,
            stride=args.stride,
            style_level=args.style_level,
            device=args.device
        )
    else:  # streaming
        print(f"Running streaming inference with window_size={seq_len}")
        blendshapes = streaming_inference(
            model,
            landmarks,
            window_size=seq_len,
            style_level=args.style_level,
            device=args.device
        )

    print(f"Generated {len(blendshapes)} frames of blendshapes")

    # Save results
    save_blendshapes(args.output, blendshapes, format=args.output_format)

    print("\nInference completed!")


if __name__ == '__main__':
    main()
