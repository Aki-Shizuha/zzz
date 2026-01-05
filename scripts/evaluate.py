"""
Evaluation script for trained Landmark-to-Blendshape Transformer.
"""

import os
import sys
import argparse
import yaml
from pathlib import Path
import json

import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import create_model
from src.data import LandmarkBlendshapeDataset
from torch.utils.data import DataLoader
from src.utils import compute_all_metrics, compute_per_blendshape_error


def evaluate_model(model, dataloader, device):
    """
    Evaluate model on a dataset.

    Args:
        model: Trained model
        dataloader: DataLoader for evaluation
        device: Device to run on

    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            landmarks = batch['landmarks'].to(device)
            targets = batch['blendshapes'].to(device)
            style_labels = batch.get('style_label', None)
            if style_labels is not None:
                style_labels = style_labels.to(device)

            # Forward pass
            outputs = model(landmarks, style_level=style_labels)
            predictions = outputs['blendshapes']

            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())

    # Concatenate all predictions
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Compute metrics
    metrics = compute_all_metrics(all_predictions, all_targets)

    # Compute per-blendshape errors
    per_bs_mae = compute_per_blendshape_error(all_predictions, all_targets, metric='mae')
    per_bs_rmse = compute_per_blendshape_error(all_predictions, all_targets, metric='rmse')

    return metrics, per_bs_mae, per_bs_rmse, all_predictions, all_targets


def plot_per_blendshape_errors(errors, title, output_path):
    """
    Plot per-blendshape errors as a bar chart.
    """
    plt.figure(figsize=(15, 6))
    plt.bar(range(len(errors)), errors.numpy())
    plt.xlabel('Blendshape Index')
    plt.ylabel('Error')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_predictions_vs_targets(predictions, targets, num_samples=5, output_path='predictions.png'):
    """
    Plot sample predictions vs targets.
    """
    num_blendshapes = predictions.shape[-1]
    num_samples = min(num_samples, predictions.shape[0])

    fig, axes = plt.subplots(num_samples, 1, figsize=(15, 3 * num_samples))
    if num_samples == 1:
        axes = [axes]

    for i in range(num_samples):
        # Take first frame of sequence
        pred = predictions[i, 0, :].numpy()
        target = targets[i, 0, :].numpy()

        x = np.arange(num_blendshapes)
        width = 0.35

        axes[i].bar(x - width/2, target, width, label='Target', alpha=0.7)
        axes[i].bar(x + width/2, pred, width, label='Prediction', alpha=0.7)
        axes[i].set_xlabel('Blendshape Index')
        axes[i].set_ylabel('Weight')
        axes[i].set_title(f'Sample {i+1}')
        axes[i].legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Evaluate Landmark-to-Blendshape Transformer')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data', type=str, required=True, help='Path to evaluation data')
    parser.add_argument('--output_dir', type=str, default='eval_results', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--data_format', type=str, default='hdf5', help='Data format')
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Create model
    config = checkpoint['config']
    model = create_model(config['model'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Model loaded successfully")
    print(f"Model parameters: {model.get_num_parameters():,}")

    # Load data
    print(f"Loading data from {args.data}")
    dataset = LandmarkBlendshapeDataset(
        args.data,
        seq_len=config['model'].get('seq_len', 15),
        data_format=args.data_format,
        augment=False,
        normalize=True
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"Dataset loaded: {len(dataset)} samples")

    # Evaluate
    print("\nEvaluating model...")
    metrics, per_bs_mae, per_bs_rmse, predictions, targets = evaluate_model(
        model, dataloader, device
    )

    # Print metrics
    print("\n" + "="*80)
    print("Evaluation Results:")
    print("="*80)
    for key, value in metrics.items():
        print(f"{key:25s}: {value:.6f}")
    print("="*80)

    # Save metrics to JSON
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    # Save per-blendshape errors
    np.save(output_dir / 'per_blendshape_mae.npy', per_bs_mae.numpy())
    np.save(output_dir / 'per_blendshape_rmse.npy', per_bs_rmse.numpy())

    # Plot per-blendshape errors
    plot_per_blendshape_errors(
        per_bs_mae,
        'Per-Blendshape MAE',
        output_dir / 'per_blendshape_mae.png'
    )
    plot_per_blendshape_errors(
        per_bs_rmse,
        'Per-Blendshape RMSE',
        output_dir / 'per_blendshape_rmse.png'
    )
    print(f"Per-blendshape error plots saved to {output_dir}")

    # Plot sample predictions
    plot_predictions_vs_targets(
        predictions,
        targets,
        num_samples=5,
        output_path=output_dir / 'sample_predictions.png'
    )
    print(f"Sample predictions plot saved to {output_dir}")

    print("\nEvaluation completed!")


if __name__ == '__main__':
    main()
