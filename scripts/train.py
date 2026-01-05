"""
Training script for Landmark-to-Blendshape Transformer.

Supports:
- Multi-GPU training
- Mixed precision training (FP16) for RTX 4080
- TensorBoard logging
- Checkpointing and resuming
- Early stopping
- Learning rate scheduling
"""

import os
import sys
import argparse
import yaml
from pathlib import Path
from typing import Dict, Optional
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import create_model, LandmarkBlendshapeTransformer
from src.loss import CombinedBlendshapeLoss
from src.data import create_dataloaders
from src.utils import MetricsTracker, compute_all_metrics


class Trainer:
    """
    Trainer class for Landmark-to-Blendshape Transformer.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Create output directories
        self.output_dir = Path(config['training']['output_dir'])
        self.checkpoint_dir = self.output_dir / 'checkpoints'
        self.log_dir = self.output_dir / 'logs'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Initialize model
        print("Creating model...")
        self.model = create_model(config['model'])
        self.model.to(self.device)
        print(f"Model created with {self.model.get_num_parameters():,} parameters")
        print(f"Model size: {self.model.get_model_size_mb():.2f} MB")

        # Initialize loss function
        print("Creating loss function...")
        self.criterion = CombinedBlendshapeLoss(**config['loss'])

        # Initialize optimizer
        self.optimizer = self._create_optimizer()

        # Initialize learning rate scheduler
        self.scheduler = self._create_scheduler()

        # Mixed precision training
        self.use_amp = config['training'].get('use_amp', True)
        self.scaler = GradScaler() if self.use_amp else None

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0

        # TensorBoard writer
        self.writer = SummaryWriter(log_dir=self.log_dir)

        # Load dataloaders
        print("Loading datasets...")
        self.train_loader, self.val_loader = create_dataloaders(
            train_path=config['data']['train_path'],
            val_path=config['data']['val_path'],
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            seq_len=config['model']['seq_len'],
            augment_train=config['data'].get('augment_train', True),
            data_format=config['data'].get('format', 'hdf5')
        )
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")

    def _create_optimizer(self) -> optim.Optimizer:
        """
        Create optimizer based on config.
        """
        opt_config = self.config['optimizer']
        opt_type = opt_config['type'].lower()

        if opt_type == 'adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=opt_config['lr'],
                weight_decay=opt_config.get('weight_decay', 0.0),
                betas=opt_config.get('betas', (0.9, 0.999))
            )
        elif opt_type == 'adamw':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=opt_config['lr'],
                weight_decay=opt_config.get('weight_decay', 0.01),
                betas=opt_config.get('betas', (0.9, 0.999))
            )
        elif opt_type == 'sgd':
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=opt_config['lr'],
                momentum=opt_config.get('momentum', 0.9),
                weight_decay=opt_config.get('weight_decay', 0.0)
            )
        else:
            raise ValueError(f"Unknown optimizer type: {opt_type}")

        return optimizer

    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """
        Create learning rate scheduler based on config.
        """
        if 'scheduler' not in self.config:
            return None

        sched_config = self.config['scheduler']
        sched_type = sched_config['type'].lower()

        if sched_type == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=sched_config['step_size'],
                gamma=sched_config.get('gamma', 0.1)
            )
        elif sched_type == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=sched_config.get('T_max', 100),
                eta_min=sched_config.get('eta_min', 0.0)
            )
        elif sched_type == 'reduce_on_plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=sched_config.get('factor', 0.5),
                patience=sched_config.get('patience', 10),
                verbose=True
            )
        else:
            return None

        return scheduler

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        metrics_tracker = MetricsTracker()

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, batch in enumerate(progress_bar):
            # Move data to device
            landmarks = batch['landmarks'].to(self.device)
            targets = batch['blendshapes'].to(self.device)
            style_labels = batch.get('style_label', None)
            if style_labels is not None:
                style_labels = style_labels.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model(landmarks, style_level=style_labels)
                    predictions = outputs['blendshapes']
                    loss_dict = self.criterion(predictions, targets, return_components=True)
                    loss = loss_dict['total']

                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(landmarks, style_level=style_labels)
                predictions = outputs['blendshapes']
                loss_dict = self.criterion(predictions, targets, return_components=True)
                loss = loss_dict['total']

                # Backward pass
                loss.backward()
                self.optimizer.step()

            # Update metrics
            batch_metrics = {
                'loss': loss.item(),
                'recon_loss': loss_dict['reconstruction'].item(),
                'sym_loss': loss_dict['symmetry'].item(),
                'smooth_loss': loss_dict['smoothing'].item()
            }
            metrics_tracker.update(batch_metrics, count=landmarks.size(0))

            # Update progress bar
            progress_bar.set_postfix({'loss': f"{loss.item():.6f}"})

        return metrics_tracker.compute_average()

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate on validation set.

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        metrics_tracker = MetricsTracker()

        for batch in tqdm(self.val_loader, desc="Validation"):
            # Move data to device
            landmarks = batch['landmarks'].to(self.device)
            targets = batch['blendshapes'].to(self.device)
            style_labels = batch.get('style_label', None)
            if style_labels is not None:
                style_labels = style_labels.to(self.device)

            # Forward pass
            outputs = self.model(landmarks, style_level=style_labels)
            predictions = outputs['blendshapes']

            # Compute loss
            loss_dict = self.criterion(predictions, targets, return_components=True)

            # Compute additional metrics
            eval_metrics = compute_all_metrics(predictions, targets)
            eval_metrics['loss'] = loss_dict['total'].item()

            metrics_tracker.update(eval_metrics, count=landmarks.size(0))

        return metrics_tracker.compute_average()

    def save_checkpoint(self, filename: str, is_best: bool = False):
        """
        Save model checkpoint.

        Args:
            filename: Checkpoint filename
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        checkpoint_path = self.checkpoint_dir / filename
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"Best model saved: {best_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"Checkpoint loaded: {checkpoint_path}")
        print(f"Resuming from epoch {self.current_epoch}")

    def train(self):
        """
        Main training loop.
        """
        num_epochs = self.config['training']['num_epochs']
        early_stopping_patience = self.config['training'].get('early_stopping_patience', 20)
        save_interval = self.config['training'].get('save_interval', 5)

        print(f"\nStarting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {self.use_amp}")
        print("-" * 80)

        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch

            # Train for one epoch
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Log metrics
            for key, value in train_metrics.items():
                self.writer.add_scalar(f'train/{key}', value, epoch)

            for key, value in val_metrics.items():
                self.writer.add_scalar(f'val/{key}', value, epoch)

            self.writer.add_scalar('lr', self.optimizer.param_groups[0]['lr'], epoch)

            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train - {MetricsTracker().get_summary_string() or train_metrics}")
            print(f"Val - {MetricsTracker().get_summary_string() or val_metrics}")

            # Update learning rate scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()

            # Check for improvement
            current_val_loss = val_metrics['loss']
            if current_val_loss < self.best_val_loss:
                self.best_val_loss = current_val_loss
                self.epochs_without_improvement = 0
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth', is_best=True)
            else:
                self.epochs_without_improvement += 1

            # Regular checkpoint saving
            if (epoch + 1) % save_interval == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth')

            # Early stopping
            if self.epochs_without_improvement >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                print(f"Best validation loss: {self.best_val_loss:.6f}")
                break

        print("\nTraining completed!")
        print(f"Best validation loss: {self.best_val_loss:.6f}")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train Landmark-to-Blendshape Transformer')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Create trainer
    trainer = Trainer(config)

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Start training
    trainer.train()


if __name__ == '__main__':
    main()
