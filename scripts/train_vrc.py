"""
Training script for VRC Unified Expressions model.

Supports:
- Unified Expressions (142 parameters)
- Multi-angle training data
- Tongue detector
- Iris tracking
- Mixed precision training on RTX 4080
"""

import os
import sys
import argparse
import yaml
from pathlib import Path
from typing import Dict

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.vrc_transformer import create_vrc_model
from src.loss.vrc_losses import VRCUnifiedExpressionLoss, TongueActivationLoss
from src.data import create_dataloaders
from src.utils import MetricsTracker


class VRCTrainer:
    """
    Trainer for VRC Unified Expressions model.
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
        print("Creating VRC model...")
        self.model = create_vrc_model(config['model'])
        self.model.to(self.device)
        print(f"Model created with {self.model.get_num_parameters():,} parameters")
        print(f"Model size: {self.model.get_model_size_mb():.2f} MB")

        # Initialize loss functions
        print("Creating loss functions...")
        self.main_criterion = VRCUnifiedExpressionLoss(**config['loss'])

        if config['model'].get('use_tongue_detector', True):
            self.tongue_criterion = TongueActivationLoss()
        else:
            self.tongue_criterion = None

        # Initialize optimizer
        self.optimizer = self._create_optimizer()

        # Initialize scheduler
        self.scheduler = self._create_scheduler()

        # Mixed precision
        self.use_amp = config['training'].get('use_amp', True)
        self.scaler = GradScaler() if self.use_amp else None

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0

        # TensorBoard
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
        """Create optimizer."""
        opt_config = self.config['optimizer']
        opt_type = opt_config['type'].lower()

        if opt_type == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=opt_config['lr'],
                weight_decay=opt_config.get('weight_decay', 0.02),
                betas=opt_config.get('betas', (0.9, 0.999))
            )
        elif opt_type == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=opt_config['lr'],
                weight_decay=opt_config.get('weight_decay', 0.0)
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_type}")

    def _create_scheduler(self):
        """Create learning rate scheduler."""
        if 'scheduler' not in self.config:
            return None

        sched_config = self.config['scheduler']
        sched_type = sched_config['type'].lower()

        if sched_type == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=sched_config.get('T_max', 150),
                eta_min=sched_config.get('eta_min', 1e-6)
            )
        elif sched_type == 'reduce_on_plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=sched_config.get('factor', 0.5),
                patience=sched_config.get('patience', 10)
            )
        else:
            return None

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        metrics_tracker = MetricsTracker()

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch in progress_bar:
            # Move data to device
            landmarks = batch['landmarks'].to(self.device)
            targets = batch['blendshapes'].to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model(
                        landmarks,
                        return_auxiliary=True
                    )
                    predictions = outputs['unified_expressions']

                    # Main loss
                    loss_dict = self.main_criterion(
                        predictions, targets, return_components=True
                    )
                    total_loss = loss_dict['total']

                    # Tongue activation loss (if available)
                    if self.tongue_criterion and 'tongue_activation' in outputs:
                        # Create binary labels based on target tongue parameters
                        tongue_target = (targets[..., 48:66].sum(dim=-1, keepdim=True) > 0.1).float()
                        tongue_loss = self.tongue_criterion(
                            outputs['tongue_activation'],
                            tongue_target
                        )
                        total_loss = total_loss + 0.3 * tongue_loss

                # Backward with gradient scaling
                self.scaler.scale(total_loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(landmarks, return_auxiliary=True)
                predictions = outputs['unified_expressions']

                loss_dict = self.main_criterion(
                    predictions, targets, return_components=True
                )
                total_loss = loss_dict['total']

                if self.tongue_criterion and 'tongue_activation' in outputs:
                    tongue_target = (targets[..., 48:66].sum(dim=-1, keepdim=True) > 0.1).float()
                    tongue_loss = self.tongue_criterion(
                        outputs['tongue_activation'],
                        tongue_target
                    )
                    total_loss = total_loss + 0.3 * tongue_loss

                total_loss.backward()
                self.optimizer.step()

            # Update metrics
            batch_metrics = {
                'loss': total_loss.item(),
                'recon': loss_dict['reconstruction'].item(),
                'sym': loss_dict['symmetry'].item(),
                'smooth': loss_dict['smoothing'].item(),
                'tongue': loss_dict.get('tongue', torch.tensor(0.0)).item(),
                'gaze': loss_dict.get('gaze', torch.tensor(0.0)).item()
            }
            metrics_tracker.update(batch_metrics, count=landmarks.size(0))

            progress_bar.set_postfix({'loss': f"{total_loss.item():.6f}"})

        return metrics_tracker.compute_average()

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate on validation set."""
        self.model.eval()
        metrics_tracker = MetricsTracker()

        for batch in tqdm(self.val_loader, desc="Validation"):
            landmarks = batch['landmarks'].to(self.device)
            targets = batch['blendshapes'].to(self.device)

            # Forward pass
            outputs = self.model(landmarks)
            predictions = outputs['unified_expressions']

            # Compute loss
            loss_dict = self.main_criterion(
                predictions, targets, return_components=True
            )

            metrics_tracker.update(
                {'loss': loss_dict['total'].item()},
                count=landmarks.size(0)
            )

        return metrics_tracker.compute_average()

    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save checkpoint."""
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
            best_path = self.checkpoint_dir / 'best_vrc_model.pth'
            torch.save(checkpoint, best_path)
            print(f"Best model saved: {best_path}")

    def train(self):
        """Main training loop."""
        num_epochs = self.config['training']['num_epochs']
        early_stopping_patience = self.config['training'].get('early_stopping_patience', 25)
        save_interval = self.config['training'].get('save_interval', 5)

        print(f"\nStarting VRC training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {self.use_amp}")
        print("-" * 80)

        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Log metrics
            for key, value in train_metrics.items():
                self.writer.add_scalar(f'train/{key}', value, epoch)

            for key, value in val_metrics.items():
                self.writer.add_scalar(f'val/{key}', value, epoch)

            self.writer.add_scalar('lr', self.optimizer.param_groups[0]['lr'], epoch)

            # Print summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train - loss: {train_metrics['loss']:.6f}")
            print(f"Val - loss: {val_metrics['loss']:.6f}")

            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()

            # Check improvement
            current_val_loss = val_metrics['loss']
            if current_val_loss < self.best_val_loss:
                self.best_val_loss = current_val_loss
                self.epochs_without_improvement = 0
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth', is_best=True)
            else:
                self.epochs_without_improvement += 1

            # Regular checkpoint
            if (epoch + 1) % save_interval == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth')

            # Early stopping
            if self.epochs_without_improvement >= early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

        print("\nVRC training completed!")
        print(f"Best validation loss: {self.best_val_loss:.6f}")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train VRC Unified Expressions model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Create trainer
    trainer = VRCTrainer(config)

    # Resume if specified
    if args.resume:
        checkpoint = torch.load(args.resume)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        trainer.current_epoch = checkpoint['epoch']
        print(f"Resumed from epoch {trainer.current_epoch}")

    # Train
    trainer.train()


if __name__ == '__main__':
    main()
