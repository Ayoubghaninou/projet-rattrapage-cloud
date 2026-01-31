"""
Training script for skin lesion classification model
Includes: training loop, validation, metrics, checkpointing, tensorboard logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

import numpy as np
from pathlib import Path
from tqdm import tqdm
import time
from datetime import datetime
import json

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, roc_auc_score
)

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.efficientnet_model import create_model
from src.data.preprocessing import get_data_loaders, CLASS_NAMES

class Trainer:
    """
    Trainer class for skin lesion classification
    """

    def __init__(self, config):
        """
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print("=" * 70)
        print("INITIALIZING TRAINER")
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Mixed precision: {config.get('mixed_precision', True)}")
        print(f"Model: {config['model_name']}")
        print(f"Batch size: {config['batch_size']}")
        print(f"Learning rate: {config['learning_rate']}")
        print("=" * 70)

        # Create model
        self.model = create_model(
            model_name=config['model_name'],
            num_classes=config['num_classes'],
            pretrained=True
        )
        self.model.to(self.device)

        # Freeze backbone initially if transfer learning
        if config.get('transfer_learning', True):
            self.model.freeze_backbone()

        # Get data loaders
        self.train_loader, self.val_loader, self.test_loader = get_data_loaders(
            data_dir=config['data_dir'],
            batch_size=config['batch_size'],
            num_workers=config.get('num_workers', 4)
        )

        # Calculate class weights for handling imbalance
        if config.get('use_class_weights', True):
            class_weights = self.train_loader.dataset.get_class_weights()
            class_weights = class_weights.to(self.device)
            print(f"\nUsing class weights: {class_weights}")
        else:
            class_weights = None

        # Loss function
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.01)
        )

        # Learning rate scheduler
        if config.get('scheduler', 'cosine') == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=config['epochs'],
                eta_min=config.get('min_lr', 1e-6)
            )
        else:
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=5,
                verbose=True
            )

        # Mixed precision training
        self.use_amp = config.get('mixed_precision', True) and self.device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None

        # Tracking
        self.current_epoch = 0
        self.best_accuracy = 0.0
        self.best_f1 = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

        # Setup directories
        self.setup_directories()

        # TensorBoard
        self.writer = SummaryWriter(log_dir=self.log_dir)

        # Save config
        with open(self.checkpoint_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)

    def setup_directories(self):
        """Create necessary directories"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.run_name = f"{self.config['model_name']}_{timestamp}"

        self.checkpoint_dir = Path('checkpoints') / self.run_name
        self.log_dir = Path('logs') / self.run_name

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nCheckpoint directory: {self.checkpoint_dir}")
        print(f"Log directory: {self.log_dir}")

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()

        running_loss = 0.0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch+1}/{self.config["epochs"]}')

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

            # Track metrics
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{running_loss/(batch_idx+1):.4f}'
            })

        # Calculate epoch metrics
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)

        return epoch_loss, epoch_acc

    @torch.no_grad()
    def validate(self):
        """Validate the model"""
        self.model.eval()

        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        for images, labels in tqdm(self.val_loader, desc='Validation'):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            # Track metrics
            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        # Calculate metrics
        val_loss = running_loss / len(self.val_loader)
        val_acc = accuracy_score(all_labels, all_preds)

        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted'
        )

        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)

        # AUC-ROC (one-vs-rest)
        try:
            all_probs = np.array(all_probs)
            auc_scores = []
            for i in range(self.config['num_classes']):
                y_true_binary = (np.array(all_labels) == i).astype(int)
                y_score = all_probs[:, i]
                auc = roc_auc_score(y_true_binary, y_score)
                auc_scores.append(auc)
            mean_auc = np.mean(auc_scores)
        except:
            mean_auc = 0.0

        metrics = {
            'loss': val_loss,
            'accuracy': val_acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': mean_auc,
            'confusion_matrix': cm
        }

        return metrics

    def save_checkpoint(self, metrics, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_name': self.config['model_name'],
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_accuracy': self.best_accuracy,
            'best_f1': self.best_f1,
            'metrics': metrics,
            'config': self.config
        }

        # Save last checkpoint
        last_path = self.checkpoint_dir / 'last_checkpoint.pth'
        torch.save(checkpoint, last_path)

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model with accuracy: {metrics['accuracy']:.4f}")

    def log_metrics(self, train_loss, train_acc, val_metrics):
        """Log metrics to TensorBoard"""
        epoch = self.current_epoch

        # Scalars
        self.writer.add_scalar('Loss/train', train_loss, epoch)
        self.writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
        self.writer.add_scalar('Accuracy/train', train_acc, epoch)
        self.writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
        self.writer.add_scalar('F1/val', val_metrics['f1'], epoch)
        self.writer.add_scalar('AUC/val', val_metrics['auc'], epoch)
        self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)

        # Confusion matrix as image (simplified)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(val_metrics['confusion_matrix'], cmap='Blues')
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
        ax.set_yticklabels(CLASS_NAMES)
        plt.colorbar(im, ax=ax)
        ax.set_title(f'Confusion Matrix - Epoch {epoch+1}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')

        self.writer.add_figure('Confusion_Matrix', fig, epoch)
        plt.close(fig)

    def train(self):
        """Main training loop"""
        print("\n" + "=" * 70)
        print("STARTING TRAINING")
        print("=" * 70)

        start_time = time.time()
        patience_counter = 0
        early_stopping_patience = self.config.get('early_stopping_patience', 15)

        for epoch in range(self.config['epochs']):
            self.current_epoch = epoch

            # Train
            train_loss, train_acc = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Update learning rate
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_metrics['accuracy'])
            else:
                self.scheduler.step()

            # Log metrics
            self.log_metrics(train_loss, train_acc, val_metrics)

            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"  Val F1: {val_metrics['f1']:.4f} | Val AUC: {val_metrics['auc']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            # Check if best model
            is_best = val_metrics['accuracy'] > self.best_accuracy
            if is_best:
                self.best_accuracy = val_metrics['accuracy']
                self.best_f1 = val_metrics['f1']
                patience_counter = 0
            else:
                patience_counter += 1

            # Save checkpoint
            self.save_checkpoint(val_metrics, is_best=is_best)

            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\n✗ Early stopping triggered after {epoch+1} epochs")
                break

            # Unfreeze backbone after N epochs if transfer learning
            if (self.config.get('transfer_learning', True) and
                epoch == self.config.get('unfreeze_epoch', 10)):
                print("\n✓ Unfreezing backbone for fine-tuning")
                self.model.unfreeze_backbone()
                # Reduce learning rate for fine-tuning
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.config['learning_rate'] * 0.1

        # Training complete
        total_time = time.time() - start_time
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Total training time: {total_time/3600:.2f} hours")
        print(f"Best validation accuracy: {self.best_accuracy:.4f}")
        print(f"Best validation F1-score: {self.best_f1:.4f}")
        print(f"Model saved to: {self.checkpoint_dir}")

        self.writer.close()

        # Test evaluation
        print("\n" + "=" * 70)
        print("EVALUATING ON TEST SET")
        print("=" * 70)
        self.evaluate_test_set()

    @torch.no_grad()
    def evaluate_test_set(self):
        """Evaluate on test set with detailed metrics"""
        # Load best model
        best_model_path = self.checkpoint_dir / 'best_model.pth'
        checkpoint = torch.load(best_model_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        all_preds = []
        all_labels = []
        all_probs = []

        for images, labels in tqdm(self.test_loader, desc='Testing'):
            images = images.to(self.device)
            labels = labels.to(self.device)

            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        # Calculate metrics
        test_acc = accuracy_score(all_labels, all_preds)

        print(f"\nTest Accuracy: {test_acc:.4f}")
        print("\nClassification Report:")
        print(classification_report(
            all_labels, all_preds,
            target_names=CLASS_NAMES,
            digits=4
        ))

        # Save test results
        test_results = {
            'accuracy': float(test_acc),
            'classification_report': classification_report(
                all_labels, all_preds,
                target_names=CLASS_NAMES,
                output_dict=True
            ),
            'confusion_matrix': confusion_matrix(all_labels, all_preds).tolist()
        }

        with open(self.checkpoint_dir / 'test_results.json', 'w') as f:
            json.dump(test_results, f, indent=2)

        print(f"\n✓ Test results saved to: {self.checkpoint_dir}/test_results.json")

def main():
    """Main execution"""
    import argparse

    parser = argparse.ArgumentParser(description='Train skin lesion classifier')
    parser.add_argument('--data-dir', type=str, default='./data',
                      help='Path to data directory')
    parser.add_argument('--model', type=str, default='efficientnet-b3',
                      choices=['efficientnet-b0', 'efficientnet-b3', 'efficientnet-b5'],
                      help='Model architecture')
    parser.add_argument('--batch-size', type=int, default=32,
                      help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                      help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                      help='Learning rate')
    parser.add_argument('--no-amp', action='store_true',
                      help='Disable mixed precision training')

    args = parser.parse_args()

    # Configuration
    config = {
        'data_dir': args.data_dir,
        'model_name': args.model,
        'num_classes': 7,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'weight_decay': 0.01,
        'mixed_precision': not args.no_amp,
        'use_class_weights': True,
        'transfer_learning': True,
        'unfreeze_epoch': 10,
        'scheduler': 'cosine',
        'min_lr': 1e-6,
        'early_stopping_patience': 15,
        'num_workers': 4
    }

    # Create trainer and train
    trainer = Trainer(config)
    trainer.train()

if __name__ == '__main__':
    main()
