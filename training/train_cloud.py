"""
Cloud Training Script - EfficientNetB3 for Skin Lesion Classification
Optimized for quick training on GCP GPU VM (T4)
Dataset: HAM10000 (subset for fast training)

Author: Ghaninou Ayoub
Project: MD5 25-26 - Rattrapage Cloud Computing
"""

import os
import json
import time
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================================
# Configuration
# ============================================================================

CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
NUM_CLASSES = 7
IMG_SIZE = 224
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================================
# Dataset
# ============================================================================

class HAM10000Dataset(Dataset):
    """HAM10000 Skin Lesion Dataset"""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


# ============================================================================
# Model
# ============================================================================

def create_model(num_classes=NUM_CLASSES, pretrained=True):
    """Create EfficientNetB3 with custom classifier"""
    model = models.efficientnet_b3(
        weights=models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
    )

    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes)
    )

    return model


# ============================================================================
# Data Loading
# ============================================================================

def load_ham10000(data_dir, max_samples=None):
    """
    Load HAM10000 dataset.

    Expected structure:
    data_dir/
        HAM10000_metadata.csv
        images/
            ISIC_0024306.jpg
            ISIC_0024307.jpg
            ...
    """
    data_dir = Path(data_dir)

    # Load metadata
    metadata_path = data_dir / 'HAM10000_metadata.csv'
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {metadata_path}\n"
            "Download HAM10000 from: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000"
        )

    df = pd.read_csv(metadata_path)
    print(f"Total images in metadata: {len(df)}")

    # Find images directory
    images_dir = None
    for candidate in ['images', 'HAM10000_images', 'ham10000_images_part_1', '.']:
        candidate_dir = data_dir / candidate
        if candidate_dir.exists():
            images_dir = candidate_dir
            break

    if images_dir is None:
        # Try to find images in subdirectories
        jpg_files = list(data_dir.rglob('*.jpg'))
        if jpg_files:
            images_dir = jpg_files[0].parent
        else:
            raise FileNotFoundError(f"No images found in {data_dir}")

    print(f"Images directory: {images_dir}")

    # Map image IDs to file paths
    image_paths = []
    labels = []
    label_map = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    for _, row in df.iterrows():
        img_id = row['image_id']
        dx = row['dx']

        if dx not in label_map:
            continue

        # Try to find the image file
        img_path = None
        for ext in ['.jpg', '.png', '.jpeg']:
            candidate = images_dir / f"{img_id}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            # Search recursively
            found = list(data_dir.rglob(f"{img_id}.*"))
            if found:
                img_path = found[0]

        if img_path is not None:
            image_paths.append(str(img_path))
            labels.append(label_map[dx])

    print(f"Found {len(image_paths)} images with valid labels")

    # Subsample if requested (for faster training)
    if max_samples and max_samples < len(image_paths):
        indices = np.random.choice(len(image_paths), max_samples, replace=False)
        image_paths = [image_paths[i] for i in indices]
        labels = [labels[i] for i in indices]
        print(f"Subsampled to {max_samples} images")

    # Print class distribution
    unique, counts = np.unique(labels, return_counts=True)
    print("\nClass distribution:")
    for u, c in zip(unique, counts):
        print(f"  {CLASS_NAMES[u]}: {c} ({c/len(labels)*100:.1f}%)")

    return image_paths, labels


def get_transforms():
    """Get train and validation transforms"""
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


def get_weighted_sampler(labels):
    """Create weighted sampler for imbalanced classes"""
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True
    )
    return sampler


# ============================================================================
# Training
# ============================================================================

def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        if scaler:  # Mixed precision
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if (batch_idx + 1) % 20 == 0:
            print(f"    Batch {batch_idx+1}/{len(loader)} - "
                  f"Loss: {running_loss/(batch_idx+1):.4f} - "
                  f"Acc: {100.*correct/total:.1f}%")

    return running_loss / len(loader), 100. * correct / total


def validate(model, loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100. * correct / total
    avg_loss = running_loss / len(loader)

    return avg_loss, accuracy, all_preds, all_labels


def train(args):
    """Main training function"""
    print("=" * 60)
    print("EfficientNetB3 - Skin Lesion Classification")
    print("Cloud Training on GCP")
    print("=" * 60)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # Load data
    print(f"\nLoading data from: {args.data_dir}")
    image_paths, labels = load_ham10000(args.data_dir, max_samples=args.max_samples)

    # Split data
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, stratify=labels, random_state=SEED
    )
    print(f"\nTrain: {len(train_paths)} | Val: {len(val_paths)}")

    # Transforms and datasets
    train_transform, val_transform = get_transforms()
    train_dataset = HAM10000Dataset(train_paths, train_labels, train_transform)
    val_dataset = HAM10000Dataset(val_paths, val_labels, val_transform)

    # Weighted sampler for class imbalance
    sampler = get_weighted_sampler(np.array(train_labels))

    use_pin_memory = device.type == 'cuda'
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        sampler=sampler, num_workers=2, pin_memory=use_pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=2, pin_memory=use_pin_memory
    )

    # Model
    print("\nCreating EfficientNetB3 model...")
    model = create_model(NUM_CLASSES, pretrained=True)
    model = model.to(device)

    # Fine-tune entire model from the start (transfer learning with differential LR)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"All parameters trainable (full fine-tuning)")

    # Loss with class weights
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    class_weights = 1.0 / (class_counts + 1)
    class_weights = class_weights / class_weights.sum() * NUM_CLASSES
    criterion = nn.CrossEntropyLoss(
        weight=torch.FloatTensor(class_weights).to(device)
    )

    # Differential learning rates: lower for backbone, higher for classifier
    optimizer = optim.AdamW([
        {'params': model.features.parameters(), 'lr': args.lr * 0.1},
        {'params': model.classifier.parameters(), 'lr': args.lr},
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Mixed precision
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Training: {args.epochs} epochs (full fine-tuning)")
    print(f"{'='*60}")

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.1f}%")
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"  >> New best model saved! (Acc: {best_acc:.1f}%)")

    # ---- Final Evaluation ----
    print(f"\n{'='*60}")
    print("Final Evaluation")
    print(f"{'='*60}")

    # Load best model
    model.load_state_dict(torch.load(output_dir / 'best_model.pth'))
    val_loss, val_acc, all_preds, all_labels = validate(
        model, val_loader, criterion, device
    )

    # Classification report
    report = classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES,
        output_dict=True
    )
    report_text = classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES
    )

    print(f"\nBest Validation Accuracy: {best_acc:.1f}%")
    print(f"\nClassification Report:\n{report_text}")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print(f"\nConfusion Matrix:\n{cm}")

    # Training time
    total_time = time.time() - start_time
    print(f"\nTotal training time: {total_time/60:.1f} minutes")

    # ---- Save Results ----
    results = {
        'best_accuracy': best_acc,
        'final_val_accuracy': val_acc,
        'final_val_loss': val_loss,
        'total_epochs': args.epochs,
        'training_time_minutes': round(total_time / 60, 1),
        'device': str(device),
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'N/A',
        'max_samples': args.max_samples,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'model': 'EfficientNetB3',
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'history': history,
        'timestamp': datetime.utcnow().isoformat() + 'Z'
    }

    with open(output_dir / 'training_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Save model for deployment (full state + metadata)
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': CLASS_NAMES,
        'num_classes': NUM_CLASSES,
        'img_size': IMG_SIZE,
        'accuracy': best_acc,
        'architecture': 'efficientnet_b3'
    }, output_dir / 'model_deployment.pth')

    print(f"\nFiles saved to {output_dir}:")
    print(f"  - best_model.pth (weights only)")
    print(f"  - model_deployment.pth (weights + metadata)")
    print(f"  - training_results.json (metrics)")
    print(f"\nDone!")

    return best_acc


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train EfficientNetB3 on HAM10000')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to HAM10000 dataset directory')
    parser.add_argument('--output-dir', type=str, default='./model_output',
                        help='Output directory for model and results')
    parser.add_argument('--epochs', type=int, default=15,
                        help='Number of training epochs (default: 15)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Max samples to use (None = all)')

    args = parser.parse_args()
    train(args)
