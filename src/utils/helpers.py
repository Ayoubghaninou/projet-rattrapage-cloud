"""
Utility helper functions for the ML platform
"""

import hashlib
import torch
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple
import json
from pathlib import Path


def calculate_image_hash(image_bytes: bytes) -> str:
    """
    Calculate SHA-256 hash of image bytes

    Args:
        image_bytes: Raw image bytes

    Returns:
        Hexadecimal hash string
    """
    return hashlib.sha256(image_bytes).hexdigest()


def get_device(prefer_gpu: bool = True) -> torch.device:
    """
    Get the best available device (GPU or CPU)

    Args:
        prefer_gpu: Whether to prefer GPU if available

    Returns:
        torch.device
    """
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    return device


def format_timestamp(dt: datetime = None) -> str:
    """
    Format datetime to ISO 8601 string

    Args:
        dt: Datetime object (default: now)

    Returns:
        ISO formatted string
    """
    if dt is None:
        dt = datetime.utcnow()
    return dt.isoformat() + 'Z'


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                     y_proba: np.ndarray = None) -> Dict:
    """
    Calculate classification metrics

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities (optional)

    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_recall_fscore_support,
        confusion_matrix,
        roc_auc_score
    )

    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
    }

    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )

    metrics.update({
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
    })

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()

    # AUC-ROC if probabilities provided
    if y_proba is not None:
        try:
            num_classes = y_proba.shape[1]
            auc_scores = []

            for i in range(num_classes):
                y_true_binary = (y_true == i).astype(int)
                y_score = y_proba[:, i]
                auc = roc_auc_score(y_true_binary, y_score)
                auc_scores.append(float(auc))

            metrics['auc_roc_per_class'] = auc_scores
            metrics['auc_roc_mean'] = float(np.mean(auc_scores))
        except:
            pass

    return metrics


def save_json(data: Dict, filepath: Path or str):
    """
    Save dictionary to JSON file

    Args:
        data: Dictionary to save
        filepath: Output file path
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: Path or str) -> Dict:
    """
    Load dictionary from JSON file

    Args:
        filepath: Input file path

    Returns:
        Loaded dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def set_random_seed(seed: int = 42):
    """
    Set random seed for reproducibility

    Args:
        seed: Random seed value
    """
    import random
    import os

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)

    print(f"Random seed set to {seed}")


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """
    Count model parameters

    Args:
        model: PyTorch model

    Returns:
        (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return total, trainable


def format_time(seconds: float) -> str:
    """
    Format seconds to human-readable time

    Args:
        seconds: Time in seconds

    Returns:
        Formatted string (e.g., "2h 30m 15s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def format_bytes(bytes: int) -> str:
    """
    Format bytes to human-readable size

    Args:
        bytes: Size in bytes

    Returns:
        Formatted string (e.g., "48.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes < 1024.0:
            return f"{bytes:.1f} {unit}"
        bytes /= 1024.0


class AverageMeter:
    """
    Computes and stores the average and current value
    Useful for tracking metrics during training
    """

    def __init__(self, name: str = ''):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


def get_class_names() -> List[str]:
    """
    Get skin lesion class names

    Returns:
        List of class names
    """
    return ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']


def get_class_info() -> Dict:
    """
    Get detailed class information

    Returns:
        Dictionary with class info
    """
    return {
        'akiec': {
            'name': 'Actinic keratosis',
            'risk': 'Pre-malignant',
            'description': 'Precancerous lesion due to sun exposure'
        },
        'bcc': {
            'name': 'Basal cell carcinoma',
            'risk': 'Malignant',
            'description': 'Most common skin cancer, slow-growing'
        },
        'bkl': {
            'name': 'Benign keratosis',
            'risk': 'Benign',
            'description': 'Non-cancerous skin growth'
        },
        'df': {
            'name': 'Dermatofibroma',
            'risk': 'Benign',
            'description': 'Benign fibrous nodule'
        },
        'mel': {
            'name': 'Melanoma',
            'risk': 'Malignant',
            'description': 'Most aggressive skin cancer'
        },
        'nv': {
            'name': 'Melanocytic nevus',
            'risk': 'Benign',
            'description': 'Common mole, usually harmless'
        },
        'vasc': {
            'name': 'Vascular lesion',
            'risk': 'Benign',
            'description': 'Blood vessel-related lesion'
        }
    }


if __name__ == '__main__':
    # Test utilities
    print("Testing utility functions...")

    # Test device
    device = get_device()
    print(f"Device: {device}")

    # Test timestamp
    ts = format_timestamp()
    print(f"Timestamp: {ts}")

    # Test time formatting
    print(f"Time: {format_time(7285)}") # 2h 1m 25s

    # Test bytes formatting
    print(f"Size: {format_bytes(51200000)}") # 48.8 MB

    # Test class names
    print(f"Classes: {get_class_names()}")

    print("\n✓ All utilities working!")
