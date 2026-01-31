"""
EfficientNet model for skin lesion classification
Using transfer learning with pre-trained weights
"""

import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet
from torchvision import models

class SkinLesionClassifier(nn.Module):
    """
    EfficientNet-based classifier for skin lesion classification

    Architecture:
    - Backbone: EfficientNetB3 (pre-trained on ImageNet)
    - Custom classifier head with dropout
    - 7 output classes
    """

    def __init__(self, num_classes=7, model_name='efficientnet-b3', pretrained=True, dropout=0.3):
        """
        Args:
            num_classes: Number of output classes (default: 7 for HAM10000)
            model_name: EfficientNet variant ('efficientnet-b0' to 'efficientnet-b7')
            pretrained: Whether to use ImageNet pre-trained weights
            dropout: Dropout rate before final layer
        """
        super(SkinLesionClassifier, self).__init__()

        self.model_name = model_name
        self.num_classes = num_classes

        # Load pre-trained EfficientNet
        if pretrained:
            self.backbone = EfficientNet.from_pretrained(model_name)
            print(f"✓ Loaded pre-trained {model_name} from ImageNet")
        else:
            self.backbone = EfficientNet.from_name(model_name)
            print(f"✓ Initialized {model_name} from scratch")

        # Get number of features from backbone
        in_features = self.backbone._fc.in_features

        # Replace classifier head with custom layers
        self.backbone._fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes)
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Initialize weights for newly added layers
        """
        for m in self.backbone._fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)

        Returns:
            Logits of shape (batch_size, num_classes)
        """
        return self.backbone(x)

    def freeze_backbone(self):
        """
        Freeze backbone layers for transfer learning
        Only train the classifier head
        """
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze classifier head
        for param in self.backbone._fc.parameters():
            param.requires_grad = True

        print("✓ Backbone frozen, only classifier head will be trained")

    def unfreeze_backbone(self):
        """
        Unfreeze all layers for fine-tuning
        """
        for param in self.backbone.parameters():
            param.requires_grad = True

        print("✓ All layers unfrozen for fine-tuning")

    def unfreeze_top_layers(self, num_blocks=2):
        """
        Unfreeze only the top N blocks for gradual fine-tuning

        Args:
            num_blocks: Number of top blocks to unfreeze
        """
        # First freeze all
        self.freeze_backbone()

        # Then unfreeze top blocks
        # EfficientNet has blocks named _blocks[0] to _blocks[N]
        total_blocks = len(self.backbone._blocks)
        blocks_to_unfreeze = max(0, total_blocks - num_blocks)

        for i in range(blocks_to_unfreeze, total_blocks):
            for param in self.backbone._blocks[i].parameters():
                param.requires_grad = True

        print(f"✓ Top {num_blocks} blocks unfrozen for gradual fine-tuning")

    def get_trainable_params(self):
        """
        Get number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self):
        """
        Get total number of parameters
        """
        return sum(p.numel() for p in self.parameters())

    def summary(self):
        """
        Print model summary
        """
        print("=" * 70)
        print(f"Model: {self.model_name}")
        print("=" * 70)
        print(f"Number of classes: {self.num_classes}")
        print(f"Total parameters: {self.get_total_params():,}")
        print(f"Trainable parameters: {self.get_trainable_params():,}")
        print(f"Non-trainable parameters: {self.get_total_params() - self.get_trainable_params():,}")
        print("=" * 70)

def create_model(model_name='efficientnet-b3', num_classes=7, pretrained=True):
    """
    Factory function to create model

    Args:
        model_name: Model architecture name
        num_classes: Number of output classes
        pretrained: Whether to use pre-trained weights

    Returns:
        model: SkinLesionClassifier instance
    """
    model = SkinLesionClassifier(
        num_classes=num_classes,
        model_name=model_name,
        pretrained=pretrained
    )

    model.summary()

    return model

class EnsembleModel(nn.Module):
    """
    Ensemble of multiple models for improved performance
    """

    def __init__(self, models):
        """
        Args:
            models: List of trained models
        """
        super(EnsembleModel, self).__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        """
        Forward pass with averaging

        Args:
            x: Input tensor

        Returns:
            Average predictions from all models
        """
        outputs = []
        for model in self.models:
            outputs.append(model(x))

        # Average logits
        output = torch.stack(outputs).mean(dim=0)
        return output

def load_model_checkpoint(checkpoint_path, num_classes=7, device='cuda'):
    """
    Load model from checkpoint

    Args:
        checkpoint_path: Path to checkpoint file
        num_classes: Number of classes
        device: Device to load model on

    Returns:
        model: Loaded model
        checkpoint: Full checkpoint dictionary
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Extract model name from checkpoint or use default
    model_name = checkpoint.get('model_name', 'efficientnet-b3')

    # Create model
    model = SkinLesionClassifier(
        num_classes=num_classes,
        model_name=model_name,
        pretrained=False
    )

    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"✓ Loaded model from {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Best accuracy: {checkpoint.get('best_accuracy', 0):.4f}")

    return model, checkpoint

if __name__ == '__main__':
    # Test model creation
    print("Testing model creation...\n")

    # Create model
    model = create_model(model_name='efficientnet-b3', num_classes=7)

    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224)

    print("\nTesting forward pass...")
    with torch.no_grad():
        output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")

    # Test freezing/unfreezing
    print("\nTesting layer freezing...")
    model.freeze_backbone()
    print(f"Trainable params after freezing: {model.get_trainable_params():,}")

    model.unfreeze_top_layers(num_blocks=2)
    print(f"Trainable params after partial unfreezing: {model.get_trainable_params():,}")

    model.unfreeze_backbone()
    print(f"Trainable params after full unfreezing: {model.get_trainable_params():,}")
