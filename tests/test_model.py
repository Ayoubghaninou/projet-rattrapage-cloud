"""
Unit tests for the skin lesion classification model
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.efficientnet_model import SkinLesionClassifier, create_model

class TestSkinLesionClassifier:
    """Test suite for SkinLesionClassifier model"""

    @pytest.fixture
    def model(self):
        """Create a model instance for testing"""
        return SkinLesionClassifier(
            num_classes=7,
            model_name='efficientnet-b3',
            pretrained=False,  # Don't download weights for tests
            dropout=0.3
        )

    def test_model_initialization(self, model):
        """Test that model initializes correctly"""
        assert model is not None
        assert model.num_classes == 7
        assert model.model_name == 'efficientnet-b3'

    def test_model_parameters(self, model):
        """Test model has expected number of parameters"""
        total_params = model.get_total_params()
        trainable_params = model.get_trainable_params()

        assert total_params > 0
        assert trainable_params > 0
        assert trainable_params <= total_params

    def test_forward_pass(self, model):
        """Test forward pass with dummy input"""
        batch_size = 4
        x = torch.randn(batch_size, 3, 224, 224)

        model.eval()
        with torch.no_grad():
            output = model(x)

        # Check output shape
        assert output.shape == (batch_size, 7)

        # Check output is not NaN
        assert not torch.isnan(output).any()

    def test_freeze_unfreeze(self, model):
        """Test freezing and unfreezing functionality"""
        # Initial state
        initial_trainable = model.get_trainable_params()

        # Freeze backbone
        model.freeze_backbone()
        frozen_trainable = model.get_trainable_params()

        # Should have fewer trainable parameters
        assert frozen_trainable < initial_trainable

        # Unfreeze
        model.unfreeze_backbone()
        unfrozen_trainable = model.get_trainable_params()

        # Should be back to initial
        assert unfrozen_trainable == initial_trainable

    def test_output_range(self, model):
        """Test that output values are in reasonable range"""
        batch_size = 2
        x = torch.randn(batch_size, 3, 224, 224)

        model.eval()
        with torch.no_grad():
            output = model(x)
            probabilities = torch.softmax(output, dim=1)

        # Probabilities should sum to 1
        prob_sums = probabilities.sum(dim=1)
        assert torch.allclose(prob_sums, torch.ones(batch_size), atol=1e-6)

        # Each probability should be between 0 and 1
        assert (probabilities >= 0).all()
        assert (probabilities <= 1).all()

    def test_gradient_flow(self, model):
        """Test that gradients flow correctly"""
        # Create dummy data
        x = torch.randn(2, 3, 224, 224)
        y = torch.tensor([0, 1])

        # Forward pass
        output = model(x)
        loss = nn.CrossEntropyLoss()(output, y)

        # Backward pass
        loss.backward()

        # Check that gradients exist for classifier head
        for name, param in model.named_parameters():
            if 'fc' in name and param.requires_grad:
                assert param.grad is not None
                assert not torch.isnan(param.grad).any()

    def test_batch_sizes(self, model):
        """Test model with different batch sizes"""
        model.eval()

        for batch_size in [1, 8, 16, 32]:
            x = torch.randn(batch_size, 3, 224, 224)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (batch_size, 7)

    def test_device_compatibility(self, model):
        """Test model works on CPU (and GPU if available)"""
        x = torch.randn(2, 3, 224, 224)

        # CPU
        model_cpu = model.to('cpu')
        x_cpu = x.to('cpu')

        with torch.no_grad():
            output_cpu = model_cpu(x_cpu)
        assert output_cpu.device.type == 'cpu'

        # GPU (if available)
        if torch.cuda.is_available():
            model_gpu = model.to('cuda')
            x_gpu = x.to('cuda')

            with torch.no_grad():
                output_gpu = model_gpu(x_gpu)
            assert output_gpu.device.type == 'cuda'


class TestModelFactory:
    """Test model creation factory function"""

    def test_create_model(self):
        """Test create_model factory function"""
        model = create_model(
            model_name='efficientnet-b3',
            num_classes=7,
            pretrained=False
        )

        assert model is not None
        assert isinstance(model, SkinLesionClassifier)
        assert model.num_classes == 7


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
