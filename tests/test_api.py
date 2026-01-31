"""
Unit tests for the FastAPI application
"""

import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys
import io
from PIL import Image

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Note: This test file assumes the API is available
# For actual testing, you would need to mock the model loading

@pytest.fixture
def client():
    """Create a test client"""
    # This would normally import your FastAPI app
    # from src.api.app import app
    # return TestClient(app)
    pytest.skip("API tests require full environment setup")


def test_root_endpoint(client):
    """Test root endpoint returns basic info"""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_endpoint(client):
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert "status" in data
    assert "timestamp" in data
    assert "model_loaded" in data


def test_predict_endpoint_no_file(client):
    """Test predict endpoint without file"""
    response = client.post("/predict")
    assert response.status_code == 422  # Unprocessable entity


def test_predict_endpoint_with_image(client):
    """Test predict endpoint with valid image"""
    # Create a dummy image
    img = Image.new('RGB', (224, 224), color='red')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)

    files = {'file': ('test.jpg', img_bytes, 'image/jpeg')}

    response = client.post("/predict", files=files)
    assert response.status_code == 200

    data = response.json()
    assert "predicted_class" in data
    assert "confidence" in data
    assert "all_probabilities" in data
    assert "timestamp" in data


def test_predict_endpoint_invalid_file(client):
    """Test predict endpoint with non-image file"""
    # Create a text file
    file_content = b"This is not an image"
    files = {'file': ('test.txt', io.BytesIO(file_content), 'text/plain')}

    response = client.post("/predict", files=files)
    assert response.status_code == 400


def test_metrics_endpoint(client):
    """Test metrics endpoint"""
    response = client.get("/metrics")
    assert response.status_code == 200

    data = response.json()
    assert "status" in data


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
