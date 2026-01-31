"""
FastAPI application for skin lesion classification
REST API for model inference with security features
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import torch
import torch.nn.functional as F
from PIL import Image
import io
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from datetime import datetime
import logging
import uuid
import hashlib
import time

# Google Cloud imports for production
try:
    from google.cloud import storage, firestore, logging as cloud_logging
    GCP_AVAILABLE = True
except ImportError:
    GCP_AVAILABLE = False
    print("Warning: Google Cloud libraries not available. Running in local mode.")

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.efficientnet_model import load_model_checkpoint

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Skin Lesion Classification API",
    description="AI-powered skin lesion classification for medical diagnosis support",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware (configure for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Class names
CLASS_NAMES = {
    0: {"code": "akiec", "name": "Actinic keratosis", "risk": "Pre-malignant"},
    1: {"code": "bcc", "name": "Basal cell carcinoma", "risk": "Malignant"},
    2: {"code": "bkl", "name": "Benign keratosis", "risk": "Benign"},
    3: {"code": "df", "name": "Dermatofibroma", "risk": "Benign"},
    4: {"code": "mel", "name": "Melanoma", "risk": "Malignant"},
    5: {"code": "nv", "name": "Melanocytic nevus", "risk": "Benign"},
    6: {"code": "vasc", "name": "Vascular lesion", "risk": "Benign"}
}

# Pydantic models
class PredictionResponse(BaseModel):
    request_id: str
    timestamp: str
    predicted_class: str
    predicted_class_name: str
    risk_level: str
    confidence: float
    all_probabilities: dict
    top_3_predictions: list
    processing_time_ms: float
    model_version: str
    disclaimer: str

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    model_loaded: bool
    device: str
    version: str

# Global model and configuration
model = None
device = None
transform = None
model_info = {}

def get_transform():
    """Get image preprocessing transform"""
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])

def load_model_from_gcs(bucket_name: str, model_path: str, local_path: str = '/tmp/model.pth'):
    """
    Load model from Google Cloud Storage

    Args:
        bucket_name: GCS bucket name
        model_path: Path to model in bucket
        local_path: Local path to download model

    Returns:
        Loaded model
    """
    if not GCP_AVAILABLE:
        raise Exception("Google Cloud libraries not available")

    logger.info(f"Loading model from GCS: gs://{bucket_name}/{model_path}")

    # Download from GCS
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(model_path)
    blob.download_to_filename(local_path)

    # Load model
    checkpoint = torch.load(local_path, map_location=device)

    from src.models.efficientnet_model import SkinLesionClassifier
    model = SkinLesionClassifier(
        num_classes=7,
        model_name=checkpoint.get('model_name', 'efficientnet-b3'),
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    logger.info("✓ Model loaded successfully from GCS")

    return model, checkpoint

@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    global model, device, transform, model_info

    logger.info("=" * 70)
    logger.info("INITIALIZING SKIN LESION CLASSIFICATION API")
    logger.info("=" * 70)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Load model
    try:
        # Check if running on GCP and model should be loaded from GCS
        import os
        gcs_bucket = os.getenv('MODEL_BUCKET')
        gcs_model_path = os.getenv('MODEL_PATH', 'models/best_model.pth')
        local_model_path = os.getenv('LOCAL_MODEL_PATH', './checkpoints/best_model.pth')

        if gcs_bucket and GCP_AVAILABLE:
            # Production: Load from GCS
            model, checkpoint = load_model_from_gcs(gcs_bucket, gcs_model_path)
        else:
            # Development: Load from local path
            logger.info(f"Loading model from local path: {local_model_path}")
            from src.models.efficientnet_model import load_model_checkpoint
            model, checkpoint = load_model_checkpoint(local_model_path, device=device)

        model_info = {
            'version': checkpoint.get('epoch', 'unknown'),
            'accuracy': checkpoint.get('best_accuracy', 0.0),
            'model_name': checkpoint.get('model_name', 'efficientnet-b3')
        }

        logger.info(f"✓ Model loaded: {model_info['model_name']}")
        logger.info(f"  Version: {model_info['version']}")
        logger.info(f"  Accuracy: {model_info['accuracy']:.4f}")

    except Exception as e:
        logger.error(f"✗ Failed to load model: {str(e)}")
        logger.warning("API will run without model (health checks only)")
        model = None

    # Initialize transform
    transform = get_transform()

    logger.info("=" * 70)
    logger.info("✓ API READY")
    logger.info("=" * 70)

def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """
    Verify API key for authentication (production use)

    Args:
        x_api_key: API key from header

    Raises:
        HTTPException: If API key is invalid
    """
    import os
    expected_key = os.getenv('API_KEY')

    # Skip authentication in development
    if not expected_key:
        return True

    if not x_api_key or x_api_key != expected_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )
    return True

def preprocess_image(image_bytes: bytes):
    """
    Preprocess image for model input

    Args:
        image_bytes: Raw image bytes

    Returns:
        Preprocessed tensor
    """
    # Load image
    image = Image.open(io.BytesIO(image_bytes))

    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Convert to numpy array
    image_np = np.array(image)

    # Apply transforms
    transformed = transform(image=image_np)
    image_tensor = transformed['image']

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor

async def log_prediction(request_id: str, prediction: dict, image_hash: str):
    """
    Log prediction to Firestore (production) or local file (development)

    Args:
        request_id: Unique request ID
        prediction: Prediction results
        image_hash: Hash of input image
    """
    log_entry = {
        'request_id': request_id,
        'timestamp': datetime.utcnow().isoformat(),
        'prediction': prediction,
        'image_hash': image_hash,
        'model_version': model_info.get('version', 'unknown')
    }

    try:
        if GCP_AVAILABLE:
            # Log to Firestore
            db = firestore.Client()
            db.collection('predictions').document(request_id).set(log_entry)
        else:
            # Log to local file
            import json
            log_file = Path('prediction_logs.jsonl')
            with open(log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
    except Exception as e:
        logger.error(f"Failed to log prediction: {str(e)}")

@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "Skin Lesion Classification API",
        "version": "1.0.0",
        "status": "operational",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        timestamp=datetime.utcnow().isoformat(),
        model_loaded=model is not None,
        device=str(device),
        version=model_info.get('version', 'unknown')
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    authenticated: bool = Depends(verify_api_key)
):
    """
    Predict skin lesion type from image

    Args:
        file: Uploaded image file (JPG, PNG)

    Returns:
        Prediction results with probabilities

    Raises:
        HTTPException: If prediction fails
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())

    # Validate model is loaded
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available"
        )

    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail="File must be an image (JPG, PNG)"
        )

    try:
        # Read image
        image_bytes = await file.read()

        # Calculate image hash (for deduplication and logging)
        image_hash = hashlib.sha256(image_bytes).hexdigest()

        # Preprocess
        image_tensor = preprocess_image(image_bytes)
        image_tensor = image_tensor.to(device)

        # Inference
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            probabilities = probabilities.cpu().numpy()[0]

        # Get prediction
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])

        # Get top 3 predictions
        top_3_indices = np.argsort(probabilities)[-3:][::-1]
        top_3_predictions = [
            {
                "class": CLASS_NAMES[int(idx)]["name"],
                "code": CLASS_NAMES[int(idx)]["code"],
                "probability": float(probabilities[idx]),
                "risk": CLASS_NAMES[int(idx)]["risk"]
            }
            for idx in top_3_indices
        ]

        # All class probabilities
        all_probabilities = {
            CLASS_NAMES[i]["code"]: float(probabilities[i])
            for i in range(len(probabilities))
        }

        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000  # ms

        # Create response
        response = PredictionResponse(
            request_id=request_id,
            timestamp=datetime.utcnow().isoformat(),
            predicted_class=CLASS_NAMES[predicted_class]["code"],
            predicted_class_name=CLASS_NAMES[predicted_class]["name"],
            risk_level=CLASS_NAMES[predicted_class]["risk"],
            confidence=confidence,
            all_probabilities=all_probabilities,
            top_3_predictions=top_3_predictions,
            processing_time_ms=processing_time,
            model_version=str(model_info.get('version', 'unknown')),
            disclaimer="This is a diagnostic support tool. Always consult a qualified dermatologist for medical diagnosis."
        )

        # Log prediction (async)
        await log_prediction(request_id, response.dict(), image_hash)

        logger.info(f"Prediction {request_id}: {CLASS_NAMES[predicted_class]['name']} ({confidence:.2%})")

        return response

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/batch-predict")
async def batch_predict(
    files: List[UploadFile] = File(...),
    authenticated: bool = Depends(verify_api_key)
):
    """
    Batch prediction endpoint for multiple images

    Args:
        files: List of uploaded image files

    Returns:
        List of prediction results
    """
    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 images per batch"
        )

    results = []
    for file in files:
        try:
            result = await predict(file, authenticated)
            results.append(result)
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })

    return {"results": results, "total": len(files)}

@app.get("/metrics")
async def get_metrics():
    """
    Get API metrics (for monitoring)
    """
    # In production, this would fetch from monitoring system
    return {
        "status": "healthy",
        "model_info": model_info,
        "timestamp": datetime.utcnow().isoformat()
    }

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8080,
        reload=True,
        log_level="info"
    )
