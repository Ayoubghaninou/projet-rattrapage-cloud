# Dockerfile optimized for Cloud Run (simple & lightweight)
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for caching)
COPY requirements-cloudrun.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements-cloudrun.txt

# Copy application code and model
COPY app_cloudrun.py ./app.py
COPY model_deployment.pth ./model_deployment.pth

# Create non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Cloud Run uses PORT environment variable
ENV PORT=8080
EXPOSE 8080

# Run the application
CMD ["python", "app.py"]
