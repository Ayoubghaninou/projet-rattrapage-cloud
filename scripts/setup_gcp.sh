#!/bin/bash
# Setup script for GCP infrastructure
# Initializes project and enables required APIs

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
PROJECT_ID="${GCP_PROJECT_ID:-}"
REGION="${GCP_REGION:-europe-west1}"
ZONE="${GCP_ZONE:-europe-west1-b}"

echo "=================================================="
echo "GCP Infrastructure Setup"
echo "=================================================="

# Check if gcloud is installed
if ! command -v gcloud &> /dev/null; then
    echo -e "${RED}✗ gcloud CLI not found. Please install Google Cloud SDK.${NC}"
    exit 1
fi

# Get project ID if not set
if [ -z "$PROJECT_ID" ]; then
    echo -e "${YELLOW}Enter your GCP Project ID:${NC}"
    read -r PROJECT_ID
fi

echo -e "\n${GREEN}Using Project ID: $PROJECT_ID${NC}"
echo -e "${GREEN}Region: $REGION${NC}"
echo -e "${GREEN}Zone: $ZONE${NC}\n"

# Set project
echo "Setting GCP project..."
gcloud config set project "$PROJECT_ID"
gcloud config set compute/region "$REGION"
gcloud config set compute/zone "$ZONE"

# Enable required APIs
echo -e "\n${YELLOW}Enabling required APIs...${NC}"
apis=(
    "compute.googleapis.com"
    "container.googleapis.com"
    "storage-api.googleapis.com"
    "aiplatform.googleapis.com"
    "cloudbuild.googleapis.com"
    "artifactregistry.googleapis.com"
    "cloudkms.googleapis.com"
    "logging.googleapis.com"
    "monitoring.googleapis.com"
    "firestore.googleapis.com"
    "run.googleapis.com"
    "secretmanager.googleapis.com"
)

for api in "${apis[@]}"; do
    echo "Enabling $api..."
    gcloud services enable "$api" --project="$PROJECT_ID"
done

echo -e "\n${GREEN}✓ APIs enabled successfully${NC}"

# Create storage buckets
echo -e "\n${YELLOW}Creating storage buckets...${NC}"

# Data bucket
DATA_BUCKET="${PROJECT_ID}-ml-data"
if gsutil ls -b "gs://${DATA_BUCKET}" 2>/dev/null; then
    echo "Data bucket already exists: gs://${DATA_BUCKET}"
else
    gsutil mb -p "$PROJECT_ID" -c STANDARD -l "$REGION" "gs://${DATA_BUCKET}"
    echo -e "${GREEN}✓ Created data bucket: gs://${DATA_BUCKET}${NC}"
fi

# Model bucket
MODEL_BUCKET="${PROJECT_ID}-ml-models"
if gsutil ls -b "gs://${MODEL_BUCKET}" 2>/dev/null; then
    echo "Model bucket already exists: gs://${MODEL_BUCKET}"
else
    gsutil mb -p "$PROJECT_ID" -c STANDARD -l "$REGION" "gs://${MODEL_BUCKET}"
    echo -e "${GREEN}✓ Created model bucket: gs://${MODEL_BUCKET}${NC}"
fi

# Terraform state bucket
TF_STATE_BUCKET="${PROJECT_ID}-terraform-state"
if gsutil ls -b "gs://${TF_STATE_BUCKET}" 2>/dev/null; then
    echo "Terraform state bucket already exists: gs://${TF_STATE_BUCKET}"
else
    gsutil mb -p "$PROJECT_ID" -c STANDARD -l "$REGION" "gs://${TF_STATE_BUCKET}"
    gsutil versioning set on "gs://${TF_STATE_BUCKET}"
    echo -e "${GREEN}✓ Created Terraform state bucket: gs://${TF_STATE_BUCKET}${NC}"
fi

# Create Artifact Registry repository
echo -e "\n${YELLOW}Creating Artifact Registry repository...${NC}"
REPO_NAME="skin-lesion-ml-docker"
if gcloud artifacts repositories describe "$REPO_NAME" --location="$REGION" &>/dev/null; then
    echo "Repository already exists: $REPO_NAME"
else
    gcloud artifacts repositories create "$REPO_NAME" \
        --repository-format=docker \
        --location="$REGION" \
        --description="Docker repository for ML platform"
    echo -e "${GREEN}✓ Created Artifact Registry repository${NC}"
fi

# Configure Docker authentication
echo -e "\n${YELLOW}Configuring Docker authentication...${NC}"
gcloud auth configure-docker "${REGION}-docker.pkg.dev"
echo -e "${GREEN}✓ Docker authentication configured${NC}"

# Create service accounts
echo -e "\n${YELLOW}Creating service accounts...${NC}"

# GKE service account
GKE_SA="skin-lesion-ml-gke-sa"
if gcloud iam service-accounts describe "${GKE_SA}@${PROJECT_ID}.iam.gserviceaccount.com" &>/dev/null; then
    echo "GKE service account already exists"
else
    gcloud iam service-accounts create "$GKE_SA" \
        --display-name="GKE Service Account" \
        --project="$PROJECT_ID"
    echo -e "${GREEN}✓ Created GKE service account${NC}"
fi

# API service account
API_SA="skin-lesion-ml-api-sa"
if gcloud iam service-accounts describe "${API_SA}@${PROJECT_ID}.iam.gserviceaccount.com" &>/dev/null; then
    echo "API service account already exists"
else
    gcloud iam service-accounts create "$API_SA" \
        --display-name="API Service Account" \
        --project="$PROJECT_ID"
    echo -e "${GREEN}✓ Created API service account${NC}"
fi

# Grant IAM roles
echo -e "\n${YELLOW}Granting IAM roles...${NC}"

# GKE SA roles
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${GKE_SA}@${PROJECT_ID}.iam.gserviceaccount.com" \
    --role="roles/storage.objectViewer" --quiet

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${GKE_SA}@${PROJECT_ID}.iam.gserviceaccount.com" \
    --role="roles/logging.logWriter" --quiet

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${GKE_SA}@${PROJECT_ID}.iam.gserviceaccount.com" \
    --role="roles/monitoring.metricWriter" --quiet

# API SA roles
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${API_SA}@${PROJECT_ID}.iam.gserviceaccount.com" \
    --role="roles/storage.objectViewer" --quiet

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${API_SA}@${PROJECT_ID}.iam.gserviceaccount.com" \
    --role="roles/datastore.user" --quiet

echo -e "${GREEN}✓ IAM roles granted${NC}"

# Initialize Firestore
echo -e "\n${YELLOW}Initializing Firestore...${NC}"
if gcloud firestore databases describe --project="$PROJECT_ID" &>/dev/null; then
    echo "Firestore database already exists"
else
    gcloud firestore databases create --region="$REGION" --project="$PROJECT_ID"
    echo -e "${GREEN}✓ Firestore database created${NC}"
fi

# Summary
echo -e "\n=================================================="
echo -e "${GREEN}✓ GCP Infrastructure Setup Complete!${NC}"
echo "=================================================="
echo ""
echo "Project ID: $PROJECT_ID"
echo "Region: $REGION"
echo "Zone: $ZONE"
echo ""
echo "Resources created:"
echo "  • Data bucket: gs://${DATA_BUCKET}"
echo "  • Model bucket: gs://${MODEL_BUCKET}"
echo "  • Terraform state bucket: gs://${TF_STATE_BUCKET}"
echo "  • Artifact Registry: ${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}"
echo "  • Service accounts: ${GKE_SA}, ${API_SA}"
echo ""
echo "Next steps:"
echo "  1. cd infrastructure/gcp/terraform"
echo "  2. Update terraform.tfvars with your project ID"
echo "  3. terraform init"
echo "  4. terraform plan"
echo "  5. terraform apply"
echo ""
