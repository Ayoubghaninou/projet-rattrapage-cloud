#!/bin/bash
# ============================================================================
# GCP GPU VM Setup for Model Training
# Uses $300 free trial credits
# Author: Ghaninou Ayoub
# ============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

PROJECT_ID=$(gcloud config get-value project 2>/dev/null)
ZONE="europe-west1-b"
VM_NAME="training-vm"
BUCKET_NAME="${PROJECT_ID}-ml-training"

echo ""
echo "============================================================================"
echo -e "${BLUE}GPU Training VM Setup - Skin Lesion Classification${NC}"
echo "============================================================================"
echo -e "Project: ${GREEN}$PROJECT_ID${NC}"
echo ""

# ============================================================================
# STEP 1: Enable APIs
# ============================================================================
echo -e "${YELLOW}Step 1: Enabling APIs...${NC}"
gcloud services enable compute.googleapis.com --quiet
echo -e "${GREEN}Done${NC}"

# ============================================================================
# STEP 2: Create Cloud Storage bucket for data & model
# ============================================================================
echo ""
echo -e "${YELLOW}Step 2: Creating storage bucket...${NC}"
gsutil mb -l europe-west1 gs://${BUCKET_NAME} 2>/dev/null || echo "Bucket already exists"
echo -e "${GREEN}Bucket: gs://${BUCKET_NAME}${NC}"

# ============================================================================
# STEP 3: Create GPU VM
# ============================================================================
echo ""
echo -e "${YELLOW}Step 3: Creating GPU VM...${NC}"
echo ""
echo "NOTE: If GPU quota is not available, we'll use a CPU VM."
echo "CPU training is slower but works fine for our dataset size."
echo ""

# Try GPU first, fall back to CPU
if gcloud compute instances create $VM_NAME \
    --zone=$ZONE \
    --machine-type=n1-standard-4 \
    --accelerator=type=nvidia-tesla-t4,count=1 \
    --image-family=debian-12 \
    --image-project=debian-cloud \
    --boot-disk-size=50GB \
    --maintenance-policy=TERMINATE \
    --metadata="install-nvidia-driver=True" \
    --scopes=cloud-platform \
    --quiet 2>/dev/null; then
    echo -e "${GREEN}GPU VM created (T4)${NC}"
    HAS_GPU=true
else
    echo -e "${YELLOW}GPU not available. Creating CPU VM instead...${NC}"
    gcloud compute instances create $VM_NAME \
        --zone=$ZONE \
        --machine-type=e2-standard-4 \
        --image-family=debian-12 \
        --image-project=debian-cloud \
        --boot-disk-size=50GB \
        --scopes=cloud-platform \
        --quiet
    echo -e "${GREEN}CPU VM created${NC}"
    HAS_GPU=false
fi

# ============================================================================
# STEP 4: Wait for VM to be ready
# ============================================================================
echo ""
echo -e "${YELLOW}Step 4: Waiting for VM to be ready...${NC}"
sleep 30

# ============================================================================
# STEP 5: Upload training script
# ============================================================================
echo ""
echo -e "${YELLOW}Step 5: Uploading training script...${NC}"

# Upload to bucket first
gsutil cp training/train_cloud.py gs://${BUCKET_NAME}/
gsutil cp training/requirements_training.txt gs://${BUCKET_NAME}/

echo -e "${GREEN}Files uploaded to gs://${BUCKET_NAME}${NC}"

# ============================================================================
# STEP 6: Print next steps
# ============================================================================
echo ""
echo "============================================================================"
echo -e "${GREEN}VM Ready!${NC}"
echo "============================================================================"
echo ""
echo -e "${BLUE}Next steps - Run these commands:${NC}"
echo ""
echo "1. SSH into the VM:"
echo -e "   ${GREEN}gcloud compute ssh $VM_NAME --zone=$ZONE${NC}"
echo ""
echo "2. Once inside the VM, run:"
echo "   ----------------------------------------"
cat << 'COMMANDS'
   # Install Python
   sudo apt-get update && sudo apt-get install -y python3 python3-pip python3-venv unzip
   python3 -m venv ~/venv && source ~/venv/bin/activate

   # Download files from bucket
   export BUCKET=$(gcloud config get-value project)-ml-training
   gsutil cp gs://$BUCKET/train_cloud.py .
   gsutil cp gs://$BUCKET/requirements_training.txt .

   # Install dependencies
   pip install -r requirements_training.txt

   # Download HAM10000 dataset
   # Option A: Using kaggle CLI
   pip install kaggle
   # (Place your kaggle.json in ~/.kaggle/ first)
   kaggle datasets download -d kmader/skin-cancer-mnist-ham10000
   unzip skin-cancer-mnist-ham10000.zip -d ham10000_data

   # Option B: Using gdown (if you uploaded to Google Drive)
   # pip install gdown
   # gdown <your-google-drive-link> -O ham10000.zip

   # Run training (full dataset, 15 epochs)
   python train_cloud.py \
       --data-dir ./ham10000_data \
       --output-dir ./model_output \
       --epochs 15 \
       --batch-size 32

   # Upload trained model to bucket
   gsutil cp -r ./model_output gs://$BUCKET/

COMMANDS
echo "   ----------------------------------------"
echo ""
echo "3. After training, download the model:"
echo -e "   ${GREEN}gsutil cp gs://${BUCKET_NAME}/model_output/model_deployment.pth .${NC}"
echo ""
echo "4. Delete the VM to stop charges:"
echo -e "   ${RED}gcloud compute instances delete $VM_NAME --zone=$ZONE --quiet${NC}"
echo ""
echo "============================================================================"
echo -e "${YELLOW}IMPORTANT: Delete the VM after training to avoid charges!${NC}"
echo "============================================================================"
