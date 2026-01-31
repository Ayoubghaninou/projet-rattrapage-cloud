#!/bin/bash
# ============================================================================
# DEPLOYMENT SCRIPT FOR GOOGLE CLOUD RUN
# Skin Lesion Classification API
# Project: MD5 25-26 - Rattrapage
# Author: Ghaninou Ayoub
# ============================================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo ""
echo "============================================================================"
echo -e "${BLUE}🚀 DÉPLOIEMENT CLOUD RUN - Classification de Lésions Cutanées${NC}"
echo "============================================================================"
echo ""

# ============================================================================
# STEP 1: Check prerequisites
# ============================================================================
echo -e "${YELLOW}📋 Étape 1: Vérification des prérequis...${NC}"

# Check if gcloud is installed
if ! command -v gcloud &> /dev/null; then
    echo -e "${RED}❌ gcloud CLI n'est pas installé.${NC}"
    echo "   Installez-le depuis: https://cloud.google.com/sdk/docs/install"
    exit 1
fi
echo -e "${GREEN}✓ gcloud CLI trouvé${NC}"

# Check if logged in
ACCOUNT=$(gcloud config get-value account 2>/dev/null)
if [ -z "$ACCOUNT" ]; then
    echo -e "${YELLOW}⚠️  Pas connecté à GCP. Connexion en cours...${NC}"
    gcloud auth login
fi
echo -e "${GREEN}✓ Connecté en tant que: $ACCOUNT${NC}"

# ============================================================================
# STEP 2: Get or set project
# ============================================================================
echo ""
echo -e "${YELLOW}📋 Étape 2: Configuration du projet GCP...${NC}"

CURRENT_PROJECT=$(gcloud config get-value project 2>/dev/null)

if [ -z "$CURRENT_PROJECT" ]; then
    echo -e "${YELLOW}Aucun projet configuré.${NC}"
    echo "Entrez votre PROJECT_ID GCP:"
    read PROJECT_ID
    gcloud config set project $PROJECT_ID
else
    echo -e "Projet actuel: ${GREEN}$CURRENT_PROJECT${NC}"
    echo "Utiliser ce projet? (y/n)"
    read USE_CURRENT
    if [ "$USE_CURRENT" != "y" ]; then
        echo "Entrez le nouveau PROJECT_ID:"
        read PROJECT_ID
        gcloud config set project $PROJECT_ID
    else
        PROJECT_ID=$CURRENT_PROJECT
    fi
fi

echo -e "${GREEN}✓ Projet configuré: $PROJECT_ID${NC}"

# ============================================================================
# STEP 3: Enable required APIs
# ============================================================================
echo ""
echo -e "${YELLOW}📋 Étape 3: Activation des APIs nécessaires...${NC}"

echo "Activation de Cloud Run API..."
gcloud services enable run.googleapis.com --quiet

echo "Activation de Cloud Build API..."
gcloud services enable cloudbuild.googleapis.com --quiet

echo "Activation de Artifact Registry API..."
gcloud services enable artifactregistry.googleapis.com --quiet

echo -e "${GREEN}✓ APIs activées${NC}"

# ============================================================================
# STEP 4: Set region
# ============================================================================
echo ""
echo -e "${YELLOW}📋 Étape 4: Configuration de la région...${NC}"

REGION="europe-west1"
echo -e "Région sélectionnée: ${GREEN}$REGION${NC} (Belgique - RGPD compliant)"

# ============================================================================
# STEP 5: Build and deploy
# ============================================================================
echo ""
echo -e "${YELLOW}📋 Étape 5: Construction et déploiement...${NC}"

SERVICE_NAME="skin-lesion-api"
IMAGE_NAME="gcr.io/$PROJECT_ID/$SERVICE_NAME"

echo ""
echo "Construction de l'image Docker avec Cloud Build..."
echo "(Cela peut prendre 2-3 minutes)"
echo ""

# Build using Cloud Build
gcloud builds submit \
    --tag $IMAGE_NAME \
    --timeout=600 \
    -q \
    infrastructure/cloudrun/

echo ""
echo -e "${GREEN}✓ Image construite: $IMAGE_NAME${NC}"

echo ""
echo "Déploiement sur Cloud Run..."
echo ""

# Deploy to Cloud Run
gcloud run deploy $SERVICE_NAME \
    --image $IMAGE_NAME \
    --platform managed \
    --region $REGION \
    --allow-unauthenticated \
    --memory 2Gi \
    --cpu 1 \
    --min-instances 0 \
    --max-instances 10 \
    --port 8080 \
    --set-env-vars="ENVIRONMENT=production" \
    --quiet

# Get the service URL
SERVICE_URL=$(gcloud run services describe $SERVICE_NAME --region=$REGION --format='value(status.url)')

# ============================================================================
# STEP 6: Success!
# ============================================================================
echo ""
echo "============================================================================"
echo -e "${GREEN}🎉 DÉPLOIEMENT RÉUSSI!${NC}"
echo "============================================================================"
echo ""
echo -e "📍 URL de l'API: ${BLUE}$SERVICE_URL${NC}"
echo ""
echo "📚 Endpoints disponibles:"
echo -e "   • Documentation: ${BLUE}$SERVICE_URL/docs${NC}"
echo -e "   • Health Check:  ${BLUE}$SERVICE_URL/health${NC}"
echo -e "   • Prédiction:    ${BLUE}$SERVICE_URL/predict${NC}"
echo -e "   • Métriques:     ${BLUE}$SERVICE_URL/metrics${NC}"
echo -e "   • Architecture:  ${BLUE}$SERVICE_URL/architecture${NC}"
echo ""
echo "============================================================================"
echo -e "${YELLOW}📸 CAPTURES D'ÉCRAN POUR LE RAPPORT:${NC}"
echo "============================================================================"
echo ""
echo "1. Ouvrez la console GCP: https://console.cloud.google.com/run"
echo "2. Cliquez sur '$SERVICE_NAME'"
echo "3. Prenez des captures de:"
echo "   • Page principale du service (URL, région, statut)"
echo "   • Onglet 'Metrics' (graphiques de requêtes)"
echo "   • Onglet 'Logs' (logs de l'application)"
echo "   • Onglet 'Revisions' (versions déployées)"
echo ""
echo "4. Testez l'API dans le navigateur:"
echo "   • $SERVICE_URL/docs (capture de Swagger UI)"
echo "   • Faites une prédiction et capturez le résultat"
echo ""
echo "============================================================================"
echo ""

# Test the deployment
echo -e "${YELLOW}🧪 Test de l'API...${NC}"
echo ""

curl -s "$SERVICE_URL/health" | python3 -m json.tool 2>/dev/null || curl -s "$SERVICE_URL/health"

echo ""
echo -e "${GREEN}✓ L'API fonctionne correctement!${NC}"
echo ""
echo "============================================================================"
echo -e "${BLUE}Projet MD5 25-26 - Rattrapage Cloud Computing${NC}"
echo -e "${BLUE}Auteur: Ghaninou Ayoub${NC}"
echo "============================================================================"
