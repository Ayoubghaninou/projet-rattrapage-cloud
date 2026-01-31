#!/bin/bash
# ============================================================================
# Deploy Grafana + Prometheus Monitoring Stack on Cloud Run
# Author: Ghaninou Ayoub
# ============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

PROJECT_ID=$(gcloud config get-value project 2>/dev/null)
REGION="europe-west1"

echo ""
echo "============================================================================"
echo -e "${BLUE}Deploying Monitoring Stack (Prometheus + Grafana)${NC}"
echo "============================================================================"
echo -e "Project: ${GREEN}$PROJECT_ID${NC}"
echo ""

# Get the API URL
API_URL=$(gcloud run services describe skin-lesion-api --region=$REGION --format='value(status.url)' 2>/dev/null || echo "")
if [ -z "$API_URL" ]; then
    echo -e "${RED}skin-lesion-api not found. Deploy the API first.${NC}"
    exit 1
fi
echo -e "API URL: ${GREEN}$API_URL${NC}"

# ============================================================================
# Deploy Prometheus
# ============================================================================
echo ""
echo -e "${YELLOW}Step 1: Deploying Prometheus...${NC}"

# Create Prometheus config with actual API URL
PROM_DIR=$(mktemp -d)
cat > $PROM_DIR/prometheus.yml << EOF
global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: 'skin-lesion-api'
    metrics_path: '/prometheus'
    scheme: https
    static_configs:
      - targets: ['$(echo $API_URL | sed "s|https://||")']
EOF

cat > $PROM_DIR/Dockerfile << 'EOF'
FROM prom/prometheus:latest
COPY prometheus.yml /etc/prometheus/prometheus.yml
CMD ["--config.file=/etc/prometheus/prometheus.yml", "--storage.tsdb.retention.time=7d", "--web.listen-address=0.0.0.0:8080"]
EOF

PROM_IMAGE="gcr.io/$PROJECT_ID/prometheus-monitor"
gcloud builds submit --tag $PROM_IMAGE --timeout=300 -q $PROM_DIR

gcloud run deploy prometheus \
    --image $PROM_IMAGE \
    --platform managed \
    --region $REGION \
    --allow-unauthenticated \
    --memory 512Mi \
    --cpu 1 \
    --min-instances 0 \
    --max-instances 1 \
    --port 8080 \
    --quiet

PROM_URL=$(gcloud run services describe prometheus --region=$REGION --format='value(status.url)')
echo -e "${GREEN}Prometheus deployed: $PROM_URL${NC}"

# ============================================================================
# Deploy Grafana
# ============================================================================
echo ""
echo -e "${YELLOW}Step 2: Deploying Grafana...${NC}"

GRAF_DIR=$(mktemp -d)
mkdir -p $GRAF_DIR/provisioning/datasources $GRAF_DIR/provisioning/dashboards $GRAF_DIR/dashboards

# Datasource config pointing to Prometheus Cloud Run
cat > $GRAF_DIR/provisioning/datasources/prometheus.yml << EOF
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: $PROM_URL
    isDefault: true
    editable: true
EOF

# Dashboard provisioning
cat > $GRAF_DIR/provisioning/dashboards/dashboards.yml << 'EOF'
apiVersion: 1
providers:
  - name: 'default'
    orgId: 1
    folder: 'Skin Lesion API'
    type: file
    disableDeletion: false
    editable: true
    options:
      path: /var/lib/grafana/dashboards
EOF

# Copy dashboard JSON
cp "$(dirname "$0")/grafana/dashboards/skin_lesion_api.json" $GRAF_DIR/dashboards/

# Grafana Dockerfile
cat > $GRAF_DIR/Dockerfile << 'EOF'
FROM grafana/grafana:latest

ENV GF_SERVER_HTTP_PORT=8080
ENV GF_SECURITY_ADMIN_USER=admin
ENV GF_SECURITY_ADMIN_PASSWORD=skinlesion2025
ENV GF_USERS_ALLOW_SIGN_UP=false
ENV GF_AUTH_ANONYMOUS_ENABLED=true
ENV GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer
ENV GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH=/var/lib/grafana/dashboards/skin_lesion_api.json

COPY provisioning/ /etc/grafana/provisioning/
COPY dashboards/ /var/lib/grafana/dashboards/
EOF

GRAF_IMAGE="gcr.io/$PROJECT_ID/grafana-monitor"
gcloud builds submit --tag $GRAF_IMAGE --timeout=300 -q $GRAF_DIR

gcloud run deploy grafana \
    --image $GRAF_IMAGE \
    --platform managed \
    --region $REGION \
    --allow-unauthenticated \
    --memory 512Mi \
    --cpu 1 \
    --min-instances 0 \
    --max-instances 1 \
    --port 8080 \
    --quiet

GRAF_URL=$(gcloud run services describe grafana --region=$REGION --format='value(status.url)')

# Cleanup temp dirs
rm -rf $PROM_DIR $GRAF_DIR

# ============================================================================
# Summary
# ============================================================================
echo ""
echo "============================================================================"
echo -e "${GREEN}MONITORING STACK DEPLOYED${NC}"
echo "============================================================================"
echo ""
echo -e "API:        ${BLUE}$API_URL${NC}"
echo -e "            ${BLUE}$API_URL/prometheus${NC} (metrics)"
echo ""
echo -e "Prometheus: ${BLUE}$PROM_URL${NC}"
echo ""
echo -e "Grafana:    ${BLUE}$GRAF_URL${NC}"
echo -e "            Login: admin / skinlesion2025"
echo ""
echo "============================================================================"
echo -e "${YELLOW}Screenshots for reports:${NC}"
echo "  1. Open Grafana URL above"
echo "  2. Navigate to 'Skin Lesion API' dashboard"
echo "  3. Make some predictions via $API_URL/docs"
echo "  4. Take screenshots of the Grafana dashboard"
echo "============================================================================"
echo ""
echo -e "${RED}To delete and stop charges:${NC}"
echo "  gcloud run services delete prometheus --region=$REGION --quiet"
echo "  gcloud run services delete grafana --region=$REGION --quiet"
echo ""
