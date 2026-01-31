# Classification de Lésions Cutanées - Plateforme ML Cloud

## Présentation

Plateforme de classification de lésions cutanées par Deep Learning, déployée sur Google Cloud Platform. Le système classifie des images dermatoscopiques en 7 catégories de lésions cutanées à partir du dataset HAM10000, en utilisant un modèle EfficientNetB3 avec transfer learning.

Projet de rattrapage — MD5 25-26, HETIC.

## Contexte

Le cancer de la peau est l'un des cancers les plus fréquents dans le monde. Un diagnostic précoce améliore significativement les chances de traitement, mais nécessite une expertise dermatologique spécialisée. Cette plateforme propose un outil de pré-screening basé sur le Deep Learning pour assister les professionnels de santé.

### Classes de lésions (HAM10000)

| Classe | Description | Type |
|--------|-------------|------|
| mel | Mélanome | Malin |
| nv | Nævus mélanocytaire | Bénin |
| bcc | Carcinome basocellulaire | Malin |
| akiec | Kératose actinique | Pré-malin |
| bkl | Kératose bénigne | Bénin |
| df | Dermatofibrome | Bénin |
| vasc | Lésion vasculaire | Bénin |

## Stack technique

### Deep Learning
- **Framework** : PyTorch
- **Architecture** : EfficientNetB3 (transfer learning ImageNet)
- **Entraînement** : Weighted Random Sampler, Weighted Cross-Entropy Loss, learning rates différentiels, CosineAnnealing scheduler

### Infrastructure Cloud (GCP)
- **Compute** : Cloud Run (inférence), Compute Engine (entraînement)
- **Stockage** : Cloud Storage (données & modèles), Firestore (logs de prédictions)
- **Conteneur** : Docker + Artifact Registry
- **CI/CD** : Cloud Build
- **Monitoring** : Prometheus + Grafana

### Sécurité
- **IAM** : Contrôle d'accès par rôles (Service Accounts)
- **Chiffrement** : AES-256 au repos (Cloud KMS), TLS en transit
- **Conteneur** : Utilisateur non-root, image slim
- **Conformité** : Traitement des données conforme au RGPD

## Structure du projet

```
.
├── src/                        # Code source
│   ├── api/                    # API FastAPI (inférence)
│   ├── data/                   # Traitement des données
│   ├── models/                 # Définitions de modèles
│   └── utils/                  # Fonctions utilitaires
├── training/                   # Scripts d'entraînement
│   ├── train_cloud.py          # Entraînement principal
│   └── model_output/           # Résultats (métriques, graphiques)
├── infrastructure/             # Infrastructure as Code
│   ├── cloudrun/               # Dockerfile + config Cloud Run
│   ├── gcp/                    # Terraform, Kubernetes, Cloud Build
│   └── docker/                 # Dockerfile multi-stage
├── monitoring/                 # Prometheus + Grafana
├── reports/                    # Rapports et diagrammes
│   ├── 01_architecture_cloud.md
│   ├── 02_securite.md
│   ├── 03_deep_learning.md
│   └── diagrams/               # Diagrammes d'architecture
├── notebooks/                  # Notebooks Jupyter
├── tests/                      # Tests unitaires et d'intégration
└── config/                     # Fichiers de configuration
```

## Démarrage rapide

### Prérequis
- Python 3.9+
- Google Cloud SDK
- Docker

### Installation

```bash
git clone https://github.com/ghaninouayoub/projet-rattrapage-cloud.git
cd projet-rattrapage-cloud
pip install -r requirements.txt
```

### Entraînement

```bash
python training/train_cloud.py --epochs 10 --batch-size 16 --max-samples 3000
```

### Déploiement sur Cloud Run

```bash
gcloud auth login
gcloud config set project VOTRE_PROJECT_ID
bash DEPLOY_CLOUDRUN.sh
```

### Utilisation de l'API

```bash
curl -X POST https://VOTRE_URL_CLOUD_RUN/predict \
  -F "image=@chemin/vers/lesion.jpg"
```

## Résultats d'entraînement

| Métrique | Valeur |
|----------|--------|
| Précision (validation) | 62,83% |
| Perte (validation) | 0,799 |
| Époques | 10 |
| Temps d'entraînement | 262,5 min (CPU) |
| Échantillons | 3 000 |
| Architecture | EfficientNetB3 |

L'entraînement a été réalisé sur CPU en local (3 000 échantillons) suite à un problème de mémoire (OOM) sur la VM cloud. Le rapport Deep Learning détaille les résultats par classe et les pistes d'amélioration.

## Documentation

- [Rapport Architecture Cloud](reports/01_architecture_cloud.md)
- [Rapport Sécurité](reports/02_securite.md)
- [Rapport Deep Learning](reports/03_deep_learning.md)

## Auteur

Ghaninou Ayoub — MD5 25-26 Rattrapage, HETIC

## Références

- HAM10000 : Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018).
- EfficientNet : Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.*
