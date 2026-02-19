# azure-aks-multi-model-serving

A production-ready **Multi-Model ML Platform** deployed on **Azure Container Apps**, serving three independent healthcare prediction models via separate REST APIs. Demonstrates MLOps best practices including containerization, private registry integration, auto-scaling, and zero-downtime deployments.

---

## Project Overview

This project simulates a real-world hospital ML platform where multiple machine learning models run as independent microservices. Each model is independently deployable, scalable, and maintainable.

```
User Request
    ↓
Azure Container Apps Environment
    ├── /predict  →  Diabetes Prediction Service     (Logistic Regression)
    ├── /predict  →  Heart Disease Prediction Service (Random Forest)
    └── /predict  →  Hospital Stay Prediction Service (Ridge Regression)
```

---

## Models

| Model | Algorithm | Input Features | Output |
|---|---|---|---|
| Diabetes Prediction | Logistic Regression | Glucose, BMI, Age, Blood Pressure | Risk (Yes/No) + Probability |
| Heart Disease Prediction | Random Forest | Age, Cholesterol, Blood Pressure, Heart Rate | Risk Level (0-4) |
| Hospital Stay Duration | Ridge Regression | Age, Diagnosis, Previous Visits | Predicted Days |

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Framework | scikit-learn 1.5.2 |
| API Framework | FastAPI + Uvicorn |
| Containerization | Docker |
| Container Registry | Azure Container Registry (ACR) |
| Cloud Platform | Azure Container Apps |
| Language | Python 3.11 |
| Package Manager | UV |
| Data Validation | Pydantic v2 |
| Model Serialization | Joblib |

---

## Project Structure

```
azure-container-apps-multi-model-serving/
├── models/
│   ├── diabetes/
│   │   ├── train.py              # Model training script
│   │   ├── app.py                # FastAPI application
│   │   ├── model.joblib          # Trained model artifact
│   │   ├── model_meta.json       # Model metadata (accuracy, features)
│   │   ├── requirements.txt      # Python dependencies
│   │   └── Dockerfile            # Container definition
│   ├── heart/
│   │   ├── train.py
│   │   ├── app.py
│   │   ├── model.joblib
│   │   ├── model_meta.json
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   └── hospital_stay/
│       ├── train.py
│       ├── app.py
│       ├── model.joblib
│       ├── model_meta.json
│       ├── requirements.txt
│       └── Dockerfile
├── requirements.txt              # Root dependencies
└── README.md
```

---

## API Endpoints

Every model exposes the same base endpoints:

```
GET  /health   →  Health check (liveness probe)
GET  /info     →  Model metadata (accuracy, features, version)
POST /predict  →  Make a prediction
```

### Diabetes Prediction

```bash
POST /predict
{
  "glucose": 148,
  "bmi": 33.6,
  "age": 50,
  "blood_pressure": 72
}

# Response
{
  "prediction": "Diabetes",
  "probability": 0.76,
  "risk_level": "High",
  "model_version": "1.0.0"
}
```

### Heart Disease Prediction

```bash
POST /predict
{
  "age": 55,
  "cholesterol": 240,
  "blood_pressure": 140,
  "heart_rate": 150
}

# Response
{
  "prediction": "Level 2 - Moderate Risk",
  "risk_level": 2,
  "risk_score": 0.65,
  "model_version": "1.0.0"
}
```

### Hospital Stay Prediction

```bash
POST /predict
{
  "age": 65,
  "diagnosis": "surgery",
  "previous_visits": 3
}

# Response
{
  "predicted_days": 9.2,
  "confidence_range": {"low": 7.7, "high": 10.7},
  "model_version": "1.0.0"
}
```

Valid diagnosis values: `surgery`, `infection`, `cardiac`, `respiratory`, `trauma`, `other`

---

## Local Setup

### Prerequisites

- Python 3.11+
- Docker Desktop
- Azure CLI
- UV package manager

### Install Dependencies

```bash
git clone https://github.com/<your-username>/azure-container-apps-multi-model-serving.git
cd azure-aks-multi-model-serving

uv venv .venv --python 3.11
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

uv pip install -r requirements.txt
```

### Train All Models

```bash
python models/diabetes/train.py
python models/heart/train.py
python models/hospital_stay/train.py
```

### Run Locally (3 terminals)

```bash
# Terminal 1 — Diabetes on port 8001
python models/diabetes/app.py

# Terminal 2 — Heart on port 8002
python models/heart/app.py

# Terminal 3 — Hospital Stay on port 8003
python models/hospital_stay/app.py
```

### Test Locally

```bash
curl http://localhost:8001/health
curl http://localhost:8002/health
curl http://localhost:8003/health
```

---

## Docker Build & Run

```bash
# Train models first (joblib files must exist)
python models/diabetes/train.py
python models/heart/train.py
python models/hospital_stay/train.py

# Build images
docker build -t diabetes-service:v1    models/diabetes/
docker build -t heart-service:v1       models/heart/
docker build -t hospital-stay-service:v1 models/hospital_stay/

# Run containers
docker run -d --name diabetes-container    -p 8001:80 diabetes-service:v1
docker run -d --name heart-container       -p 8002:80 heart-service:v1
docker run -d --name hospital-stay-container -p 8003:80 hospital-stay-service:v1

# Verify
docker ps
```

---

## Azure Deployment

### 1. Push Images to Azure Container Registry

```bash
# Set variables
$ACR_NAME = "<your-acr-name>"
$ACR_URL  = "$ACR_NAME.azurecr.io"

# Login
az acr login --name $ACR_NAME

# Tag
docker tag diabetes-service:v1      "$ACR_URL/diabetes-service:v1"
docker tag heart-service:v1         "$ACR_URL/heart-service:v1"
docker tag hospital-stay-service:v1 "$ACR_URL/hospital-stay-service:v1"

# Push
docker push "$ACR_URL/diabetes-service:v1"
docker push "$ACR_URL/heart-service:v1"
docker push "$ACR_URL/hospital-stay-service:v1"

# Verify
az acr repository list --name $ACR_NAME --output table
```

### 2. Deploy to Azure Container Apps

```bash
$RESOURCE_GROUP   = "<your-resource-group>"
$ENVIRONMENT_NAME = "ml-platform-env"
$LOCATION         = "canadacentral"

# Get ACR credentials
$ACR_USERNAME = $(az acr credential show --name $ACR_NAME --query "username" --output tsv)
$ACR_PASSWORD = $(az acr credential show --name $ACR_NAME --query "passwords[0].value" --output tsv)

# Create environment
az containerapp env create `
  --name $ENVIRONMENT_NAME `
  --resource-group $RESOURCE_GROUP `
  --location $LOCATION

# Deploy diabetes model
az containerapp create `
  --name diabetes-app `
  --resource-group $RESOURCE_GROUP `
  --environment $ENVIRONMENT_NAME `
  --image "$ACR_URL/diabetes-service:v1" `
  --registry-server $ACR_URL `
  --registry-username $ACR_USERNAME `
  --registry-password $ACR_PASSWORD `
  --target-port 80 `
  --ingress external `
  --min-replicas 0 `
  --max-replicas 5 `
  --cpu 0.5 `
  --memory 1.0Gi

# Repeat for heart-app and stay-app (same pattern, different --name and --image)
```

### 3. Get Live URLs

```bash
az containerapp show --name diabetes-app --resource-group $RESOURCE_GROUP `
  --query "properties.configuration.ingress.fqdn" --output tsv

az containerapp show --name heart-app --resource-group $RESOURCE_GROUP `
  --query "properties.configuration.ingress.fqdn" --output tsv

az containerapp show --name stay-app --resource-group $RESOURCE_GROUP `
  --query "properties.configuration.ingress.fqdn" --output tsv
```

---

## Running Tests

```bash
# Set base URL to your deployed environment
$env:BASE_URL = "https://diabetes-app.<your-env>.canadacentral.azurecontainerapps.io"

# Run integration tests
pytest tests/test_apis.py -v
```

---

## Load Testing

```bash
python scripts/test_load.py --url https://<your-diabetes-url> --users 20 --duration 60
```

---

## Auto-Scaling Behavior

Each Container App is configured with:

```
Min replicas: 0   →  scales to zero when idle (zero cost)
Max replicas: 5   →  scales up under load automatically
CPU threshold:    →  scales when CPU exceeds 70%
```

When idle with no traffic, all 3 apps scale to 0 replicas — you pay nothing.

---

## Cost Optimization

| Practice | Saving |
|---|---|
| `min-replicas: 0` | $0 when no traffic |
| Basic ACR tier | Cheapest registry option |
| 0.5 vCPU per app | Right-sized for ML inference |
| Container Apps vs AKS | No VM running 24/7 |

Estimated cost for full project development: **~$2-3 total**

---

## MLOps Concepts Demonstrated

- Multi-model serving architecture
- Independent scaling per model
- Private container registry (ACR) integration
- Automated health checks (liveness + readiness)
- Zero-downtime rolling updates
- Resource limits and requests
- Model versioning (v1 tag)
- Separation of training and serving
- Pydantic input validation with range checks
- Model metadata tracking (accuracy, MAE, features)

---

## Interactive API Documentation

FastAPI auto-generates interactive docs for each model:

```
https://<diabetes-url>/docs   →  Diabetes Swagger UI
https://<heart-url>/docs      →  Heart Disease Swagger UI
https://<stay-url>/docs       →  Hospital Stay Swagger UI
```

---

## Cleanup

```bash
az containerapp delete --name diabetes-app --resource-group $RESOURCE_GROUP --yes
az containerapp delete --name heart-app    --resource-group $RESOURCE_GROUP --yes
az containerapp delete --name stay-app     --resource-group $RESOURCE_GROUP --yes
az containerapp env delete --name $ENVIRONMENT_NAME --resource-group $RESOURCE_GROUP --yes
```

---

## License

MIT