# MLOps Pipeline: Apache Airflow + MLflow — Titanic Survival Prediction

A complete ML pipeline combining Apache Airflow for orchestration with MLflow for experiment tracking and model registry.

---

## Prerequisites

- Docker Desktop or Docker Engine  
- Docker Compose v2+  
- `titanic.csv` (available on [Kaggle](https://www.kaggle.com/datasets/yasserh/titanic-dataset/data))

---

## Quick Start (Ubuntu / Linux / Mac)
```bash
# 1. Clone the repo
git clone <your-repo-url>
cd mlops-airflow-mlflow

# 2. Run setup (provide the path to your titanic.csv)
chmod +x setup.sh run_experiments.sh
./setup.sh ~/Downloads/titanic.csv

# 3. Kick off 3 experiment runs
./run_experiments.sh
```

Done! The script takes care of any permission issues for you.

---

## Accessing the UIs

| Service | URL | Credentials |
|---------|-----|-------------|
| Airflow | http://localhost:8080 | admin / admin |
| MLflow  | http://localhost:5000 | (no login required) |

---

## Running a Single Experiment (Custom Hyperparameters)
```bash
# Random Forest
curl -X POST http://localhost:8080/api/v1/dags/mlops_airflow_mlflow_pipeline/dagRuns \
  -H "Content-Type: application/json" \
  -u admin:admin \
  -d '{"conf": {"MODEL_TYPE":"RandomForest","N_ESTIMATORS":"150","MAX_DEPTH":"7"}}'

# Logistic Regression
curl -X POST http://localhost:8080/api/v1/dags/mlops_airflow_mlflow_pipeline/dagRuns \
  -H "Content-Type: application/json" \
  -u admin:admin \
  -d '{"conf": {"MODEL_TYPE":"LogisticRegression","LR_C":"1.0"}}'
```

---

## Project Structure
```
.
├── dags/
│   └── mlops_airflow_mlflow_pipeline.py   # Main DAG definition
├── data/
│   └── titanic.csv                        # Dataset goes here
├── logs/                                  # Airflow task logs
├── plugins/                               # Airflow plugins (empty)
├── docker-compose.yml                     # Full stack configuration
├── requirements.txt                       # Python dependencies
├── setup.sh                               # One-command setup script
├── run_experiments.sh                     # Launches 3 experiment runs
└── Technical_Report.docx                  # 3–4 page technical report
```

---

## DAG Task Overview
```
data_ingestion
    │
data_validation  ← retries=2, intentional 1st-attempt failure
    │
┌───┴───┐  (PARALLEL)
│       │
handle  feature
missing engineering
│       │
└───┬───┘
    │
data_encoding
    │
model_training   ← logs to MLflow
    │
model_evaluation ← logs metrics to MLflow
    │
branch_on_accuracy  (BranchPythonOperator, threshold=0.80)
    │
┌───┴───┐
│       │
register reject
model   model
│       │
└───┬───┘
   end
```

---

## Resolving Permission Issues (Manual)

If you encounter a `PermissionError` on the logs or dags directories:
```bash
# Retrieve your user ID
echo "AIRFLOW_UID=$(id -u)" > .env

# Update folder permissions
chmod -R 777 logs plugins data dags
```

---

## Shutting Down
```bash
docker compose down          # stop all containers
docker compose down -v       # stop containers and wipe volumes (clean slate)
```