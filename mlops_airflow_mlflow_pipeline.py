"""
MLOps Pipeline: Apache Airflow + MLflow
Titanic Survival Prediction

"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ── Airflow imports ────────────────────────────────────────────────────────────
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.dates import days_ago

# ── MLflow imports ─────────────────────────────────────────────────────────────
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

# ── Scikit-learn imports ───────────────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

# Adjust this path to where your Titanic CSV lives on disk
TITANIC_CSV_PATH = os.environ.get(
    "TITANIC_CSV_PATH",
    "/opt/airflow/data/titanic.csv"
)

# MLflow tracking URI – uses local folder inside the Airflow project
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"          # change to "sqlite:///mlflow.db" if no server
)

MLFLOW_EXPERIMENT_NAME = "Titanic_Survival_Prediction"
ACCURACY_THRESHOLD = 0.80            # branching threshold

# ── Hyperparameter sets (change via Airflow Variables or run-conf) ─────────────
from airflow.models import Variable
MODEL_TYPE       = "RandomForest"
N_ESTIMATORS     = 100
MAX_DEPTH        = 5
LR_C             = 1.0
RANDOM_STATE=42

# ══════════════════════════════════════════════════════════════════════════════
# DEFAULT ARGS
# ══════════════════════════════════════════════════════════════════════════════

default_args = {
    "owner": "mlops_student",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,                    # Task 3 retry demonstration
    "retry_delay": timedelta(seconds=15),
    "start_date": days_ago(1),
}

# ══════════════════════════════════════════════════════════════════════════════
# TASK FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────
# TASK 2 – Data Ingestion
# ─────────────────────────────────────────────────
def task_data_ingestion(**context):
    """
    Load Titanic CSV, print shape, log missing-value counts,
    and push the dataset path via XCom.
    """
    logging.info("=== TASK 2: Data Ingestion ===")

    if not os.path.exists(TITANIC_CSV_PATH):
        raise FileNotFoundError(
            f"Titanic CSV not found at: {TITANIC_CSV_PATH}\n"
            "Set the env-var TITANIC_CSV_PATH to the correct location."
        )

    df = pd.read_csv(TITANIC_CSV_PATH)

    # ── Print shape ────────────────────────────────────────────────────────────
    logging.info(f"Dataset shape: {df.shape}  (rows={df.shape[0]}, cols={df.shape[1]})")
    print(f"\n{'='*50}")
    print(f"  Titanic Dataset  →  rows: {df.shape[0]}  |  cols: {df.shape[1]}")
    print(f"{'='*50}\n")

    # ── Log missing values ─────────────────────────────────────────────────────
    missing = df.isnull().sum()
    missing_nonzero = missing[missing > 0]
    logging.info("Missing value counts per column:")
    for col, cnt in missing_nonzero.items():
        pct = cnt / len(df) * 100
        logging.info(f"  {col:20s}: {cnt:4d}  ({pct:.1f}%)")

    # ── Push path via XCom ────────────────────────────────────────────────────
    context["ti"].xcom_push(key="dataset_path", value=TITANIC_CSV_PATH)
    logging.info(f"XCom pushed  →  dataset_path = {TITANIC_CSV_PATH}")
    return TITANIC_CSV_PATH


# ─────────────────────────────────────────────────
# TASK 3 – Data Validation  (with retry demo)
# ─────────────────────────────────────────────────
# Retry demo uses context["ti"].try_number (built-in Airflow, survives process restarts)

def task_data_validation(**context):
    """
    Validate missing percentages.  Raises on >30 % missing.
    First attempt intentionally fails to demonstrate Airflow retries.
    """
    logging.info("=== TASK 3: Data Validation ===")

    dataset_path = context["ti"].xcom_pull(
        task_ids="data_ingestion", key="dataset_path"
    )
    df = pd.read_csv(dataset_path)

    # ── Intentional first-attempt failure (retry demo) ────────────────────────
    # try_number starts at 1 and increments each retry — survives process restarts
    try_number = context["ti"].try_number
    logging.info(f"  try_number = {try_number}")
    if try_number == 1:
        logging.warning("Attempt 1 – simulating transient failure for retry demo!")
        raise RuntimeError(
            "[RETRY DEMO] Intentional failure on first attempt. "
            "Airflow will retry automatically."
        )

    logging.info(f"Validation attempt #{try_number} – proceeding normally.")

    # ── Missing-percentage checks ─────────────────────────────────────────────
    total_rows = len(df)
    checks = {"Age": None, "Embarked": None}

    for col in checks:
        pct = df[col].isnull().sum() / total_rows * 100
        checks[col] = pct
        logging.info(f"  {col} missing: {pct:.2f}%")
        if pct > 30:
            raise ValueError(
                f"Validation FAILED: '{col}' has {pct:.2f}% missing values "
                f"(threshold = 30%)."
            )

    logging.info("Data validation PASSED ✓")
    return checks


# ─────────────────────────────────────────────────
# TASK 4a – Handle Missing Values  (parallel branch A)
# ─────────────────────────────────────────────────
def task_handle_missing(**context):
    """
    Fill missing Age with median; fill missing Embarked with mode.
    Saves intermediate CSV for downstream tasks.
    """
    logging.info("=== TASK 4a: Handle Missing Values ===")

    dataset_path = context["ti"].xcom_pull(
        task_ids="data_ingestion", key="dataset_path"
    )
    df = pd.read_csv(dataset_path)

    # Age → median imputation
    age_median = df["Age"].median()
    df["Age"].fillna(age_median, inplace=True)
    logging.info(f"  Age filled with median: {age_median:.2f}")

    # Embarked → mode imputation
    embarked_mode = df["Embarked"].mode()[0]
    df["Embarked"].fillna(embarked_mode, inplace=True)
    logging.info(f"  Embarked filled with mode: {embarked_mode}")

    # Cabin – too many missing; drop it
    df.drop(columns=["Cabin"], inplace=True, errors="ignore")

    out_path = "/tmp/titanic_missing_handled.csv"
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="missing_handled_path", value=out_path)
    logging.info(f"  Saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────────
# TASK 4b – Feature Engineering  (parallel branch B)
# ─────────────────────────────────────────────────
def task_feature_engineering(**context):
    """
    Create FamilySize and IsAlone features.
    Reads the raw CSV (parallel to Task 4a).
    """
    logging.info("=== TASK 4b: Feature Engineering ===")

    dataset_path = context["ti"].xcom_pull(
        task_ids="data_ingestion", key="dataset_path"
    )
    df = pd.read_csv(dataset_path)

    # FamilySize = SibSp + Parch + 1 (self)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    logging.info(f"  FamilySize  →  min={df['FamilySize'].min()}  max={df['FamilySize'].max()}")

    # IsAlone flag
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    alone_pct = df["IsAlone"].mean() * 100
    logging.info(f"  IsAlone passengers: {alone_pct:.1f}%")

    out_path = "/tmp/titanic_features.csv"
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="features_path", value=out_path)
    logging.info(f"  Saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────────
# TASK 5 – Data Encoding
# ─────────────────────────────────────────────────
def task_data_encoding(**context):
    """
    Merge outputs from Tasks 4a & 4b, encode Sex & Embarked,
    drop irrelevant columns, save final processed dataset.
    """
    logging.info("=== TASK 5: Data Encoding ===")

    ti = context["ti"]
    missing_path  = ti.xcom_pull(task_ids="handle_missing",      key="missing_handled_path")
    features_path = ti.xcom_pull(task_ids="feature_engineering", key="features_path")

    df_missing  = pd.read_csv(missing_path)
    df_features = pd.read_csv(features_path)

    # Merge engineered columns onto the cleaned dataframe
    df = df_missing.copy()
    df["FamilySize"] = df_features["FamilySize"].values
    df["IsAlone"]    = df_features["IsAlone"].values

    # ── Encode Sex ─────────────────────────────────────────────────────────────
    le_sex = LabelEncoder()
    df["Sex"] = le_sex.fit_transform(df["Sex"])       # female=0, male=1
    logging.info("  Sex encoded: female→0, male→1")

    # ── Encode Embarked ────────────────────────────────────────────────────────
    le_emb = LabelEncoder()
    df["Embarked"] = le_emb.fit_transform(df["Embarked"].astype(str))
    logging.info(f"  Embarked classes: {list(le_emb.classes_)}")

    # ── Drop irrelevant columns ────────────────────────────────────────────────
    drop_cols = ["Name", "Ticket", "PassengerId"]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")
    logging.info(f"  Dropped columns: {drop_cols}")
    logging.info(f"  Final shape: {df.shape}")

    out_path = "/tmp/titanic_encoded.csv"
    df.to_csv(out_path, index=False)
    ti.xcom_push(key="encoded_path", value=out_path)
    logging.info(f"  Saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────────
# TASK 6 – Model Training with MLflow
# ─────────────────────────────────────────────────
def task_model_training(**context):
    """
    Train Logistic Regression or Random Forest.
    Log everything (params, artifacts, dataset size) to MLflow.
    """
    logging.info("=== TASK 6: Model Training with MLflow ===")
    
    conf = context.get("dag_run").conf or {}
    MODEL_TYPE   = conf.get("MODEL_TYPE",   os.environ.get("MODEL_TYPE",   "RandomForest"))
    N_ESTIMATORS = int(conf.get("N_ESTIMATORS", os.environ.get("N_ESTIMATORS", "100")))
    MAX_DEPTH    = int(conf.get("MAX_DEPTH",    os.environ.get("MAX_DEPTH",    "5")))
    LR_C         = float(conf.get("LR_C",      os.environ.get("LR_C",         "1.0")))

    ti = context["ti"]
    encoded_path = ti.xcom_pull(task_ids="data_encoding", key="encoded_path")
    df = pd.read_csv(encoded_path)

    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    logging.info(f"  Train size: {len(X_train)}  |  Test size: {len(X_test)}")

    # ── MLflow setup ───────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"{MODEL_TYPE}_run_{datetime.now().strftime('%H%M%S')}") as run:
        run_id = run.info.run_id
        logging.info(f"  MLflow run_id: {run_id}")

        # ── Log model type & hyperparameters ───────────────────────────────────
        mlflow.log_param("model_type",    MODEL_TYPE)
        mlflow.log_param("random_state",  RANDOM_STATE)
        mlflow.log_param("dataset_size",  len(df))
        mlflow.log_param("train_size",    len(X_train))
        mlflow.log_param("test_size",     len(X_test))

        # ── Build model ────────────────────────────────────────────────────────
        if MODEL_TYPE == "RandomForest":
            mlflow.log_param("n_estimators", N_ESTIMATORS)
            mlflow.log_param("max_depth",    MAX_DEPTH)
            model = RandomForestClassifier(
                n_estimators=N_ESTIMATORS,
                max_depth=MAX_DEPTH,
                random_state=RANDOM_STATE
            )
        else:  # LogisticRegression
            mlflow.log_param("C",         LR_C)
            mlflow.log_param("max_iter",  500)
            model = LogisticRegression(
                C=LR_C,
                max_iter=500,
                random_state=RANDOM_STATE
            )

        model.fit(X_train, y_train)
        logging.info(f"  Model trained: {MODEL_TYPE}")

        # ── Log model artifact ─────────────────────────────────────────────────
        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.log_metric("dataset_size_metric", len(df))

        logging.info(f"  Model artifact logged to MLflow (run_id={run_id})")

    # Push run_id and split data paths via XCom
    ti.xcom_push(key="run_id",        value=run_id)
    ti.xcom_push(key="encoded_path",  value=encoded_path)
    return run_id


# ─────────────────────────────────────────────────
# TASK 7 – Model Evaluation
# ─────────────────────────────────────────────────
def task_model_evaluation(**context):
    """
    Reload the model from MLflow, compute evaluation metrics,
    log them, and push accuracy via XCom.
    """
    logging.info("=== TASK 7: Model Evaluation ===")

    ti = context["ti"]
    run_id       = ti.xcom_pull(task_ids="model_training", key="run_id")
    encoded_path = ti.xcom_pull(task_ids="model_training", key="encoded_path")

    df = pd.read_csv(encoded_path)
    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # ── Load model from MLflow ─────────────────────────────────────────────────
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(model_uri)

    y_pred = model.predict(X_test)

    # ── Compute metrics ────────────────────────────────────────────────────────
    accuracy  = accuracy_score (y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score   (y_test, y_pred, zero_division=0)
    f1        = f1_score       (y_test, y_pred, zero_division=0)

    metrics = {
        "accuracy":  round(accuracy,  4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1_score":  round(f1,        4),
    }

    logging.info("  Evaluation Metrics:")
    for name, val in metrics.items():
        logging.info(f"    {name:12s}: {val}")

    # ── Log metrics to MLflow ──────────────────────────────────────────────────
    with mlflow.start_run(run_id=run_id):
        for name, val in metrics.items():
            mlflow.log_metric(name, val)
    logging.info("  Metrics logged to MLflow ✓")

    # ── Push accuracy via XCom ─────────────────────────────────────────────────
    ti.xcom_push(key="accuracy", value=accuracy)
    ti.xcom_push(key="run_id",   value=run_id)
    return accuracy


# ─────────────────────────────────────────────────
# TASK 8 – Branching Logic
# ─────────────────────────────────────────────────
def task_branch_on_accuracy(**context):
    """
    BranchPythonOperator:  accuracy ≥ 0.80 → register_model
                           else            → reject_model
    """
    logging.info("=== TASK 8: Branching Logic ===")

    accuracy = context["ti"].xcom_pull(
        task_ids="model_evaluation", key="accuracy"
    )
    logging.info(f"  Accuracy = {accuracy:.4f}  |  Threshold = {ACCURACY_THRESHOLD}")

    if accuracy >= ACCURACY_THRESHOLD:
        logging.info("  Branch → register_model ✓")
        return "register_model"
    else:
        logging.info("  Branch → reject_model ✗")
        return "reject_model"


# ─────────────────────────────────────────────────
# TASK 9a – Model Registration
# ─────────────────────────────────────────────────
def task_register_model(**context):
    """
    Register the approved model in MLflow Model Registry.
    """
    logging.info("=== TASK 9a: Model Registration ===")

    ti     = context["ti"]
    run_id = ti.xcom_pull(task_ids="model_evaluation", key="run_id")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client     = MlflowClient()
    model_name = "TitanicSurvivalModel"
    model_uri  = f"runs:/{run_id}/model"

    # Create registered model if it doesn't exist
    try:
        client.create_registered_model(model_name)
        logging.info(f"  Created new registered model: {model_name}")
    except Exception:
        logging.info(f"  Registered model '{model_name}' already exists.")

    # Register this version
    mv = client.create_model_version(
        name=model_name, source=model_uri, run_id=run_id
    )
    logging.info(f"  Model registered  →  name={model_name}  version={mv.version}")

    # Transition to Staging
    client.transition_model_version_stage(
        name=model_name, version=mv.version, stage="Staging"
    )
    logging.info(f"  Model version {mv.version} transitioned to 'Staging' ✓")

    # Tag the run
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("registration_status", "registered")
        mlflow.set_tag("model_version",        str(mv.version))

    return f"{model_name}/v{mv.version}"


# ─────────────────────────────────────────────────
# TASK 9b – Model Rejection
# ─────────────────────────────────────────────────
def task_reject_model(**context):
    """
    Log rejection reason when accuracy is below threshold.
    """
    logging.info("=== TASK 9b: Model Rejection ===")

    ti       = context["ti"]
    run_id   = ti.xcom_pull(task_ids="model_evaluation", key="run_id")
    accuracy = ti.xcom_pull(task_ids="model_evaluation", key="accuracy")

    reason = (
        f"Model rejected: accuracy={accuracy:.4f} is below "
        f"threshold={ACCURACY_THRESHOLD}. "
        "Consider tuning hyperparameters or adding features."
    )
    logging.warning(f"  {reason}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("registration_status", "rejected")
        mlflow.set_tag("rejection_reason",     reason)
        mlflow.log_metric("rejected", 1)

    logging.info("  Rejection reason logged to MLflow ✓")
    return reason


# ══════════════════════════════════════════════════════════════════════════════
# DAG DEFINITION
# ══════════════════════════════════════════════════════════════════════════════

with DAG(
    dag_id="mlops_airflow_mlflow_pipeline",
    description="End-to-end ML pipeline: Titanic Survival Prediction",
    default_args=default_args,
    schedule_interval=None,          # triggered manually / via API
    catchup=False,
    tags=["mlops", "titanic", "mlflow"],
) as dag:

    # ── TASK 2: Data Ingestion ─────────────────────────────────────────────────
    data_ingestion = PythonOperator(
        task_id="data_ingestion",
        python_callable=task_data_ingestion,
    )

    # ── TASK 3: Data Validation (with retries) ─────────────────────────────────
    data_validation = PythonOperator(
        task_id="data_validation",
        python_callable=task_data_validation,
        retries=2,
        retry_delay=timedelta(seconds=10),
    )

    # ── TASK 4a: Handle Missing Values (parallel) ──────────────────────────────
    handle_missing = PythonOperator(
        task_id="handle_missing",
        python_callable=task_handle_missing,
    )

    # ── TASK 4b: Feature Engineering (parallel) ────────────────────────────────
    feature_engineering = PythonOperator(
        task_id="feature_engineering",
        python_callable=task_feature_engineering,
    )

    # ── TASK 5: Data Encoding ──────────────────────────────────────────────────
    data_encoding = PythonOperator(
        task_id="data_encoding",
        python_callable=task_data_encoding,
    )

    # ── TASK 6: Model Training ─────────────────────────────────────────────────
    model_training = PythonOperator(
        task_id="model_training",
        python_callable=task_model_training,
    )

    # ── TASK 7: Model Evaluation ───────────────────────────────────────────────
    model_evaluation = PythonOperator(
        task_id="model_evaluation",
        python_callable=task_model_evaluation,
    )

    # ── TASK 8: Branch ─────────────────────────────────────────────────────────
    branch = BranchPythonOperator(
        task_id="branch_on_accuracy",
        python_callable=task_branch_on_accuracy,
    )

    # ── TASK 9a: Register Model ────────────────────────────────────────────────
    register_model = PythonOperator(
        task_id="register_model",
        python_callable=task_register_model,
    )

    # ── TASK 9b: Reject Model ──────────────────────────────────────────────────
    reject_model = PythonOperator(
        task_id="reject_model",
        python_callable=task_reject_model,
    )

    # ── Terminal task (joins both branches) ────────────────────────────────────
    end = EmptyOperator(
        task_id="end",
        trigger_rule="none_failed_min_one_success",
    )

    # ══════════════════════════════════════════════════════════════════════════
    # DEPENDENCY GRAPH
    # ══════════════════════════════════════════════════════════════════════════
    #
    #  data_ingestion
    #       │
    #  data_validation
    #       │
    #  ┌────┴────┐   ← PARALLEL
    #  │         │
    #  handle    feature
    #  missing   engineering
    #  │         │
    #  └────┬────┘
    #       │
    #  data_encoding
    #       │
    #  model_training
    #       │
    #  model_evaluation
    #       │
    #  branch_on_accuracy
    #       │
    #  ┌────┴────┐   ← BRANCH
    #  │         │
    # register  reject
    #  model     model
    #  │         │
    #  └────┬────┘
    #       │
    #      end
    #
    # ══════════════════════════════════════════════════════════════════════════

    data_ingestion >> data_validation
    data_validation >> [handle_missing, feature_engineering]   # PARALLEL
    [handle_missing, feature_engineering] >> data_encoding
    data_encoding >> model_training >> model_evaluation >> branch
    branch >> [register_model, reject_model]
    [register_model, reject_model] >> end
