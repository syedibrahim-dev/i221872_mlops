"""
MLOps Pipeline: Titanic Survival Prediction
============================================
Apache Airflow DAG with MLflow experiment tracking and model registry.

DAG Structure & Dependencies:
    data_ingestion
        └── data_validation
                └── [parallel] handle_missing_values & feature_engineering
                        └── data_encoding
                                └── model_training
                                        └── model_evaluation
                                            └── branching_decision
                                                ├── register_model  (accuracy >= 0.80)
                                                └── reject_model    (accuracy < 0.80)

No cyclic dependencies exist — the DAG is a directed acyclic graph by design.
"""

import os
import json
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("TITANIC_DATA_DIR", "/opt/airflow/data")
CSV_FILE = os.path.join(DATA_DIR, "Titanic-Dataset.csv")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENT_NAME = "titanic_survival_prediction"

# Hyperparameters — change these between DAG runs for Task 10
MODEL_TYPE = os.environ.get("MODEL_TYPE", "RandomForest")          # LogisticRegression | RandomForest
HYPERPARAM_JSON = os.environ.get("HYPERPARAMS", "{}")               # JSON string of hyperparams

DEFAULT_HYPERPARAMS = {
    "RandomForest": {"n_estimators": 100, "max_depth": 5, "random_state": 42},
    "LogisticRegression": {"C": 1.0, "max_iter": 200, "random_state": 42},
}

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Task functions
# ---------------------------------------------------------------------------

# Task 2 – Data Ingestion
def data_ingestion(**context):
    """Load the Titanic CSV, print shape, log missing values, push path via XCom."""
    df = pd.read_csv(CSV_FILE)

    logger.info("Dataset shape: %s", df.shape)
    print(f"Dataset shape: {df.shape}")

    missing = df.isnull().sum()
    missing_info = missing[missing > 0].to_dict()
    logger.info("Missing values count:\n%s", json.dumps(missing_info, indent=2))
    print(f"Missing values:\n{json.dumps(missing_info, indent=2)}")

    context["ti"].xcom_push(key="dataset_path", value=CSV_FILE)
    context["ti"].xcom_push(key="dataset_shape", value=list(df.shape))
    return CSV_FILE


# Task 3 – Data Validation
def data_validation(**context):
    """Check missing percentage in Age and Embarked. Raise if > 30%."""
    dataset_path = context["ti"].xcom_pull(task_ids="data_ingestion", key="dataset_path")
    df = pd.read_csv(dataset_path)
    total_rows = len(df)

    for col in ["Age", "Embarked"]:
        missing_pct = df[col].isnull().sum() / total_rows * 100
        logger.info("Missing %% in %s: %.2f%%", col, missing_pct)
        print(f"Missing % in {col}: {missing_pct:.2f}%")
        if missing_pct > 30:
            raise ValueError(
                f"Column '{col}' has {missing_pct:.2f}% missing values (> 30% threshold). "
                "Pipeline cannot proceed."
            )

    logger.info("Data validation passed.")
    context["ti"].xcom_push(key="validated_path", value=dataset_path)


# Task 4a – Handle Missing Values
def handle_missing_values(**context):
    """Impute Age with median and Embarked with mode."""
    dataset_path = context["ti"].xcom_pull(task_ids="data_ingestion", key="dataset_path")
    df = pd.read_csv(dataset_path)

    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(PROCESSED_DIR, "missing_handled.csv")
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="missing_handled_path", value=out_path)
    logger.info("Missing values handled. Saved to %s", out_path)


# Task 4b – Feature Engineering
def feature_engineering(**context):
    """Create FamilySize and IsAlone features."""
    dataset_path = context["ti"].xcom_pull(task_ids="data_ingestion", key="dataset_path")
    df = pd.read_csv(dataset_path)

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(PROCESSED_DIR, "features_engineered.csv")
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="features_path", value=out_path)
    logger.info("Feature engineering done. Saved to %s", out_path)


# Task 5 – Data Encoding
def data_encoding(**context):
    """Merge parallel outputs, encode categoricals, drop irrelevant columns."""
    missing_path = context["ti"].xcom_pull(task_ids="handle_missing_values", key="missing_handled_path")
    features_path = context["ti"].xcom_pull(task_ids="feature_engineering", key="features_path")

    df_missing = pd.read_csv(missing_path)
    df_features = pd.read_csv(features_path)

    # Merge: take imputed columns from df_missing, engineered columns from df_features
    df = df_missing.copy()
    df["FamilySize"] = df_features["FamilySize"]
    df["IsAlone"] = df_features["IsAlone"]

    # Encode categorical variables
    le_sex = LabelEncoder()
    df["Sex"] = le_sex.fit_transform(df["Sex"])

    le_embarked = LabelEncoder()
    df["Embarked"] = le_embarked.fit_transform(df["Embarked"].astype(str))

    # Drop irrelevant columns
    drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    out_path = os.path.join(PROCESSED_DIR, "encoded.csv")
    df.to_csv(out_path, index=False)
    context["ti"].xcom_push(key="encoded_path", value=out_path)
    logger.info("Encoding done. Shape: %s. Saved to %s", df.shape, out_path)


# Task 6 – Model Training with MLflow
def model_training(**context):
    """Train model, log params & artifact to MLflow."""
    encoded_path = context["ti"].xcom_pull(task_ids="data_encoding", key="encoded_path")
    df = pd.read_csv(encoded_path)

    X = df.drop("Survived", axis=1)
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Resolve hyperparameters
    hp_override = json.loads(HYPERPARAM_JSON) if HYPERPARAM_JSON.strip() else {}
    hyperparams = {**DEFAULT_HYPERPARAMS.get(MODEL_TYPE, {}), **hp_override}

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        mlflow.log_param("model_type", MODEL_TYPE)
        for k, v in hyperparams.items():
            mlflow.log_param(k, v)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))

        if MODEL_TYPE == "LogisticRegression":
            model = LogisticRegression(**hyperparams)
        else:
            model = RandomForestClassifier(**hyperparams)

        model.fit(X_train, y_train)
        mlflow.sklearn.log_model(model, "model")
        mlflow.log_metric("dataset_size", len(df))

        run_id = run.info.run_id
        logger.info("MLflow run_id: %s", run_id)

    # Save test set for evaluation
    test_path = os.path.join(PROCESSED_DIR, "test.csv")
    test_df = X_test.copy()
    test_df["Survived"] = y_test.values
    test_df.to_csv(test_path, index=False)

    context["ti"].xcom_push(key="run_id", value=run_id)
    context["ti"].xcom_push(key="test_path", value=test_path)
    context["ti"].xcom_push(key="model_type", value=MODEL_TYPE)


# Task 7 – Model Evaluation
def model_evaluation(**context):
    """Compute metrics, log to MLflow, push accuracy via XCom."""
    run_id = context["ti"].xcom_pull(task_ids="model_training", key="run_id")
    test_path = context["ti"].xcom_pull(task_ids="model_training", key="test_path")

    test_df = pd.read_csv(test_path)
    y_test = test_df["Survived"]
    X_test = test_df.drop("Survived", axis=1)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    logged_model = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(logged_model)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    logger.info("Accuracy=%.4f  Precision=%.4f  Recall=%.4f  F1=%.4f", acc, prec, rec, f1)
    print(f"Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)

    context["ti"].xcom_push(key="accuracy", value=acc)
    context["ti"].xcom_push(key="run_id", value=run_id)


# Task 8 – Branching Logic
def branching_decision(**context):
    """If accuracy >= 0.80 → register_model, else → reject_model."""
    acc = context["ti"].xcom_pull(task_ids="model_evaluation", key="accuracy")
    logger.info("Branching on accuracy=%.4f", acc)
    if acc >= 0.80:
        return "register_model"
    return "reject_model"


# Task 9a – Register Model
def register_model(**context):
    """Register the approved model in MLflow Model Registry."""
    run_id = context["ti"].xcom_pull(task_ids="model_evaluation", key="run_id")
    model_type = context["ti"].xcom_pull(task_ids="model_training", key="model_type")
    acc = context["ti"].xcom_pull(task_ids="model_evaluation", key="accuracy")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"runs:/{run_id}/model"
    model_name = f"titanic_{model_type}"

    result = mlflow.register_model(model_uri, model_name)
    logger.info(
        "Model registered: name=%s, version=%s, accuracy=%.4f",
        result.name, result.version, acc,
    )
    print(f"✓ Model registered: {result.name} v{result.version} (accuracy={acc:.4f})")


# Task 9b – Reject Model
def reject_model(**context):
    """Log rejection reason when accuracy is below threshold."""
    acc = context["ti"].xcom_pull(task_ids="model_evaluation", key="accuracy")
    run_id = context["ti"].xcom_pull(task_ids="model_evaluation", key="run_id")

    reason = f"Model rejected: accuracy {acc:.4f} < 0.80 threshold"
    logger.warning(reason)
    print(f"✗ {reason}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_param("rejection_reason", reason)


# ---------------------------------------------------------------------------
# DAG Definition
# ---------------------------------------------------------------------------
default_args = {
    "owner": "mlops_student",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
}

with DAG(
    dag_id="mlops_airflow_mlflow_pipeline",
    default_args=default_args,
    description="Titanic survival prediction pipeline with MLflow tracking",
    start_date=datetime(2025, 1, 1),
    schedule=None,  # Manually triggered
    catchup=False,
    tags=["mlops", "titanic", "mlflow"],
) as dag:

    # Task 2
    t_ingest = PythonOperator(
        task_id="data_ingestion",
        python_callable=data_ingestion,
    )

    # Task 3 – retries=2 to demonstrate retry behaviour
    t_validate = PythonOperator(
        task_id="data_validation",
        python_callable=data_validation,
        retries=2,
        retry_delay=timedelta(seconds=10),
    )

    # Task 4 – parallel tasks
    t_missing = PythonOperator(
        task_id="handle_missing_values",
        python_callable=handle_missing_values,
    )

    t_features = PythonOperator(
        task_id="feature_engineering",
        python_callable=feature_engineering,
    )

    # Task 5
    t_encode = PythonOperator(
        task_id="data_encoding",
        python_callable=data_encoding,
    )

    # Task 6
    t_train = PythonOperator(
        task_id="model_training",
        python_callable=model_training,
    )

    # Task 7
    t_evaluate = PythonOperator(
        task_id="model_evaluation",
        python_callable=model_evaluation,
    )

    # Task 8 – branching
    t_branch = BranchPythonOperator(
        task_id="branching_decision",
        python_callable=branching_decision,
    )

    # Task 9
    t_register = PythonOperator(
        task_id="register_model",
        python_callable=register_model,
    )

    t_reject = PythonOperator(
        task_id="reject_model",
        python_callable=reject_model,
    )

    # ---- Dependencies (Task 1) ----
    t_ingest >> t_validate >> [t_missing, t_features] >> t_encode >> t_train >> t_evaluate >> t_branch
    t_branch >> [t_register, t_reject]
