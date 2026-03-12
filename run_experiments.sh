#!/usr/bin/env bash
# ============================================================
# Task 10 – Run DAG 3 times with different hyperparameters
# ============================================================
# Usage: bash run_experiments.sh
# Pre-requisites: docker-compose up -d (services running)
# ============================================================

set -euo pipefail

AIRFLOW_URL="http://localhost:8080"
AIRFLOW_USER="admin"
AIRFLOW_PASS="admin"
DAG_ID="mlops_airflow_mlflow_pipeline"

trigger_dag() {
  local run_name="$1"
  local model_type="$2"
  local hyperparams="$3"

  echo "============================================="
  echo "Triggering: $run_name"
  echo "  MODEL_TYPE=$model_type"
  echo "  HYPERPARAMS=$hyperparams"
  echo "============================================="

  curl -s -X POST "${AIRFLOW_URL}/api/v1/dags/${DAG_ID}/dagRuns" \
    -H "Content-Type: application/json" \
    -u "${AIRFLOW_USER}:${AIRFLOW_PASS}" \
    -d "{
      \"dag_run_id\": \"${run_name}\",
      \"conf\": {}
    }"

  echo ""
}

# Update env vars on scheduler & webserver for each run
set_env() {
  local model_type="$1"
  local hyperparams="$2"
  docker compose exec -T airflow-scheduler bash -c \
    "export MODEL_TYPE='${model_type}' HYPERPARAMS='${hyperparams}'"
}

echo "=============================="
echo " Experiment Comparison Runner  "
echo "=============================="
echo ""
echo "NOTE: For each experiment run, update the environment variables"
echo "MODEL_TYPE and HYPERPARAMS in docker-compose.yml under"
echo "x-airflow-common > environment, then restart the scheduler:"
echo ""
echo "  docker compose restart airflow-scheduler"
echo ""
echo "Then trigger the DAG from the Airflow UI or use the commands below."
echo ""

echo "--- Run 1: Random Forest (n_estimators=100, max_depth=5) ---"
echo "  MODEL_TYPE=RandomForest"
echo '  HYPERPARAMS={"n_estimators": 100, "max_depth": 5, "random_state": 42}'
echo "  Trigger via Airflow UI or:"
echo "  curl -X POST ${AIRFLOW_URL}/api/v1/dags/${DAG_ID}/dagRuns \\"
echo '    -H "Content-Type: application/json" \\'
echo "    -u admin:admin \\"
echo '    -d '"'"'{"dag_run_id": "run_rf_100_5"}'"'"''
echo ""

echo "--- Run 2: Random Forest (n_estimators=200, max_depth=10) ---"
echo "  MODEL_TYPE=RandomForest"
echo '  HYPERPARAMS={"n_estimators": 200, "max_depth": 10, "random_state": 42}'
echo ""

echo "--- Run 3: Logistic Regression (C=0.5, max_iter=300) ---"
echo "  MODEL_TYPE=LogisticRegression"
echo '  HYPERPARAMS={"C": 0.5, "max_iter": 300, "random_state": 42}'
echo ""

echo "After all 3 runs complete, compare in MLflow UI at http://localhost:5000"
echo "Select all runs in the experiment → click 'Compare'"
