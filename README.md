# MLOps Pipeline – Titanic Survival Prediction

End-to-end ML pipeline using **Apache Airflow** for orchestration and **MLflow** for experiment tracking & model registry.

## Architecture

```
┌───────────────────────────────────────────────────────┐
│                    Apache Airflow                     │
│                                                       │
│  data_ingestion → data_validation                     │
│       → [handle_missing_values ∥ feature_engineering] │
│       → data_encoding → model_training                │
│       → model_evaluation → branching_decision         │
│                   ├── register_model (acc ≥ 0.80)     │
│                   └── reject_model   (acc < 0.80)     │
└────────────────┬──────────────────────────────────────┘
                 │ logs params, metrics, artifacts
                 ▼
         ┌──────────────┐
         │    MLflow     │
         │  Tracking +   │
         │  Registry     │
         └──────────────┘
```

## Prerequisites

- Docker & Docker Compose
- Titanic dataset CSV placed in `data/Titanic-Dataset.csv`
  - Download from: https://www.kaggle.com/datasets/yasserh/titanic-dataset/data

## Quick Start

```bash
# 1. Clone the repo
git clone <repo-url> && cd mlops_assign

# 2. Place the dataset
cp /path/to/Titanic-Dataset.csv data/

# 3. Start all services
docker compose up -d

# 4. Wait for initialization (~60 seconds), then open:
#    Airflow UI: http://localhost:8080  (admin / admin)
#    MLflow UI:  http://localhost:5000

# 5. Trigger the DAG from the Airflow UI
#    Or via CLI:
docker compose exec airflow-scheduler airflow dags trigger mlops_airflow_mlflow_pipeline
```

## Running 3 Experiments (Task 10)

To compare different hyperparameters, update the environment variables in `docker-compose.yml` under `x-airflow-common > environment`:

### Run 1 – Random Forest (default)
```yaml
MODEL_TYPE: RandomForest
HYPERPARAMS: '{"n_estimators": 100, "max_depth": 5, "random_state": 42}'
```
```bash
docker compose restart airflow-scheduler
# Trigger DAG from UI
```

### Run 2 – Random Forest (deeper)
```yaml
MODEL_TYPE: RandomForest
HYPERPARAMS: '{"n_estimators": 200, "max_depth": 10, "random_state": 42}'
```
```bash
docker compose restart airflow-scheduler
# Trigger DAG from UI
```

### Run 3 – Logistic Regression
```yaml
MODEL_TYPE: LogisticRegression
HYPERPARAMS: '{"C": 0.5, "max_iter": 300, "random_state": 42}'
```
```bash
docker compose restart airflow-scheduler
# Trigger DAG from UI
```

After all 3 runs complete, go to **MLflow UI → Experiments → titanic_survival_prediction**, select all runs, and click **Compare** to view metrics side-by-side.

## Demonstrating Retry Behavior (Task 3)

To trigger a validation failure and see Airflow's retry mechanism:

1. Edit `data/Titanic-Dataset.csv` and set more than 30% of `Age` values to empty
2. Trigger the DAG — `data_validation` task will fail and retry (2 retries configured)
3. Screenshot the task's retry attempts in the Airflow log view

## Stopping Services

```bash
docker compose down
# To also remove volumes:
docker compose down -v
```

## Project Structure

```
mlops_assign/
├── dags/
│   └── mlops_airflow_mlflow_pipeline.py   # Main DAG (Tasks 1-9)
├── data/
│   └── Titanic-Dataset.csv                # Input dataset
├── screenshots/                           # UI screenshots
├── docker-compose.yml                     # Infrastructure
├── requirements.txt                       # Python dependencies
├── run_experiments.sh                     # Task 10 helper
├── technical_report.md                    # Technical report
└── README.md                             # This file
```

## Screenshots Required

Place the following screenshots in the `screenshots/` folder:

1. **Airflow Graph View** – showing DAG structure with parallel tasks
2. **Airflow Task Logs** – showing successful execution logs
3. **Airflow Retry Evidence** – showing task retry attempts
4. **MLflow Experiments** – showing experiment list
5. **MLflow Run Comparison** – comparing 3 runs side-by-side
6. **MLflow Model Registry** – showing registered model(s)
