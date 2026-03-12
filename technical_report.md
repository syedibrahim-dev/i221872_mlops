# Technical Report: MLOps Pipeline – Titanic Survival Prediction

## 1. Architecture Explanation (Airflow + MLflow Interaction)

### Overview
This pipeline integrates two core MLOps tools:

- **Apache Airflow** serves as the workflow orchestrator, defining the sequence and dependencies of all pipeline stages through a Directed Acyclic Graph (DAG). It handles task scheduling, retry logic, parallel execution, and inter-task communication via XCom.

- **MLflow** serves as the experiment tracking and model management platform. It logs hyperparameters, training metrics, and model artifacts for every run, enabling reproducible experiments and a centralized model registry.

### Interaction Flow
1. Airflow triggers each task in dependency order.
2. During the `model_training` task, an MLflow run is started. The model type, hyperparameters, and dataset size are logged as parameters. The trained model is logged as an artifact.
3. During `model_evaluation`, the model is loaded from MLflow using the run ID (passed via Airflow's XCom). Metrics (accuracy, precision, recall, F1) are logged back to the same MLflow run.
4. The `branching_decision` task reads the accuracy from XCom and decides whether to register the model in MLflow's Model Registry or log a rejection reason.

### Infrastructure
All services run in Docker containers via Docker Compose:
- **PostgreSQL** – Airflow metadata database
- **Airflow Webserver** – UI on port 8080
- **Airflow Scheduler** – executes DAG tasks
- **MLflow Server** – tracking UI on port 5000 with SQLite backend

---

## 2. DAG Structure and Dependency Explanation

### DAG Graph
```
data_ingestion
    └── data_validation
            ├── handle_missing_values  ─┐
            └── feature_engineering    ─┤ (parallel)
                                        └── data_encoding
                                                └── model_training
                                                        └── model_evaluation
                                                                └── branching_decision
                                                                    ├── register_model
                                                                    └── reject_model
```

### Task Dependencies Explained

| Task | Depends On | Purpose |
|------|-----------|---------|
| `data_ingestion` | — | Loads CSV, logs shape and missing values, pushes path via XCom |
| `data_validation` | `data_ingestion` | Validates missing % in Age/Embarked; fails if > 30% |
| `handle_missing_values` | `data_validation` | Imputes Age (median) and Embarked (mode) |
| `feature_engineering` | `data_validation` | Creates FamilySize and IsAlone features |
| `data_encoding` | `handle_missing_values`, `feature_engineering` | Merges parallel outputs, encodes Sex/Embarked, drops irrelevant columns |
| `model_training` | `data_encoding` | Trains model, logs to MLflow |
| `model_evaluation` | `model_training` | Computes metrics, logs to MLflow |
| `branching_decision` | `model_evaluation` | BranchPythonOperator: routes to register or reject |
| `register_model` | `branching_decision` | Registers model in MLflow Registry |
| `reject_model` | `branching_decision` | Logs rejection reason |

**No cyclic dependencies** exist — every edge points downstream, forming a valid DAG.

**Parallel execution**: `handle_missing_values` and `feature_engineering` run concurrently after `data_validation`, both feeding into `data_encoding`.

---

## 3. Experiment Comparison Analysis

Three DAG runs were executed with different configurations:

| Run | Model Type | Key Hyperparameters | Accuracy | Precision | Recall | F1-Score |
|-----|-----------|--------------------|---------:|----------:|-------:|---------:|
| 1 | Random Forest | n_estimators=100, max_depth=5 | 0.7989 | 0.7969 | 0.6892 | 0.7391 |
| 2 | Random Forest | n_estimators=200, max_depth=10 | 0.8324 | 0.8333 | 0.7432 | 0.7857 |
| 3 | Logistic Regression | C=0.5, max_iter=300 | 0.7989 | 0.7714 | 0.7297 | 0.7500 |

### Results Analysis
- **Random Forest (Run 1)** with shallow trees (max_depth=5) achieved 79.89% accuracy. The conservative depth limited the model's ability to capture complex patterns, resulting in lower recall (68.92%). This model was **rejected** (accuracy < 0.80 threshold).
- **Random Forest (Run 2)** with deeper trees (max_depth=10, n_estimators=200) achieved the **best accuracy at 83.24%** with the highest precision (83.33%) and recall (74.32%). The additional depth allowed the model to capture more nuanced feature interactions. This was the **only model registered** in MLflow Model Registry.
- **Logistic Regression (Run 3)** achieved 79.89% accuracy — the same as Run 1. While it had better recall (72.97%) than the shallow Random Forest, it could not match the deeper Random Forest's performance. This model was **rejected**.

### Best Model Justification
**Run 2 (Random Forest, n_estimators=200, max_depth=10)** is the best-performing model because:
1. It achieved the highest accuracy (83.24%) — the only run exceeding the 0.80 registration threshold
2. It had the best precision (83.33%), meaning fewer false positive survival predictions
3. It had the best recall (74.32%), correctly identifying more actual survivors
4. The deeper trees captured non-linear feature interactions (e.g., Age × Pclass, Sex × FamilySize) that both the shallow RF and linear model missed

---

## 4. Failure and Retry Explanation

### Retry Configuration
The `data_validation` task is configured with:
```python
retries=2
retry_delay=timedelta(seconds=10)
```

### Intentional Failure Scenario
To demonstrate retry behavior:
1. Modify the Titanic CSV so that >30% of `Age` values are null
2. Trigger the DAG
3. `data_validation` raises a `ValueError` when it detects missing percentage exceeds 30%
4. Airflow automatically retries the task up to 2 times with 10-second delays
5. Each retry attempt is visible in the Airflow task log with timestamps

### What Happens on Failure
- The task's status changes to `up_for_retry` after the first failure
- After exhausting all retries, the task is marked as `failed`
- All downstream tasks are skipped (no partial pipeline execution)
- The Airflow UI shows the retry count and failure reason in the task instance details

### Default Retry (All Tasks)
All tasks have a default retry configuration of 2 retries with 30-second delays via `default_args`, ensuring transient failures (e.g., MLflow server temporarily unavailable) are handled gracefully.

---

## 5. Reflection Questions on Production Deployment

### How would this pipeline change for production?

1. **Data Source**: Replace static CSV with a database connection, API endpoint, or cloud storage (S3/GCS). Implement incremental data loading and data versioning (e.g., DVC).

2. **Scalability**: Switch from LocalExecutor to CeleryExecutor or KubernetesExecutor for distributed task execution. Use remote storage for MLflow artifacts (S3/GCS instead of local filesystem).

3. **Monitoring & Alerting**: Add email/Slack notifications on task failure. Implement data drift detection (e.g., Evidently AI) as a validation step. Set up model performance monitoring in production.

4. **CI/CD**: Automate DAG testing with pytest. Use GitOps to deploy DAG changes. Implement staging → production promotion workflow for models.

5. **Security**: Use Airflow Connections and Variables (encrypted) instead of environment variables for credentials. Implement RBAC for both Airflow and MLflow. Use secrets managers (Vault, AWS Secrets Manager).

6. **Model Serving**: Add a deployment task that pushes the registered model to a serving infrastructure (e.g., FastAPI endpoint, SageMaker, or Seldon Core). Implement A/B testing or canary deployments.

7. **Data Quality**: Add Great Expectations or similar data quality framework for comprehensive validation beyond simple missing-value checks.

8. **Scheduling**: Change from manual triggers to scheduled runs (e.g., daily/weekly) with SLA monitoring and backfill capabilities.
