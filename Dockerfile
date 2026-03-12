FROM apache/airflow:2.7.3-python3.10

USER airflow

RUN pip install --no-cache-dir \
    mlflow==2.9.2 \
    scikit-learn==1.3.2 \
    pandas==2.1.4 \
    numpy==1.26.2
