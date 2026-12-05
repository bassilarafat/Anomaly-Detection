# Written but NOT built or run in the environment where the project was developed.
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn scikit-learn numpy pandas scipy joblib pydantic
COPY src/ /app/src/
COPY outputs/models/ /app/outputs/models/
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "anomaly.api:app", "--host", "0.0.0.0", "--port", "8000"]
