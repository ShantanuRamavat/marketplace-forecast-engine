# Training image for the Vertex AI job. WRITTEN, NOT RUN.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY infra/ci-requirements.txt .
RUN pip install --no-cache-dir -r ci-requirements.txt
COPY src/ src/
COPY configs/ configs/
ENV PYTHONPATH=/app/src
ENTRYPOINT ["python", "-m", "mfe.forecast.backtest"]
