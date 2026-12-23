# Forecast API. Models and processed data are mounted read-only at run time.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY infra/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY configs/ configs/
# mfe/config.py creates its working folders on import, so the user must own /app.
RUN useradd --create-home app && mkdir -p reports data/raw data/interim data/processed models && chown -R app /app
USER app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "mfe.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
