FROM python:3.11-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt uvicorn
COPY app app
COPY src src
COPY checkpoints checkpoints
COPY data/processed/scaler.json data/processed/scaler.json
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
