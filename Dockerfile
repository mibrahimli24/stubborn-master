# syntax=docker/dockerfile:1
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade -r requirements.txt

COPY backend ./backend
COPY analysis ./analysis
COPY training ./training
COPY index.html admin.html .env.example ./
COPY mastering_brain.pth feature_scaler.pkl ./
RUN mkdir -p web_storage && chown -R appuser:appuser /app

USER appuser
EXPOSE 8001
VOLUME ["/app/web_storage"]
CMD ["uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8001", "--proxy-headers"]
