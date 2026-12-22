# syntax=docker/dockerfile:1
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN useradd --create-home --uid 10001 appuser

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY backend ./backend
COPY engine ./engine
COPY frontend ./frontend
COPY models ./models
RUN python -m engine.maest
RUN mkdir -p web_storage && chown -R appuser:appuser web_storage

USER appuser
EXPOSE 8001
VOLUME ["/app/web_storage"]
CMD ["uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8001", "--proxy-headers"]
