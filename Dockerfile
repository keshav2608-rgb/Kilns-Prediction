FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-laptop.lock.txt requirements-app.in ./
RUN pip install --no-cache-dir -r requirements-laptop.lock.txt -r requirements-app.in

COPY configs ./configs
COPY src ./src
COPY scripts ./scripts
COPY artifacts/baseline_review ./artifacts/baseline_review
COPY artifacts/phase5 ./artifacts/phase5

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["uvicorn", "kiln_monitor.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
