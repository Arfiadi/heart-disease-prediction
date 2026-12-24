FROM python:3.11-slim AS builder

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    HOME="/home/appuser" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CDSS_AUDIT_LOG_PATH="/tmp/audit_events.jsonl" \
    CDSS_ALLOW_LIVE_LLM="true"

RUN groupadd --system appuser \
    && useradd --system --gid appuser --home-dir /home/appuser --create-home appuser \
    && mkdir -p /app/data/processed /app/logs

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

COPY app.py ./
COPY src/ ./src/
COPY assets/ ./assets/
COPY data/guidelines/ ./data/guidelines/
COPY data/reference/ ./data/reference/
COPY data/processed/dataset_card.json ./data/processed/dataset_card.json
COPY artifacts/ ./artifacts/

RUN chown -R appuser:appuser /app /home/appuser

USER appuser

EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3); sys.exit(0 if r.status == 200 and r.read().decode().strip() == 'ok' else 1)"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
