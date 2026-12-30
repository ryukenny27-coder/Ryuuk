FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --uid 10001 --create-home ryuuk \
    && mkdir /data && chown ryuuk:ryuuk /data
COPY ryuuk ./ryuuk
USER ryuuk
ENV RYUUK_DB=/data/ryuuk.db RYUUK_STATE_DIR=/data/state
HEALTHCHECK --interval=60s --timeout=10s --start-period=120s --retries=3 \
    CMD ["python", "-m", "ryuuk.health"]
CMD ["python", "-m", "ryuuk.main", "live"]
