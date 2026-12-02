FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    KVHAWK_HOME=/var/lib/kvhawk

RUN groupadd --system --gid 10001 kvhawk \
    && useradd --system --uid 10001 --gid kvhawk --create-home --shell /usr/sbin/nologin kvhawk \
    && mkdir -p /app /var/lib/kvhawk \
    && chown -R kvhawk:kvhawk /app /var/lib/kvhawk

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m pip install --no-cache-dir . \
    && chown -R kvhawk:kvhawk /app /var/lib/kvhawk

USER kvhawk

EXPOSE 8420

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; resp = urllib.request.urlopen('http://127.0.0.1:8420/health', timeout=3); sys.exit(0 if resp.status == 200 else 1)"]

CMD ["kvhawkd", "--host", "0.0.0.0", "--port", "8420", "--mode", "hybrid_cpu"]
