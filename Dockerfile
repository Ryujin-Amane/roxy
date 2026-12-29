# Root Dockerfile (auto-detected by Render when choosing Docker runtime).
# Built to fit Render Free Tier (512 MB RAM) with pre-built wheels.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_PREFER_BINARY=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# ffmpeg (fallback + audio probing), ca-certificates (TLS for Telegram/Shazam/Gemini),
# and libgomp1 (used by compiled numerical wheels).
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    ca-certificates \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md LICENSE ./
RUN pip install --upgrade pip setuptools wheel && \
    pip install --prefer-binary -r requirements.txt

COPY src ./src
RUN pip install --no-deps --no-build-isolation -e . && \
    mkdir -p /app/data /app/tmp /tmp/matplotlib

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8080}/ping" || exit 1

CMD ["python", "-m", "roxy"]
