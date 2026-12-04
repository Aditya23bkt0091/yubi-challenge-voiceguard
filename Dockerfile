# VoiceGuard - reproducible container. Build + full run finishes in about 2 minutes.
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

# Every dependency (including transitive ones) is pinned to an exact version
# AND a sha256 hash; pip refuses anything else.
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml ./
COPY config ./config
COPY data ./data
COPY src ./src
COPY tests ./tests

# Default: the full end-to-end run. Outputs land in /app/output
# (mount a folder there to keep dashboard.html and report.json).
ENTRYPOINT ["python", "-m", "voiceguard"]
CMD ["run-all", "--out", "/app/output"]
