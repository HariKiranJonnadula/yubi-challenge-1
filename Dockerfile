FROM python:3.12.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY pyproject.toml README.md SUBMISSION.md /app/
COPY src /app/src
COPY tests /app/tests

RUN pip install --no-cache-dir setuptools==82.0.0 && \
    pip install --no-cache-dir --no-build-isolation ".[dev]"

RUN pytest -q

CMD ["python", "-m", "src.cli", "run"]
