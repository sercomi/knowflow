# syntax=docker/dockerfile:1

ARG PYTHON_IMAGE=python:3.13.18-slim-trixie

FROM ${PYTHON_IMAGE} AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
  PYTHONUNBUFFERED=1 \
  UV_LINK_MODE=copy

WORKDIR /app

RUN apt-get update \
  && apt-get install -y --no-install-recommends libmagic1t64 \
  && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

# --------------------------------------------------
# Development
# --------------------------------------------------
FROM base AS development

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --group dev --no-install-project

COPY README.md ./
COPY src ./src
COPY alembic.ini ./
COPY alembic ./alembic

RUN uv sync --frozen --group dev

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "knowflow.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# --------------------------------------------------
# Production dependencies
# --------------------------------------------------
FROM base AS production-builder

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY alembic.ini ./
COPY alembic ./alembic

RUN uv sync --frozen --no-dev

# --------------------------------------------------
# Production runtime
# --------------------------------------------------
FROM ${PYTHON_IMAGE} AS production

ENV PYTHONDONTWRITEBYTECODE=1 \
  PYTHONUNBUFFERED=1 \
  PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN apt-get update \
  && apt-get install -y --no-install-recommends libmagic1t64 \
  && rm -rf /var/lib/apt/lists/*

RUN groupadd --system app \
  && useradd --system --gid app --create-home app

COPY --from=production-builder --chown=app:app /app/.venv /app/.venv
COPY --from=production-builder --chown=app:app /app/src /app/src
COPY --from=production-builder --chown=app:app /app/alembic.ini /app/alembic.ini
COPY --from=production-builder --chown=app:app /app/alembic /app/alembic

USER app

EXPOSE 8000

CMD ["uvicorn", "knowflow.main:app", "--host", "0.0.0.0", "--port", "8000"]

