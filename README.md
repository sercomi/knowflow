# KnowFlow

Multi-tenant enterprise knowledge platform powered by Retrieval-Augmented Generation.

## Tech stack

- Python 3.13
- FastAPI
- SQLAlchemy 2.x
- PostgreSQL 18
- pgvector
- Alembic
- Docker Compose
- uv
- Ruff
- BasedPyright
- pytest

## Requirements

- Docker Engine
- Docker Compose v2
- Python 3.13+
- uv

## Getting started

### 1. Install dependencies

```bash
uv sync --all-groups
```

### 2. Configure environment

```bash
cp .env.example .env
```

Review the database credentials and connection URLs.

`DATABASE_URL` is used by local tests.

`DATABASE_URL_DOCKER` is used by the API container.

### 3. Start development environment

```bash
make up
```

The API and PostgreSQL run inside Docker.

API documentation:

http://localhost:8000/docs

Health check:

http://localhost:8000/health

### 4. Database migrations

```bash
make migrate
```

## Development commands

| Command        | Description                   |
| -------------- | ----------------------------- |
| `make up`      | Start development environment |
| `make down`    | Stop development environment  |
| `make restart` | Restart containers            |
| `make logs`    | Follow application logs       |
| `make build`   | Build development images      |
| `make ps`      | Show container status         |
| `make db`      | Start PostgreSQL only         |
| `make migrate` | Apply database migrations     |

## Tests

Tests and quality checks run locally using uv.

```bash
make test-unit
make test-integration
make test
```

Integration tests automatically start PostgreSQL through Docker.

## Code quality

```bash
make lint
make format
make format-check
make typecheck
make check
make check-all
```

`make check` runs linting, formatting validation, static typing and unit tests.

`make check-all` also runs integration tests.

## Production

Create the production environment file:

```bash
cp .env.prod.example .env.prod
```

Configure strong database credentials and the production database URL.

Start production:

```bash
make prod-up
```

Apply migrations:

```bash
make prod-migrate
```

Stop production:

```bash
make prod-down
```

Production API is published on localhost by default.
Use a reverse proxy such as Nginx or Traefik for external access.

## Architecture

KnowFlow follows Clean Architecture and a Modular Monolith approach.

The application is designed as a multi-tenant SaaS platform with organization-level data isolation.

## Current roadmap

- M0: Foundation & Architecture
- M1: Multi-tenancy & Core Domain
- M2: Document Management & Ingestion
- M3: Chunking & Embeddings
- M4: Retrieval Engine
- M5: RAG & Citations
- M6: Evaluation & Observability
- M7: Hardening & Release
