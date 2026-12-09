# KnowFlow

Multi-tenant enterprise knowledge platform powered by Retrieval-Augmented Generation (RAG).

KnowFlow allows organizations to manage their documentation and query it using natural language. It combines document ingestion, vector search, hybrid retrieval and LLM-powered answers with verifiable citations.

## Features

- Multi-tenant architecture with organization-level data isolation.
- Document upload, validation and version management.
- Text extraction and document processing.
- Configurable chunking and embedding generation.
- Vector search using PostgreSQL and pgvector.
- Hybrid retrieval combining semantic and full-text search.
- RAG pipeline with configurable context and token budgets.
- LLM integration through an abstract provider interface.
- Verifiable citations linked to source document chunks.
- Controlled abstention when evidence is insufficient.
- Integration and unit tests covering the core application workflows.

## Tech stack

- Python 3.13
- FastAPI
- Pydantic v2
- SQLAlchemy 2.x (async)
- PostgreSQL 18
- pgvector
- Alembic
- OpenAI SDK
- tiktoken
- Docker Compose
- uv
- Ruff
- BasedPyright
- pytest
- pytest-asyncio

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

- `DATABASE_URL` is used by local tests and development tools.
- `DATABASE_URL_DOCKER` is used by the API container.

Configure your OpenAI API key to enable LLM and embedding operations.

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

## Docker environments

KnowFlow uses separate Docker Compose configurations for development and production.

- `compose.yml`: base configuration used for production.
- `compose.dev.yml`: development overrides, including API hot reload.

Each environment uses an independent Compose project:

- `knowflow-dev`
- `knowflow-prod`

This keeps containers and volumes isolated between environments.

Development:

```bash
make up
```

Production:

```bash
make prod-up
```

The API and PostgreSQL services can be managed independently in each environment.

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

Integration tests use PostgreSQL and pgvector through Docker.

## Code quality

```bash
make lint
make format
make format-check
make typecheck
make check
make check-all
```

- `make check` runs linting, formatting validation, static typing and unit tests.
- `make check-all` also runs integration tests.

## Production

Production uses the base Docker Compose configuration.

Configure production environment variables on the deployment server or through a secrets manager. Do not commit production credentials.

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

Production API is published on localhost by default. Use a reverse proxy such as Nginx or Traefik for external access.

## Architecture

KnowFlow follows Clean Architecture and a Modular Monolith approach.

The application is designed as a multi-tenant SaaS platform with organization-level data isolation.

The codebase separates responsibilities into four layers:

- **Domain:** business entities, value objects, rules and interfaces.
- **Application:** use cases, orchestration, DTOs and application services.
- **Infrastructure:** database repositories, storage, embeddings, retrieval and external providers.
- **Presentation:** FastAPI routes, schemas and dependency injection.

Dependencies point inwards. Domain and application logic remain independent of infrastructure and external providers.

## Current roadmap

- M0: Foundation & Architecture (completed)
- M1: Multi-tenancy & Core Domain (completed)
- M2: Document Management & Ingestion (completed)
- M3: Chunking & Embeddings (completed)
- M4: Retrieval Engine (completed)
- M5: RAG Pipeline & Citations (completed)
- M6: Evaluation & Observability (planned)
- M7: Hardening & Release (planned)
