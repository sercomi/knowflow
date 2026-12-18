# KnowFlow

Multi-tenant enterprise knowledge platform powered by Retrieval-Augmented Generation (RAG).

KnowFlow allows organizations to manage their documentation and query it using natural language. It combines document ingestion, vector search, hybrid retrieval and LLM-powered answers with verifiable citations.

## Features

### Document management and ingestion

- Multi-tenant architecture with organization-level data isolation.
- Document upload, validation and version management.
- Text extraction and document processing.
- Configurable chunking and embedding generation.

### Retrieval and RAG

- Vector search using PostgreSQL and pgvector.
- Hybrid retrieval combining semantic and full-text search.
- RAG pipeline with configurable context and token budgets.
- LLM integration through an abstract provider interface.
- Verifiable citations linked to source document chunks.
- Controlled abstention when evidence is insufficient.

### Evaluation and observability

- Retrieval evaluation using Recall@K, Precision@K, MRR and nDCG@K.
- Answer evaluation using Faithfulness, Answer Relevancy and Citation Accuracy.
- Versioned evaluation datasets with published, immutable versions.
- Reproducible evaluation runs with persisted per-case results.
- Regression comparison between evaluation runs.
- Operation metrics including provider, model, token usage, latency and status.

### Quality

- Unit and integration tests covering core application workflows.
- Static type checking, linting and formatting validation.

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

Apply database migrations:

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

## Make commands

### Development

| Command        | Description                    |
| -------------- | ------------------------------ |
| `make up`      | Start development environment  |
| `make down`    | Stop development environment   |
| `make restart` | Restart development containers |
| `make logs`    | Follow development logs        |
| `make build`   | Build development images       |
| `make ps`      | Show development containers    |
| `make db`      | Start PostgreSQL only          |

### Production

| Command           | Description                  |
| ----------------- | ---------------------------- |
| `make prod-up`    | Start production environment |
| `make prod-down`  | Stop production environment  |
| `make prod-logs`  | Follow production logs       |
| `make prod-ps`    | Show production containers   |
| `make prod-build` | Build production images      |

### Database migrations

| Command                             | Description                      |
| ----------------------------------- | -------------------------------- |
| `make migrate`                      | Apply development migrations     |
| `make prod-migrate`                 | Apply production migrations      |
| `make migrate-create message="..."` | Generate a new Alembic migration |

### Tests and quality

| Command                 | Description                                        |
| ----------------------- | -------------------------------------------------- |
| `make test-unit`        | Run unit tests                                     |
| `make test-integration` | Run integration tests                              |
| `make test`             | Run all tests                                      |
| `make lint`             | Run Ruff lint                                      |
| `make format`           | Format source code                                 |
| `make format-check`     | Check code formatting                              |
| `make typecheck`        | Run BasedPyright                                   |
| `make check`            | Run lint, formatting, type checking and unit tests |
| `make check-all`        | Run all quality checks and integration tests       |
| `make help`             | Show available commands                            |

## Testing

Tests are organized into unit and integration suites.

- Unit tests run without external infrastructure.
- Integration tests use PostgreSQL and pgvector through Docker.

## Production deployment

Production uses the base Docker Compose configuration (`compose.yml`).

Configure production environment variables on the deployment server or through a secrets manager. Never commit production credentials.

Start the production environment:

```
make prod-up
```

Apply database migrations:

```
make prod-migrate
```

Check production containers and logs:

```
make prod-ps
make prod-logs
```

Stop the production environment:

```
make prod-down
```

The API is published on localhost by default. Use a reverse proxy such as Nginx or Traefik for external access.

## Architecture

KnowFlow follows Clean Architecture and a Modular Monolith approach.

The application is designed as a multi-tenant SaaS platform with organization-level data isolation.

### Architectural layers

- **Domain:** business entities, value objects, domain rules and repository interfaces.
- **Application:** use cases, orchestration, DTOs and application ports.
- **Infrastructure:** SQLAlchemy repositories, PostgreSQL persistence, document processing, embeddings and external provider adapters.
- **Presentation:** FastAPI routes, request/response schemas and dependency injection.

Dependencies point inwards. Domain and application logic remain independent of frameworks and infrastructure implementations.

### Multi-tenancy

Data isolation is enforced through organization-scoped application queries and repository operations.

Composite foreign keys reinforce tenant consistency at the database level. PostgreSQL Row-Level Security (RLS) is intentionally not used in the current implementation.

### Retrieval and RAG

The retrieval engine combines semantic vector search and PostgreSQL full-text search using Reciprocal Rank Fusion (RRF).

The RAG pipeline builds token-budgeted contexts, generates answers through an abstract LLM provider interface and validates citations against retrieved source chunks.

### Evaluation and observability

Evaluation datasets use immutable published versions to ensure reproducible experiments.

Evaluation runs persist per-case results and support comparisons between executions to detect metric regressions.

Operation metrics record provider, model, token usage, latency and execution status without persisting prompts or generated answers.

## Current roadmap

- M0: Foundation & Architecture (completed)
- M1: Multi-tenancy & Core Domain (completed)
- M2: Document Management & Ingestion (completed)
- M3: Chunking & Embeddings (completed)
- M4: Retrieval Engine (completed)
- M5: RAG Pipeline & Citations (completed)
- M6: Evaluation & Observability (completed)
- M7: Hardening & Release (in progress)
