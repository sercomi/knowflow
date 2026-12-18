# KnowFlow Architecture

## 1. Architectural style

KnowFlow uses a **Modular Monolith** organized around **Clean Architecture**.

The application is structured into four layers:

- **Domain:** business entities, value objects, domain rules and repository interfaces.
- **Application:** use cases, orchestration, DTOs and application ports.
- **Infrastructure:** persistence, storage, document processing, embeddings and external provider adapters.
- **Presentation:** FastAPI routes, request/response schemas and dependency injection.

Dependencies point inwards. Domain and application logic must not depend on frameworks or concrete infrastructure implementations.

## 2. Multi-tenancy

KnowFlow is designed as a multi-tenant SaaS platform. Organizations are the primary isolation boundary.

Tenant isolation is enforced through:

- Organization-scoped application queries and repository operations.
- Organization identifiers propagated through application use cases.
- Composite foreign keys that enforce tenant consistency at the database level.
- Integration tests covering organization-scoped data access.

PostgreSQL Row-Level Security (RLS) is intentionally not implemented. Isolation currently relies on application-level enforcement and database constraints.

## 3. Persistence

KnowFlow uses:

- PostgreSQL for relational persistence.
- pgvector for vector similarity search.
- SQLAlchemy 2.x with asynchronous sessions.
- Alembic for database schema migrations.

Repositories implement application-defined interfaces, keeping persistence details outside the domain and application layers.

## 4. Document management and ingestion

Documents belong to an organization and support version management.

The ingestion pipeline includes:

1. Document validation and text extraction.
2. Text normalization and processing.
3. Configurable text chunking.
4. Embedding generation.
5. Persistence of document chunks and embeddings.

Document versions provide a stable reference for the content used during retrieval and evaluation.

## 5. Retrieval and RAG

The retrieval engine supports semantic vector search and PostgreSQL full-text search.

Hybrid retrieval combines both result sets using Reciprocal Rank Fusion (RRF).

The RAG pipeline:

1. Retrieves relevant document chunks.
2. Builds a context within configurable token budgets.
3. Generates an answer through an abstract LLM provider interface.
4. Validates citations against retrieved source chunks.
5. Abstains when the available evidence is insufficient.

Citation references are resolved by the backend rather than trusted directly from generated LLM output.

## 6. Evaluation

KnowFlow includes a reproducible evaluation subsystem.

### Evaluation datasets

- Datasets contain versioned evaluation cases.
- Draft versions can be modified.
- Published versions are immutable.
- Evaluation runs reference a specific published version.

### Evaluation metrics

Retrieval evaluation includes:

- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)

Answer evaluation includes:

- Faithfulness
- Answer Relevancy
- Citation Accuracy

### Regression evaluation

Evaluation runs persist aggregate metrics and individual case results.

Runs can be compared when they share the same dataset, published version and evaluation mode.

Metric differences are calculated against configurable thresholds to identify regressions, improvements and unchanged results.

Individual case failures do not prevent the remaining cases from being evaluated.

## 7. Observability

KnowFlow records operational metrics for relevant application operations.

Recorded information includes:

- Organization.
- Operation type.
- Provider and model.
- Token usage.
- Execution latency.
- Execution status and error type.

Observability is designed to avoid storing prompts, generated answers or document contents.

Cost tracking is not yet calculated because reliable provider pricing is not currently configured.

## 8. Background processing and execution

The current implementation executes evaluation runs through the application use case and persists their progress and results.

Automatic recovery of runs interrupted by abrupt process termination is not currently implemented.

A background worker and recovery mechanism can be introduced as a future extension without changing the core evaluation domain model.

## 9. Technology stack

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
