# KnowFlow architecture

## Architectural style

KnowFlow uses a modular monolith organized around Clean Architecture.

- `domain`: business entities, value objects, rules, and ports.
- `application`: use cases and application orchestration.
- `infrastructure`: adapters for persistence, storage, and external providers.
- `presentation`: FastAPI routes, request/response schemas, and dependencies.

Dependencies point inward. Domain must not depend on FastAPI, SQLAlchemy,
LangChain, or concrete infrastructure implementations.

## Initial implementation scope

M0.1 establishes the Python package, configuration, API entry point,
health endpoint, tests, and quality tooling. Database integration is M0.2+.
