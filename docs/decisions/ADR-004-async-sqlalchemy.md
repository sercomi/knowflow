# ADR-004: Async SQLAlchemy

- Status: Accepted
- Decision: Use SQLAlchemy 2.x AsyncSession for application database access.
- Context: FastAPI endpoints and ingestion workflows will be asynchronous.
- Consequences: Async sessions must be scoped to a request or task.
