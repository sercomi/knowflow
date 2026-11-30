# ADR-006: Document storage abstraction

- Status: Accepted
- Decision: Start with local filesystem storage behind a DocumentStorage port.
- Context: Local Docker volumes are sufficient for development and the initial MVP.
- Consequences: Application use cases do not depend on filesystem paths.
