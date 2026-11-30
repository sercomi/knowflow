# ADR-002: Clean Architecture

- Status: Accepted
- Decision: Organize code into domain, application, infrastructure, and presentation.
- Context: Business rules must remain independent of frameworks and providers.
- Consequences: Infrastructure implements ports defined by inner layers.
