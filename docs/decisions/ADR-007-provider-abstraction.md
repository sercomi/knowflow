# ADR-007: Provider abstraction

- Status: Accepted
- Decision: Define provider ports independently of LangChain and vendor SDKs.
- Context: Embedding and generation providers may change.
- Consequences: Provider-specific models and SDK objects must not leak into Domain.
