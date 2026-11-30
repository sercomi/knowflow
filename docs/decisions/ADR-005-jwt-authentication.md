# ADR-005: JWT authentication

- Status: Accepted
- Decision: Use short-lived access tokens and rotating refresh tokens.
- Context: KnowFlow exposes an API for multiple organizations.
- Consequences: Refresh tokens are stored hashed and revocable; authorization
  is enforced using organization membership and roles.
