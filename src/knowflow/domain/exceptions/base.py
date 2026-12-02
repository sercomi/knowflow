class DomainError(Exception):
    """Base para errores de dominio."""


class EntityNotFoundError(DomainError):
    """La entidad solicitada no existe."""


class DuplicateEntityError(DomainError):
    """La entidad ya existe."""


class BusinessRuleViolationError(DomainError):
    """Una operación incumple una regla de negocio."""


class PermissionDeniedError(DomainError):
    """El usuario no tiene permisos para realizar la operación."""


class EmailAlreadyRegisteredError(DomainError):
    """Raised when an email address is already registered."""
