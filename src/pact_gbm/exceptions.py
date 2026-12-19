class PactError(Exception):
    """Actionable data, configuration, or scientific protocol failure."""


class DataError(PactError):
    """Invalid or insufficient observed data."""


class ResourceError(PactError):
    """A configured resource limit would be exceeded."""


class UnavailableError(PactError):
    """A requested analysis cannot be estimated from the supplied data."""
