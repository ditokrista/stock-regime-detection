"""Custom exceptions for regime detection system."""


class RegimeDetectionError(Exception):
    """Base exception for regime detection system."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


class DataError(RegimeDetectionError):
    """Exception raised for data-related errors."""

    def __init__(
        self,
        message: str,
        symbol: str | None = None,
        date_range: tuple | None = None,
        **kwargs,
    ):
        details = kwargs
        if symbol:
            details["symbol"] = symbol
        if date_range:
            details["date_range"] = date_range
        super().__init__(message, details)


class ModelFitError(RegimeDetectionError):
    """Exception raised when model fitting fails."""

    def __init__(
        self,
        message: str,
        model_type: str | None = None,
        n_samples: int | None = None,
        **kwargs,
    ):
        details = kwargs
        if model_type:
            details["model_type"] = model_type
        if n_samples is not None:
            details["n_samples"] = n_samples
        super().__init__(message, details)


class PublishError(RegimeDetectionError):
    """Exception raised when publishing signals fails."""

    def __init__(
        self,
        message: str,
        publisher_type: str | None = None,
        signal_id: str | None = None,
        **kwargs,
    ):
        details = kwargs
        if publisher_type:
            details["publisher_type"] = publisher_type
        if signal_id:
            details["signal_id"] = signal_id
        super().__init__(message, details)


class ConfigurationError(RegimeDetectionError):
    """Exception raised for configuration errors."""

    def __init__(
        self,
        message: str,
        config_path: str | None = None,
        missing_key: str | None = None,
        **kwargs,
    ):
        details = kwargs
        if config_path:
            details["config_path"] = config_path
        if missing_key:
            details["missing_key"] = missing_key
        super().__init__(message, details)


class ValidationError(RegimeDetectionError):
    """Exception raised for validation errors."""

    def __init__(
        self,
        message: str,
        field: str | None = None,
        value: any = None,
        **kwargs,
    ):
        details = kwargs
        if field:
            details["field"] = field
        if value is not None:
            details["value"] = str(value)
        super().__init__(message, details)
