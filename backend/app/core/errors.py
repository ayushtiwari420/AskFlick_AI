"""Sanitized error types and OpenAI-compatible / OpenRouter exception translation."""

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)


class ModelServiceError(RuntimeError):
    """Base sanitized error for LLM and embedding inference failures."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "model_error",
        status_code: int = 502,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.status_code = status_code


class ModelConnectionError(ModelServiceError):
    def __init__(self, message: str = "Unable to connect to the model provider.") -> None:
        super().__init__(message, error_type="connection_error", status_code=503)


class ModelAuthenticationError(ModelServiceError):
    def __init__(
        self, message: str = "Model provider authentication failed. Check API credentials."
    ) -> None:
        super().__init__(message, error_type="authentication_error", status_code=502)


class ModelNotFoundError(ModelServiceError):
    def __init__(
        self, message: str = "Configured model is unavailable on the provider."
    ) -> None:
        super().__init__(message, error_type="model_unavailable", status_code=502)


class ModelRateLimitError(ModelServiceError):
    def __init__(
        self, message: str = "Model provider rate limit exceeded. Please try again later."
    ) -> None:
        super().__init__(message, error_type="rate_limit", status_code=429)


class ModelTimeoutError(ModelServiceError):
    def __init__(self, message: str = "Model provider request timed out.") -> None:
        super().__init__(message, error_type="timeout", status_code=504)


class ModelResponseError(ModelServiceError):
    def __init__(
        self, message: str = "Model provider returned an invalid or empty response."
    ) -> None:
        super().__init__(message, error_type="invalid_response", status_code=502)


def translate_openai_error(exc: Exception, operation: str = "inference") -> ModelServiceError:
    """
    Map OpenAI SDK / transport exceptions to sanitized ModelServiceError instances.
    Never includes API keys, headers, or document contents in the returned message.
    """
    if isinstance(exc, ModelServiceError):
        return exc

    if isinstance(exc, (APITimeoutError, TimeoutError)):
        return ModelTimeoutError(f"Model {operation} request timed out.")

    if isinstance(exc, APIConnectionError):
        return ModelConnectionError(f"Failed to connect to the model provider during {operation}.")

    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        return ModelAuthenticationError(
            f"Authentication failed with the model provider during {operation}."
        )

    if isinstance(exc, NotFoundError):
        return ModelNotFoundError(
            f"Requested model or endpoint was not found during {operation}."
        )

    if isinstance(exc, RateLimitError):
        return ModelRateLimitError(
            f"Model provider rate limit exceeded during {operation}. Please retry shortly."
        )

    if isinstance(exc, BadRequestError):
        return ModelResponseError(
            f"Model provider rejected the {operation} request."
        )

    if isinstance(exc, APIStatusError):
        return ModelResponseError(
            f"Model provider returned HTTP {exc.status_code} during {operation}."
        )

    if isinstance(exc, OpenAIError):
        return ModelResponseError(
            f"Model provider error occurred during {operation}."
        )

    return ModelResponseError(
        f"Unexpected failure during model {operation}."
    )


def extract_http_status(exc: Exception) -> int | None:
    """Safely extract an HTTP status code from SDK or httpx exceptions without leaking payloads."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status

    raw_response = getattr(exc, "raw_response", None) or getattr(exc, "response", None)
    raw_status = getattr(raw_response, "status_code", None)
    if isinstance(raw_status, int):
        return raw_status

    return None


def translate_provider_error(
    exc: Exception,
    operation: str = "inference",
) -> ModelServiceError:
    """
    Map native OpenRouter SDK, httpx transport, and OpenAI SDK exceptions
    to sanitized ModelServiceError instances with accurate HTTP status codes.
    """
    if isinstance(exc, ModelServiceError):
        return exc

    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return ModelTimeoutError(f"Model {operation} request timed out.")

    if isinstance(exc, httpx.NetworkError):
        return ModelConnectionError(
            f"Unable to reach the model provider during {operation}."
        )

    exc_name = type(exc).__name__
    http_status = extract_http_status(exc)

    if exc_name in {
        "RequestTimeoutResponseError",
        "GatewayTimeoutResponseError",
        "EdgeNetworkTimeoutResponseError",
    } or http_status in {408, 504, 524}:
        return ModelTimeoutError(f"Model {operation} request timed out.")

    if exc_name == "TooManyRequestsResponseError" or http_status == 429:
        return ModelRateLimitError(
            f"Model provider rate limit exceeded during {operation}. Please retry shortly."
        )

    if exc_name in {
        "ServiceUnavailableResponseError",
        "ProviderOverloadedResponseError",
    } or http_status in {503, 529}:
        return ModelConnectionError(
            f"Model provider is temporarily unavailable during {operation}."
        )

    if exc_name in {"UnauthorizedResponseError", "ForbiddenResponseError"} or http_status in {401, 403}:
        return ModelAuthenticationError(
            f"Authentication failed with the model provider during {operation}."
        )

    if exc_name in {"NotFound", "NotFoundResponseError"} or http_status == 404:
        return ModelNotFoundError(
            f"Requested model or endpoint was not found during {operation}."
        )

    if exc_name in {
        "BadGateway",
        "BadGatewayResponseError",
        "ResponseValidationError",
        "NoResponseError",
        "InternalServerError",
        "InternalServerResponseError",
        "BadRequestResponseError",
    } or (http_status is not None and http_status >= 400):
        return ModelResponseError(
            f"Model provider returned an invalid upstream response during {operation}."
        )

    return translate_openai_error(exc, operation=operation)
