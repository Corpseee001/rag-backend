"""Domain exceptions mapped to HTTP responses by the API layer."""


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnsupportedFileTypeError(AppError):
    status_code = 415
    code = "unsupported_file_type"


class FileTooLargeError(AppError):
    status_code = 413
    code = "file_too_large"


class InvalidDocumentError(AppError):
    status_code = 422
    code = "invalid_document"


class EmptyDocumentError(AppError):
    status_code = 422
    code = "empty_document"


class InvalidParametersError(AppError):
    status_code = 422
    code = "invalid_parameters"


class DocumentNotFoundError(AppError):
    status_code = 404
    code = "document_not_found"


class ExternalServiceError(AppError):
    status_code = 502
    code = "external_service_error"
