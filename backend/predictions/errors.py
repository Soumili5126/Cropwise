"""Consistent JSON error responses for REST framework errors."""

from rest_framework.views import exception_handler


def api_exception_handler(exc, context):
    response = exception_handler(exc, context)
    if response is None:
        return None
    detail = response.data
    if isinstance(detail, dict) and "detail" in detail:
        message = str(detail["detail"])
        details = None
    else:
        message = "Request validation failed."
        details = detail
    response.data = {
        "success": False,
        "error": {
            "code": getattr(exc, "default_code", "request_error"),
            "message": message,
            "details": details,
        },
    }
    return response
