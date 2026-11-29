"""Structured logging setup with request ID context."""

from __future__ import annotations

import contextvars
import logging
import sys

current_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_request_id", default=None
)


class RequestContextFilter(logging.Filter):
    """Filter that injects the current execution request_id into log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Inject request ID context variable value into standard log record.

        Args:
            record: Python logging LogRecord instance to enrich with request context.

        Returns:
            Boolean True indicating record processing should proceed.
        """
        try:
            request_id = current_request_id_var.get()
            record.request_id = request_id if request_id else "-"
            return True
        except Exception:
            record.request_id = "-"
            return True


def setup_logging(debug: bool = False) -> logging.Logger:
    """Configure structured console logging with request ID tracking.

    Args:
        debug: Boolean flag indicating whether to set logging level to DEBUG or INFO.

    Returns:
        Configured Logger instance ready for structured console output.
    """
    try:
        app_logger = logging.getLogger("docs_rag")
        app_logger.setLevel(logging.DEBUG if debug else logging.INFO)

        if not app_logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setLevel(logging.DEBUG if debug else logging.INFO)

            formatter = logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] [req:%(request_id)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
            handler.setFormatter(formatter)
            handler.addFilter(RequestContextFilter())
            app_logger.addHandler(handler)

        return app_logger
    except Exception as exc:
        fallback = logging.getLogger("docs_rag")
        fallback.warning("Failed to configure structured logging handler: %s", exc)
        return fallback


logger = setup_logging()
