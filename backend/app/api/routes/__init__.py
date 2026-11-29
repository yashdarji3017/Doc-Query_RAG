"""API routes package."""

from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.qa import router as qa_router

__all__ = ["health_router", "qa_router"]
