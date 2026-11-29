"""Main FastAPI application entrypoint for Grounded Documentation Q&A."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from backend.app.api.routes import health_router, qa_router
from backend.app.core.config import Settings, settings
from backend.app.core.logging import logger
from backend.app.services.rag_service import AnswerService


def create_app(
    custom_settings: Settings | None = None,
    service: AnswerService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance.

    Args:
        custom_settings: Optional application settings override.
        service: Optional pre-configured AnswerService instance.

    Returns:
        Configured FastAPI application instance with routes, middleware, and exception handlers.
    """
    try:
        cfg = custom_settings or Settings.from_env()

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            try:
                logger.info("Starting %s v%s", cfg.APP_NAME, cfg.APP_VERSION)
                if service is not None:
                    app.state.answer_service = service
                elif getattr(app.state, "answer_service", None) is None:
                    app.state.answer_service = AnswerService(cfg)
                yield
            finally:
                logger.info("Shutting down %s", cfg.APP_NAME)

        app = FastAPI(
            title=cfg.APP_NAME,
            version=cfg.APP_VERSION,
            description="Grounded Documentation Q&A Service with FastAPI, ChromaDB, and Gemini.",
            docs_url="/docs",
            redoc_url="/redoc",
            openapi_url="/openapi.json",
            lifespan=lifespan,
        )
        app.state.settings = cfg
        if service is not None:
            app.state.answer_service = service

        @app.middleware("http")
        async def request_id_middleware(
            request: Request,
            call_next,
        ) -> Response:
            try:
                request_id = str(uuid.uuid4())
                request.state.request_id = request_id
                response = await call_next(request)
                response.headers["X-Request-ID"] = request_id
                return response
            except Exception:
                return await call_next(request)

        @app.exception_handler(RequestValidationError)
        async def validation_exception_handler(
            request: Request, exc: RequestValidationError
        ) -> Response:
            try:
                logger.warning("Request validation error on %s: %s", request.url.path, exc.errors())
                return await request_validation_exception_handler(request, exc)
            except Exception:
                return JSONResponse(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    content={"detail": "Request validation failed."},
                )

        @app.exception_handler(TimeoutError)
        async def timeout_exception_handler(request: Request, exc: TimeoutError) -> JSONResponse:
            try:
                logger.error("Timeout processing request on %s: %s", request.url.path, exc)
                return JSONResponse(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    content={"detail": "Processing timed out. Please try again."},
                )
            except Exception:
                return JSONResponse(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    content={"detail": "Gateway timeout."},
                )

        @app.get(
            "/",
            tags=["Root"],
            summary="API Root Information and Directory",
            description="Provides an overview of the Grounded Documentation Q&A service and available endpoints.",
        )
        async def root() -> dict[str, object]:
            try:
                return {
                    "service": cfg.APP_NAME,
                    "version": cfg.APP_VERSION,
                    "status": "operational",
                    "documentation": {
                        "swagger_ui": "/docs",
                        "redoc": "/redoc",
                        "openapi_json": "/openapi.json",
                    },
                    "endpoints": {
                        "root": "/",
                        "health": "/health",
                        "ask": "/ask",
                        "api_v1_prefix": "/api/v1",
                    },
                }
            except Exception as exc:
                raise RuntimeError(f"Failed to generate root endpoint response: {exc}") from exc

        app.include_router(health_router, prefix="/api/v1")
        app.include_router(qa_router, prefix="/api/v1")
        app.include_router(health_router, include_in_schema=False)
        app.include_router(qa_router, include_in_schema=False)

        return app
    except Exception as exc:
        raise RuntimeError(f"Failed to create FastAPI application: {exc}") from exc


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=settings.DEBUG)
