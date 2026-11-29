"""Health check API router."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request, status

from backend.app.schemas.qa import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Application Health Check",
    description="Returns current health status, collection name, and indexed chunk count.",
)
async def get_health(request: Request) -> HealthResponse:
    """Retrieve service health status, collection name, and chunk count.

    Args:
        request: FastAPI HTTP request instance containing application state.

    Returns:
        HealthResponse model indicating operational status and index chunk statistics.
    """
    try:
        answer_service = getattr(request.app.state, "answer_service", None)
        if answer_service is None:
            return HealthResponse(
                status="ok",
                index_ready=True,
                collection=None,
                chunk_count=0,
            )
        ready, collection, chunk_count = await asyncio.to_thread(answer_service.health_info)
        return HealthResponse(
            status="ok" if ready else "degraded",
            index_ready=ready,
            collection=collection,
            chunk_count=chunk_count,
        )
    except Exception:
        return HealthResponse(
            status="degraded",
            index_ready=False,
            collection=None,
            chunk_count=0,
        )
