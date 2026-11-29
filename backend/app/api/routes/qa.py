"""Question answering API router."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request, status

from backend.app.core.config import settings
from backend.app.schemas.qa import AskRequest, AskResponse, SourceItem
from backend.app.services.generator import (
    MalformedModelOutputError,
    ProviderError,
    ProviderTimeoutError,
)
from backend.app.services.store import IndexConfigMismatchError, IndexUnavailableError

logger = logging.getLogger("docs_rag")
router = APIRouter(tags=["Q&A"])


@router.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question grounded in indexed documentation",
    description="Answers the question using only retrieved passages from the indexed documentation.",
)
async def ask_question(payload: AskRequest, request: Request) -> AskResponse:
    """Answer a user question strictly using indexed documentation and verified citations.

    Args:
        payload: Validated AskRequest containing the question string.
        request: FastAPI HTTP request instance containing app state and request context.

    Returns:
        AskResponse model containing answer text, refusal status, and verified source citations.

    Raises:
        HTTPException: If payload violates length constraints, index is missing, or upstream fails.
    """
    try:
        answer_service = getattr(request.app.state, "answer_service", None)
        cfg = getattr(request.app.state, "settings", settings)
        req_id = getattr(request.state, "request_id", "unknown")

        if len(payload.question) > cfg.max_question_chars:
            raise HTTPException(
                status_code=422,
                detail=f"Question exceeds maximum length of {cfg.max_question_chars} characters.",
            )

        if answer_service is None:
            raise HTTPException(status_code=503, detail="Answer service is not initialized.")

        try:
            generated = await asyncio.to_thread(answer_service.answer, payload.question)
        except (IndexUnavailableError, IndexConfigMismatchError) as exc:
            logger.warning("request_id=%s index_unavailable error=%s", req_id, exc)
            raise HTTPException(
                status_code=503,
                detail="Index unavailable or incompatible. Scrape and rebuild it.",
            ) from exc
        except ProviderTimeoutError as exc:
            logger.warning("request_id=%s provider_timeout", req_id)
            raise HTTPException(
                status_code=504,
                detail="Upstream language model timed out. Please retry.",
            ) from exc
        except MalformedModelOutputError as exc:
            logger.warning("request_id=%s malformed_model_output", req_id)
            raise HTTPException(
                status_code=502,
                detail="Upstream language model returned an unverifiable response.",
            ) from exc
        except ProviderError as exc:
            logger.warning("request_id=%s provider_error", req_id)
            raise HTTPException(
                status_code=503,
                detail="Upstream language model is currently unavailable.",
            ) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("request_id=%s unexpected_error type=%s", req_id, type(exc).__name__)
            raise HTTPException(
                status_code=500,
                detail="Internal server error.",
            ) from exc

        return AskResponse(
            answer=generated.answer,
            refused=generated.refused,
            sources=[
                SourceItem(
                    page_title=s.page_title,
                    canonical_url=s.canonical_url,
                    section=s.section,
                    section_url=s.section_url,
                )
                for s in generated.sources
            ],
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Internal server error.") from exc
