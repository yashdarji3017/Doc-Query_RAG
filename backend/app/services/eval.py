"""Evaluation runner measuring retrieval Hit@K, refusal accuracy, and infra errors."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.constants.artifacts import EVALUATION_REPORT_FILE
from backend.app.core.config import Settings
from backend.app.services.generator import MalformedModelOutputError, ProviderError
from backend.app.services.rag_service import AnswerService
from backend.app.services.store import (
    IndexConfigMismatchError,
    IndexUnavailableError,
    RetrievedChunk,
)
from backend.app.services.urls import canonicalize_page_url, normalize_url


@dataclass(frozen=True)
class EvalQuestion:
    """One labeled evaluation question loaded from JSONL."""

    id: str
    question: str
    in_scope: bool
    category: str = "general"
    expected_url: str | None = None
    expected_anchor: str | None = None
    expected_section: str | None = None


@dataclass(frozen=True)
class EvalCaseResult:
    """Per-question evaluation outcome."""

    id: str
    question: str
    in_scope: bool
    category: str
    expected_url: str | None
    expected_anchor: str | None
    retrieved_sections: list[str]
    returned_citations: list[str]
    refused: bool | None
    page_hit_at_1: bool | None
    page_hit_at_3: bool | None
    section_hit_at_3: bool | None
    outcome: str
    error: str | None = None
    answer_text: str | None = None


def load_eval_questions(path: Path) -> list[EvalQuestion]:
    """Load and validate labeled evaluation questions from a JSONL file.

    Args:
        path: Path to the JSONL dataset file.

    Returns:
        List of parsed and validated EvalQuestion instances.
    """
    try:
        if not path.exists():
            raise FileNotFoundError(f"Evaluation file not found: {path}")

        questions: list[EvalQuestion] = []
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
                if not isinstance(raw.get("in_scope"), bool):
                    raise ValueError("in_scope must be a JSON boolean")
                if not isinstance(raw.get("question"), str) or not raw["question"].strip():
                    raise ValueError("question must be a nonblank string")
                if raw["in_scope"] and not raw.get("expected_url"):
                    raise ValueError("in-scope cases require expected_url")
            except (ValueError, AttributeError) as exc:
                raise ValueError(f"Invalid evaluation row {idx}: {exc}") from exc
            expected_url_raw = raw.get("expected_url")
            expected_anchor = raw.get("expected_anchor")
            expected_url: str | None = None
            if expected_url_raw:
                norm_url, frag = normalize_url(str(expected_url_raw))
                expected_url = norm_url
                if not expected_anchor and frag:
                    expected_anchor = frag

            questions.append(
                EvalQuestion(
                    id=str(raw.get("id", f"q{idx}")),
                    question=str(raw["question"]),
                    in_scope=bool(raw["in_scope"]),
                    category=str(raw.get("category", "general")),
                    expected_url=expected_url,
                    expected_anchor=str(expected_anchor) if expected_anchor else None,
                    expected_section=str(raw["expected_section"])
                    if raw.get("expected_section")
                    else None,
                )
            )
        if not questions:
            raise ValueError("Evaluation dataset is empty")
        return questions
    except Exception as exc:
        raise ValueError(f"Failed loading evaluation questions from {path}: {exc}") from exc


def _matches_page(chunk: RetrievedChunk, expected_url: str | None) -> bool:
    """Check if retrieved chunk canonical URL matches the expected target page URL.

    Args:
        chunk: The retrieved documentation chunk to evaluate.
        expected_url: The expected canonical page URL string.

    Returns:
        Boolean indicating whether the canonical URLs match.
    """
    try:
        if not expected_url:
            return False
        return canonicalize_page_url(chunk.canonical_url) == canonicalize_page_url(expected_url)
    except Exception:
        return False


def _matches_section(
    chunk: RetrievedChunk,
    expected_url: str | None,
    expected_anchor: str | None,
    expected_section: str | None,
) -> bool:
    """Check if chunk matches expected page, anchor fragment, and section name.

    Args:
        chunk: The retrieved chunk to evaluate.
        expected_url: Target page URL expected for the case.
        expected_anchor: Expected heading anchor tag fragment.
        expected_section: Expected section title string.

    Returns:
        Boolean indicating whether the chunk matches the expected section.
    """
    try:
        if not _matches_page(chunk, expected_url):
            return False
        if expected_anchor:
            return chunk.anchor == expected_anchor.lstrip("#")
        return bool(expected_section and chunk.section.lower() == expected_section.lower())
    except Exception:
        return False


def run_evaluation(
    questions_path: Path,
    service: AnswerService,
    settings: Settings,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute end-to-end RAG evaluation across labeled dataset and save metrics report.

    Args:
        questions_path: File path to the JSONL dataset of evaluation questions.
        service: AnswerService instance for retrieval and answering.
        settings: Application settings containing models and paths.
        output_path: Optional destination path for the output JSON report.

    Returns:
        Dictionary containing aggregate metrics and granular per-case results.
    """
    try:
        questions = load_eval_questions(questions_path)
        results: list[EvalCaseResult] = []

        in_scope_total = 0
        page_hit1_num = 0
        page_hit3_num = 0
        section_eval_total = 0
        section_hit3_num = 0
        wrongly_refused_num = 0

        oos_total = 0
        oos_refused_num = 0
        infra_error_num = 0

        for q in questions:
            if q.in_scope:
                in_scope_total += 1
                if q.expected_anchor or q.expected_section:
                    section_eval_total += 1
            else:
                oos_total += 1

            retrieved: list[RetrievedChunk] = []
            generation_error: Exception | None = None
            answer = None
            try:
                retrieved = service.retrieve(q.question)
            except (IndexUnavailableError, IndexConfigMismatchError) as exc:
                generation_error = exc
            if generation_error is None:
                try:
                    answer = service.generate(q.question, retrieved)
                except (ProviderError, MalformedModelOutputError) as exc:
                    generation_error = exc

            retrieved_sections = [
                f"{c.page_title} > {c.section} ({c.section_url})" for c in retrieved
            ]
            if generation_error:
                infra_error_num += 1
            returned_citations = [s.section_url for s in answer.sources] if answer else []

            if q.in_scope:
                hit1 = bool(retrieved and _matches_page(retrieved[0], q.expected_url))
                hit3 = any(_matches_page(c, q.expected_url) for c in retrieved[:3])
                sec_hit3: bool | None = None
                if q.expected_anchor or q.expected_section:
                    sec_hit3 = any(
                        _matches_section(c, q.expected_url, q.expected_anchor, q.expected_section)
                        for c in retrieved[:3]
                    )
                    if sec_hit3:
                        section_hit3_num += 1

                if hit1:
                    page_hit1_num += 1
                if hit3:
                    page_hit3_num += 1
                if answer and answer.refused:
                    wrongly_refused_num += 1

                citation_hit = bool(answer) and any(
                    canonicalize_page_url(source.canonical_url) == q.expected_url
                    and (
                        not q.expected_anchor
                        or normalize_url(source.section_url)[1] == q.expected_anchor.lstrip("#")
                    )
                    and (
                        q.expected_anchor
                        or not q.expected_section
                        or source.section.casefold() == q.expected_section.casefold()
                    )
                    for source in answer.sources
                )
                passed = (
                    hit3
                    and answer is not None
                    and not answer.refused
                    and sec_hit3 is not False
                    and citation_hit
                )
                results.append(
                    EvalCaseResult(
                        id=q.id,
                        question=q.question,
                        in_scope=True,
                        category=q.category,
                        expected_url=q.expected_url,
                        expected_anchor=q.expected_anchor,
                        retrieved_sections=retrieved_sections,
                        returned_citations=returned_citations,
                        refused=(answer.refused if answer else None),
                        page_hit_at_1=hit1,
                        page_hit_at_3=hit3,
                        section_hit_at_3=sec_hit3,
                        outcome="infra_error"
                        if generation_error
                        else ("pass" if passed else "fail"),
                        error=type(generation_error).__name__ if generation_error else None,
                        answer_text=answer.answer if answer else None,
                    )
                )
            else:
                if answer and answer.refused:
                    oos_refused_num += 1
                results.append(
                    EvalCaseResult(
                        id=q.id,
                        question=q.question,
                        in_scope=False,
                        category=q.category,
                        expected_url=None,
                        expected_anchor=None,
                        retrieved_sections=retrieved_sections,
                        returned_citations=returned_citations,
                        refused=(answer.refused if answer else None),
                        page_hit_at_1=None,
                        page_hit_at_3=None,
                        section_hit_at_3=None,
                        outcome="infra_error"
                        if generation_error
                        else ("pass" if answer and answer.refused else "fail"),
                        error=type(generation_error).__name__ if generation_error else None,
                        answer_text=answer.answer if answer else None,
                    )
                )

        def _ratio(num: int, den: int) -> dict[str, Any]:
            try:
                return {
                    "numerator": num,
                    "denominator": den,
                    "rate": round(num / den, 4) if den else None,
                }
            except Exception:
                return {"numerator": num, "denominator": den, "rate": None}

        report: dict[str, Any] = {
            "generated_at": datetime.now(UTC).isoformat(),
            "dataset": str(questions_path),
            "model": settings.gemini_model,
            "config": {
                **settings.indexing_signature(),
                "top_k": settings.top_k,
            },
            "metrics": {
                "page_hit_at_1": {
                    "definition": "Rank-1 page matches / all in-scope cases",
                    **_ratio(page_hit1_num, in_scope_total),
                },
                "page_hit_at_3": {
                    "definition": "Top-3 page matches / all in-scope cases",
                    **_ratio(page_hit3_num, in_scope_total),
                },
                "section_hit_at_3": {
                    "definition": "Top-3 section matches / section-labeled in-scope cases",
                    **_ratio(section_hit3_num, section_eval_total),
                },
                "out_of_scope_refusal_accuracy": {
                    "definition": "Correct refusals / all out-of-scope cases (including errors)",
                    **_ratio(oos_refused_num, oos_total),
                },
                "in_scope_wrongly_refused": {
                    "definition": "In-scope questions wrongly refused",
                    **_ratio(wrongly_refused_num, in_scope_total),
                },
                "infra_errors": infra_error_num,
            },
            "results": [asdict(r) for r in results],
        }

        target = output_path or (settings.eval_reports_dir / EVALUATION_REPORT_FILE)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    except Exception as exc:
        raise RuntimeError(f"Evaluation run failed: {exc}") from exc
