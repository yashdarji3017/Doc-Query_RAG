"""Offline tests for FastAPI /ask, citations, error mapping, and evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.constants.prompts import REFUSAL_TEXT
from backend.app.core.config import Settings
from backend.app.services.eval import run_evaluation
from backend.app.services.generator import GroundedGenerator, ProviderTimeoutError
from backend.app.services.rag_service import AnswerService
from backend.app.services.store import IndexUnavailableError, RetrievedChunk
from main import create_app


class FakeStore:
    """In-memory fake store for API and evaluation unit tests."""

    def __init__(self, chunks: list[RetrievedChunk] | None = None, fail_unavailable: bool = False):
        self.chunks = chunks or []
        self.fail_unavailable = fail_unavailable

    def health_info(self) -> tuple[bool, str | None, int]:
        if self.fail_unavailable:
            return False, None, 0
        return True, "fake_coll", len(self.chunks)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if self.fail_unavailable:
            raise IndexUnavailableError("Index not built")
        return self.chunks[: (top_k or 6)]


class FakeLLM:
    """Configurable fake LLM returning JSON strings or raising provider errors."""

    def __init__(self, response_or_exc: str | Exception) -> None:
        self.response_or_exc = response_or_exc

    def generate_structured(self, prompt: str) -> str:
        if isinstance(self.response_or_exc, Exception):
            raise self.response_or_exc
        return self.response_or_exc


def _sample_chunk() -> RetrievedChunk:
    yaml_code = "apiVersion: v1\nkind: Service\nmetadata:\n  name: my-service\n"
    return RetrievedChunk(
        chunk_id="c1",
        score=0.92,
        canonical_url="https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
        page_title="Service",
        heading_path=["Defining a Service"],
        section="Defining a Service",
        anchor="defining-a-service",
        section_url=(
            "https://v1-33.docs.kubernetes.io/docs/concepts/"
            "services-networking/service/#defining-a-service"
        ),
        source_text=(
            f"By default, targetPort is set to the same value as port.\n\n```yaml\n{yaml_code}```"
        ),
        code_blocks=[yaml_code],
    )


def test_api_ask_valid_citation_and_verbatim_code(tmp_path: Path) -> None:
    cfg = Settings(raw_dir=tmp_path, processed_dir=tmp_path, chroma_dir=tmp_path)
    llm_json = json.dumps(
        {
            "supported": True,
            "answer": "By default, targetPort equals port.",
            "claims": [
                {
                    "claim": "targetPort defaults to port",
                    "evidence_ids": ["E1"],
                    "quote": "targetPort is set to the same value as port",
                }
            ],
            "verbatim_code_evidence_ids": ["E1"],
        }
    )
    service = AnswerService(
        cfg,
        store=FakeStore([_sample_chunk()]),
        generator=GroundedGenerator(cfg, client=FakeLLM(llm_json)),
    )
    client = TestClient(create_app(cfg, service=service))

    resp = client.post("/ask", json={"question": "What is targetPort default?"})
    assert resp.status_code == 200
    assert "X-Request-ID" in resp.headers
    body = resp.json()
    assert body["refused"] is False
    assert "apiVersion: v1\nkind: Service" in body["answer"]
    assert body["sources"] == [
        {
            "page_title": "Service",
            "canonical_url": "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
            "section": "Defining a Service",
            "section_url": "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/#defining-a-service",
        }
    ]


def test_api_refusal_validation_and_error_codes(tmp_path: Path) -> None:
    cfg = Settings(raw_dir=tmp_path, processed_dir=tmp_path, chroma_dir=tmp_path)

    refusal_json = json.dumps({"supported": False, "answer": "", "claims": []})
    svc_refuse = AnswerService(
        cfg,
        store=FakeStore([_sample_chunk()]),
        generator=GroundedGenerator(cfg, client=FakeLLM(refusal_json)),
    )
    client = TestClient(create_app(cfg, service=svc_refuse))
    r_refuse = client.post("/ask", json={"question": "What is HPA stabilizationWindowSeconds?"})
    assert r_refuse.status_code == 200
    assert r_refuse.json() == {
        "answer": REFUSAL_TEXT,
        "refused": True,
        "sources": [],
    }

    assert client.post("/ask", json={"question": "   "}).status_code == 422

    bad_eid_json = json.dumps(
        {
            "supported": True,
            "answer": "Made up.",
            "claims": [{"claim": "x", "evidence_ids": ["E99"]}],
        }
    )
    svc_bad = AnswerService(
        cfg,
        store=FakeStore([_sample_chunk()]),
        generator=GroundedGenerator(cfg, client=FakeLLM(bad_eid_json)),
    )
    assert (
        TestClient(create_app(cfg, service=svc_bad))
        .post("/ask", json={"question": "q"})
        .status_code
        == 502
    )

    svc_unavail = AnswerService(
        cfg,
        store=FakeStore(fail_unavailable=True),
        generator=GroundedGenerator(cfg, client=FakeLLM(refusal_json)),
    )
    assert (
        TestClient(create_app(cfg, service=svc_unavail))
        .post("/ask", json={"question": "q"})
        .status_code
        == 503
    )

    svc_timeout = AnswerService(
        cfg,
        store=FakeStore([_sample_chunk()]),
        generator=GroundedGenerator(cfg, client=FakeLLM(ProviderTimeoutError("timed out"))),
    )
    assert (
        TestClient(create_app(cfg, service=svc_timeout))
        .post("/ask", json={"question": "q"})
        .status_code
        == 504
    )


def test_eval_denominators_and_infra_errors_not_counted_as_refusals(tmp_path: Path) -> None:
    cfg = Settings(
        raw_dir=tmp_path,
        processed_dir=tmp_path,
        chroma_dir=tmp_path,
        eval_reports_dir=tmp_path / "reports",
    )
    questions_file = tmp_path / "q.jsonl"
    questions_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "in1",
                        "in_scope": True,
                        "question": "What is targetPort default?",
                        "expected_url": "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service",
                        "expected_anchor": "defining-a-service",
                    }
                ),
                json.dumps(
                    {
                        "id": "oos1",
                        "in_scope": False,
                        "question": "Capital of France?",
                    }
                ),
                json.dumps(
                    {
                        "id": "oos2_infra",
                        "in_scope": False,
                        "question": "Trigger timeout?",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    class SequenceLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate_structured(self, prompt: str) -> str:
            self.calls += 1
            if self.calls == 1:
                return json.dumps(
                    {
                        "supported": True,
                        "answer": "Defaults to port.",
                        "claims": [
                            {
                                "claim": "Defaults to port.",
                                "evidence_ids": ["E1"],
                                "quote": "targetPort is set to the same value as port",
                            }
                        ],
                    }
                )
            if self.calls == 2:
                return json.dumps({"supported": False, "answer": "", "claims": []})
            raise ProviderTimeoutError("timeout")

    svc = AnswerService(
        cfg,
        store=FakeStore([_sample_chunk()]),
        generator=GroundedGenerator(cfg, client=SequenceLLM()),
    )
    report = run_evaluation(questions_file, svc, cfg)
    m = report["metrics"]
    assert m["page_hit_at_1"]["numerator"] == 1
    assert m["page_hit_at_1"]["denominator"] == 1
    assert m["section_hit_at_3"]["numerator"] == 1
    assert m["section_hit_at_3"]["denominator"] == 1
    assert m["out_of_scope_refusal_accuracy"]["numerator"] == 1
    assert m["out_of_scope_refusal_accuracy"]["denominator"] == 2
    assert m["infra_errors"] == 1


@pytest.mark.parametrize(
    "claim",
    [
        {"claim": "Invented.", "evidence_ids": ["E99"], "quote": "targetPort"},
        {"claim": "Invented.", "evidence_ids": ["E1"], "quote": "not in the evidence"},
        {"claim": "Invented.", "evidence_ids": ["E1"], "quote": "   "},
        {
            "claim": "Invented.",
            "evidence_ids": ["E1"],
            "quote": "targetPort",
            "url": "https://invented.test/",
        },
    ],
)
def test_unverifiable_claims_return_502(claim: dict, tmp_path: Path) -> None:
    cfg = Settings(processed_dir=tmp_path)
    output = json.dumps({"supported": True, "answer": "Invented.", "claims": [claim]})
    service = AnswerService(
        cfg,
        store=FakeStore([_sample_chunk()]),
        generator=GroundedGenerator(cfg, client=FakeLLM(output)),
    )
    response = TestClient(create_app(cfg, service)).post("/ask", json={"question": "q"})
    assert response.status_code == 502
    assert "Invented" not in response.text


def test_only_validated_claims_are_rendered() -> None:
    output = json.dumps(
        {
            "supported": True,
            "answer": "UNVERIFIED SUMMARY MUST NEVER BE RETURNED",
            "claims": [
                {
                    "claim": "targetPort defaults to port.",
                    "evidence_ids": ["E1"],
                    "quote": "targetPort is set to the same value as port",
                }
            ],
        }
    )
    result = GroundedGenerator(Settings(), FakeLLM(output)).generate("q", [_sample_chunk()])
    assert result.answer == "targetPort defaults to port. [1]"
    assert result.sources[0].section == "Defining a Service"


def test_question_bounds_and_missing_input(tmp_path: Path) -> None:
    cfg = Settings(processed_dir=tmp_path, max_question_chars=5)
    service = AnswerService(cfg, store=FakeStore())
    client = TestClient(create_app(cfg, service))
    for body in [{}, {"question": " "}, {"question": "too long"}, {"question": None}]:
        assert client.post("/ask", json=body).status_code == 422


def test_retrieval_metrics_survive_generation_failure(tmp_path: Path) -> None:
    cfg = Settings(eval_reports_dir=tmp_path)
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps(
            {
                "question": "default?",
                "in_scope": True,
                "expected_url": _sample_chunk().section_url,
            }
        ),
        encoding="utf-8",
    )
    service = AnswerService(
        cfg,
        store=FakeStore([_sample_chunk()]),
        generator=GroundedGenerator(cfg, FakeLLM(ProviderTimeoutError("provider failure"))),
    )
    report = run_evaluation(path, service, cfg)
    assert report["metrics"]["page_hit_at_1"]["numerator"] == 1
    assert report["metrics"]["section_hit_at_3"]["numerator"] == 1
    assert report["metrics"]["in_scope_wrongly_refused"]["numerator"] == 0
    assert report["results"][0]["outcome"] == "infra_error"
    assert report["results"][0]["retrieved_sections"]
