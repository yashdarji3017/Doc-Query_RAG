"""Command-line entrypoint for scraping, indexing, serving, asking, and evaluating."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import uvicorn

from backend.app.core.config import Settings
from backend.app.services.embeddings import smoke_test
from backend.app.services.eval import run_evaluation
from backend.app.services.rag_service import AnswerService
from backend.app.services.scraper import PoliteScraper, load_extracted_pages
from backend.app.services.store import VectorStore


def main() -> None:
    """Parse command line arguments and execute the corresponding docs-rag command.

    Supports running embedding verification, page scraping, chunk indexing,
    API serving, individual question answering, and automated evaluations.
    """
    try:
        parser = argparse.ArgumentParser(
            prog="docs-rag",
            description="Documentation RAG CLI",
        )
        sub = parser.add_subparsers(dest="command", required=True)
        sub.add_parser(
            "smoke-embeddings", help="Verify the real local BGE model and vector dimension"
        )

        p_scrape = sub.add_parser("scrape", help="Scrape and clean the configured URL list")
        p_scrape.add_argument("--refresh", action="store_true", help="Revalidate cached pages")
        p_scrape.add_argument("--urls", type=Path, default=None, help="Override the URL list path")

        p_index = sub.add_parser("index", help="Chunk and index cleaned pages into local ChromaDB")
        p_index.add_argument("--rebuild", action="store_true", help="Force full index rebuild")

        p_serve = sub.add_parser("serve", help="Start the FastAPI Uvicorn server")
        p_serve.add_argument("--host", default="127.0.0.1")
        p_serve.add_argument("--port", type=int, default=8000)

        p_ask = sub.add_parser("ask", help="Run a single question through retrieval + Gemini")
        p_ask.add_argument("question", type=str)

        p_eval = sub.add_parser("eval", help="Run evaluation on a JSONL question file")
        p_eval.add_argument(
            "--questions",
            type=Path,
            default=None,
            help="Path to evaluation JSONL file",
        )
        p_eval.add_argument("--output", type=Path, default=None, help="Path for JSON report")

        args = parser.parse_args()
        settings = Settings.from_env()

        if args.command == "smoke-embeddings":
            print(json.dumps(smoke_test(settings.embedding_model), indent=2))
            return

        if args.command == "scrape":
            if args.urls is not None:
                settings = replace(settings, urls_file=args.urls)
            scraper = PoliteScraper(settings)
            summary, pages = scraper.scrape(refresh=args.refresh)
            print(
                json.dumps(
                    {
                        "counts": summary.counts,
                        "pages_extracted": len(pages),
                        "output_dir": str(settings.processed_dir),
                    },
                    indent=2,
                )
            )
            return

        if args.command == "index":
            pages = load_extracted_pages(settings.processed_dir)
            store = VectorStore(settings)
            result = store.index_pages(pages, rebuild=args.rebuild)
            print(
                json.dumps(
                    {
                        "status": result.status,
                        "collection": result.collection,
                        "total_chunks": result.total_chunks,
                        "embedded_pages": result.embedded_pages,
                        "reused_pages": result.reused_pages,
                        "removed_pages": result.removed_pages,
                    },
                    indent=2,
                )
            )
            return

        if args.command == "serve":
            uvicorn.run("main:app", host=args.host, port=args.port, reload=False)
            return

        if args.command == "ask":
            service = AnswerService(settings)
            answer = service.answer(args.question)
            print(
                json.dumps(
                    {
                        "answer": answer.answer,
                        "refused": answer.refused,
                        "sources": [
                            {
                                "page_title": s.page_title,
                                "canonical_url": s.canonical_url,
                                "section": s.section,
                                "section_url": s.section_url,
                            }
                            for s in answer.sources
                        ],
                    },
                    indent=2,
                )
            )
            return

        if args.command == "eval":
            questions_path = args.questions or settings.eval_questions_file
            service = AnswerService(settings)
            report = run_evaluation(
                questions_path=questions_path,
                service=service,
                settings=settings,
                output_path=args.output,
            )
            print(json.dumps(report["metrics"], indent=2))
            return
    except Exception as exc:
        raise SystemExit(f"CLI error: {exc}") from exc


if __name__ == "__main__":
    main()
