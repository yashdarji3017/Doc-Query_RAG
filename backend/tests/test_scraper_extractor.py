"""Offline tests for URL normalization, polite scraping, caching, and HTML extraction."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from backend.app.core.config import Settings
from backend.app.services.extractor import extract_page
from backend.app.services.scraper import PoliteScraper
from backend.app.services.urls import normalize_url


def test_url_normalization_preserves_query_and_dedups_trailing_slash() -> None:
    u1, f1 = normalize_url(
        "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service"
    )
    u2, f2 = normalize_url(
        "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/#defining-a-service"
    )
    assert u1 == u2 == "https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/"
    assert f1 is None
    assert f2 == "defining-a-service"

    uq, fq = normalize_url("https://example.com/docs/page?lang=en&v=1#sec")
    assert uq == "https://example.com/docs/page?lang=en&v=1"
    assert fq == "sec"


def test_extract_page_preserves_exact_highlighted_yaml_and_strips_chrome() -> None:
    expected_yaml = (
        "apiVersion: v1\n"
        "kind: Service\n"
        "metadata:\n"
        "  name: my-service\n"
        "\n"
        "spec:\n"
        "  # comment with & and <angle>\n"
        "  ports:\n"
        "    - protocol: TCP\n"
        "      port: 80\n"
        "      targetPort: 9376\n"
    )
    html = (Path(__file__).parent / "fixtures/service.html").read_text(encoding="utf-8")

    page = extract_page(
        html,
        canonical_url="https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
        final_url="https://v1-33.docs.kubernetes.io/docs/concepts/services-networking/service/",
    )

    assert page.title == "Service"
    all_text = "\n".join(b.text for b in page.blocks)
    assert "Top Nav" not in all_text
    assert "Reading time" not in all_text
    assert "Feedback widget" not in all_text
    assert "simple.yaml" not in all_text

    code_blocks = [b for b in page.blocks if b.kind == "code"]
    assert len(code_blocks) == 1
    assert code_blocks[0].text == expected_yaml
    assert code_blocks[0].anchor == "defining-a-service"
    assert code_blocks[0].heading_path == ["Defining a Service"]
    assert code_blocks[0].language == "yaml"


def test_scraper_dedup_broken_robots_cache_and_conditional_refresh(tmp_path: Path) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "\n".join(
            [
                "https://docs.example.test/docs/service",
                "https://docs.example.test/docs/service/#defining-a-service",
                "https://docs.example.test/docs/does-not-exist/",
                "https://docs.example.test/legacy/old-page/",
                "https://docs.example.test/docs/redirect-to-blocked/",
            ]
        ),
        encoding="utf-8",
    )

    mode = {"phase": "initial"}
    request_log: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        request_log.append((url, dict(request.headers)))

        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nDisallow: /legacy/\n")

        if url == "https://docs.example.test/docs/service/":
            if mode["phase"] == "refresh_304":
                assert request.headers.get("if-none-match") == '"v1"'
                return httpx.Response(304)
            if mode["phase"] == "refresh_fail":
                return httpx.Response(503)
            return httpx.Response(
                200,
                headers={"ETag": '"v1"'},
                text="<main><div class='td-content'><h1>Service</h1><p>Hello</p></div></main>",
            )

        if url == "https://docs.example.test/docs/does-not-exist/":
            return httpx.Response(404)

        if url == "https://docs.example.test/docs/redirect-to-blocked/":
            return httpx.Response(302, headers={"Location": "/legacy/secret/"})

        return httpx.Response(404)

    settings = Settings(
        urls_file=urls_file,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        chroma_dir=tmp_path / "chroma",
        rate_limit_s=0.0,
        max_retries=0,
    )

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, follow_redirects=False)

    scraper = PoliteScraper(settings, client=client)
    summary, pages = scraper.scrape(refresh=False)
    assert summary.counts == {"fetched": 1, "duplicate": 1, "failed": 1, "disallowed": 2}
    assert len(pages) == 1
    assert pages[0].title == "Service"

    request_log.clear()
    summary_cached, pages_cached = scraper.scrape(refresh=False)
    assert summary_cached.counts["cached"] == 1
    assert all(url != "https://docs.example.test/docs/service/" for url, _ in request_log)
    assert len(pages_cached) == 1

    mode["phase"] = "refresh_304"
    request_log.clear()
    summary_304, _ = scraper.scrape(refresh=True)
    assert summary_304.counts["not_modified"] == 1

    mode["phase"] = "refresh_fail"
    summary_stale, pages_stale = scraper.scrape(refresh=True)
    assert summary_stale.counts["stale"] == 1
    assert len(pages_stale) == 1
    assert (tmp_path / "raw" / "scrape_summary.json").exists()
    saved_summary = json.loads((tmp_path / "raw" / "scrape_summary.json").read_text())
    assert saved_summary["counts"]["stale"] == 1


def test_code_nested_in_lists_and_notes_keeps_exact_whitespace() -> None:
    code = "x:\n  value: &lt;test&gt;\n\n"
    html = (
        '<main><h1>Guide</h1><h2 id="example">Example</h2>'
        f"<ol><li><p>Run this.</p><pre><code>{code}</code></pre></li></ol>"
        f'<div class="alert"><p>Note</p><pre><code>{code}</code></pre></div></main>'
    )
    page = extract_page(html, "https://example.test/", "https://example.test/")
    assert [b.text for b in page.blocks if b.kind == "code"] == [
        "x:\n  value: <test>\n\n",
        "x:\n  value: <test>\n\n",
    ]
    assert all(b.anchor == "example" for b in page.blocks)
