"""Polite, robots-aware, cacheable HTTP scraper for documentation pages."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from backend.app.constants.artifacts import (
    EXTRACTED_PAGES_FILE,
    RAW_PAGES_DIR,
    SAMPLE_SECTION_FILE,
    SCRAPE_SUMMARY_FILE,
)
from backend.app.core.config import Settings
from backend.app.services.extractor import ExtractedPage, extract_page
from backend.app.services.urls import canonicalize_page_url, read_urls_file

_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
_MAX_REDIRECTS = 5


@dataclass
class ScrapeEntry:
    """Outcome record for one URL entry from urls.txt."""

    raw_url: str
    fetch_url: str
    canonical_url: str | None = None
    final_url: str | None = None
    status: str = "pending"
    status_code: int | None = None
    reason: str | None = None
    stale: bool = False
    fragments: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)


@dataclass
class ScrapeSummary:
    """Aggregate summary written to data/raw/scrape_summary.json."""

    generated_at: str
    refresh: bool
    counts: dict[str, int]
    entries: list[ScrapeEntry]


def _url_cache_key(url: str) -> str:
    """Compute a deterministic SHA-256 hash string for caching a URL.

    Args:
        url: The web URL string to hash.

    Returns:
        Hexadecimal SHA-256 hash digest string representing the URL cache key.
    """
    try:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()
    except Exception as exc:
        raise ValueError(f"Failed to compute cache key for URL {url}: {exc}") from exc


def _parse_retry_after(value: str | None) -> float | None:
    """Parse HTTP Retry-After header value into a seconds delay float.

    Args:
        value: The raw string value from the HTTP Retry-After header.

    Returns:
        Float number of seconds to wait, or None if missing or unparseable.
    """
    if not value:
        return None
    try:
        seconds = float(value.strip())
        return max(0.0, seconds)
    except ValueError:
        try:
            deadline = parsedate_to_datetime(value)
            return max(0.0, (deadline - datetime.now(UTC)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return None


class PoliteScraper:
    """Fetches, caches, and extracts pages from urls.txt with robots.txt and rate limits."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        """Initialize polite scraper with settings, HTTP client, and caches.

        Args:
            settings: Application configuration settings governing limits and timeouts.
            client: Optional pre-configured HTTPX client; created if not supplied.
        """
        try:
            self.settings = settings
            self._owns_client = client is None
            self._client = client or httpx.Client(
                timeout=settings.http_timeout_s,
                headers={"User-Agent": settings.user_agent},
                follow_redirects=False,
            )
            self._robots_cache: dict[str, RobotFileParser] = {}
            self._last_host_request: dict[str, float] = {}
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize PoliteScraper: {exc}") from exc

    def close(self) -> None:
        """Close underlying HTTPX client session if owned by this scraper instance.

        Releases network resources and connections associated with the client.
        """
        try:
            if self._owns_client:
                self._client.close()
        except Exception:
            pass

    def _rate_limit(self, url: str) -> None:
        """Enforce per-host rate limiting delay before issuing an HTTP request.

        Args:
            url: Destination URL whose target host requires rate limit pacing.
        """
        try:
            host = urlsplit(url).netloc.lower()
            now = time.monotonic()
            last = self._last_host_request.get(host)
            if last is not None:
                wait = self.settings.rate_limit_s - (now - last)
                if wait > 0:
                    time.sleep(wait)
            self._last_host_request[host] = time.monotonic()
        except Exception as exc:
            raise RuntimeError(f"Rate limiting failure for URL {url}: {exc}") from exc

    def _is_allowed_by_robots(self, url: str) -> bool:
        """Verify whether fetching the target URL is permitted by robots.txt rules.

        Args:
            url: The destination web page URL to check against robots directives.

        Returns:
            Boolean True if the user-agent is permitted to fetch, False otherwise.
        """
        try:
            parts = urlsplit(url)
            origin = f"{parts.scheme}://{parts.netloc}"
            rp = self._robots_cache.get(origin)
            if rp is None:
                rp = RobotFileParser()
                robots_url = f"{origin}/robots.txt"
                try:
                    self._rate_limit(robots_url)
                    resp = self._client.get(robots_url)
                    if resp.status_code == 200:
                        rp.parse(resp.text.splitlines())
                    elif resp.status_code == 404:
                        rp.parse([])
                    else:
                        rp.parse(["User-agent: *", "Disallow: /"])
                except httpx.HTTPError:
                    rp.parse(["User-agent: *", "Disallow: /"])
                self._robots_cache[origin] = rp
            return rp.can_fetch(self.settings.user_agent, url)
        except Exception:
            return False

    def _get_with_redirects_and_retries(
        self,
        url: str,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[httpx.Response | None, list[str], str | None]:
        """Fetch URL following redirects manually while checking robots.txt at each hop.

        Args:
            url: Starting URL to fetch with polite retries and redirects.
            extra_headers: Optional dictionary of HTTP request headers such as ETags.

        Returns:
            Tuple of final response object, list of redirected URLs, and optional error string.
        """
        try:
            current = url
            redirects: list[str] = []

            for _ in range(_MAX_REDIRECTS + 1):
                if not self._is_allowed_by_robots(current):
                    return None, redirects, f"Disallowed by robots.txt: {current}"

                response: httpx.Response | None = None
                last_error: str | None = None
                for attempt in range(self.settings.max_retries + 1):
                    self._rate_limit(current)
                    try:
                        response = self._client.get(current, headers=extra_headers or {})
                    except httpx.HTTPError as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                        if attempt < self.settings.max_retries:
                            time.sleep(0.5 * (attempt + 1))
                            continue
                        return None, redirects, last_error

                    if response.status_code in _TRANSIENT_STATUS_CODES:
                        last_error = f"HTTP {response.status_code}"
                        if attempt < self.settings.max_retries:
                            delay = _parse_retry_after(response.headers.get("Retry-After"))
                            if delay is not None and delay > 30:
                                return response, redirects, "Retry-After exceeds retry budget"
                            time.sleep(delay if delay is not None else 0.5 * (attempt + 1))
                            continue
                        return response, redirects, last_error
                    break

                assert response is not None
                if response.is_redirect and "location" in response.headers:
                    next_url = urljoin(current, response.headers["location"])
                    redirects.append(current)
                    current = next_url
                    continue
                return response, redirects, None

            return None, redirects, f"Exceeded max redirects ({_MAX_REDIRECTS})"
        except Exception as exc:
            return None, [], str(exc)

    def scrape(self, refresh: bool = False) -> tuple[ScrapeSummary, list[ExtractedPage]]:
        """Run scrape pipeline to download raw HTML, cache metadata, and extract pages.

        Args:
            refresh: Boolean flag forcing fresh network requests over cached copies.

        Returns:
            Tuple containing aggregate ScrapeSummary and list of ExtractedPage models.
        """
        try:
            pages_dir = self.settings.raw_dir / RAW_PAGES_DIR
            pages_dir.mkdir(parents=True, exist_ok=True)
            self.settings.processed_dir.mkdir(parents=True, exist_ok=True)

            parsed_urls = read_urls_file(self.settings.urls_file)
            seen_fetch_urls: dict[str, ScrapeEntry] = {}
            entries: list[ScrapeEntry] = []
            extracted_by_canonical: dict[str, ExtractedPage] = {}

            for item in parsed_urls:
                if item.fetch_url in seen_fetch_urls:
                    primary = seen_fetch_urls[item.fetch_url]
                    if item.fragment and item.fragment not in primary.fragments:
                        primary.fragments.append(item.fragment)
                    if item.raw not in primary.aliases:
                        primary.aliases.append(item.raw)
                    dup_entry = ScrapeEntry(
                        raw_url=item.raw,
                        fetch_url=item.fetch_url,
                        canonical_url=primary.canonical_url,
                        final_url=primary.final_url,
                        status="duplicate",
                        reason=f"Equivalent to {primary.raw_url}",
                        fragments=[item.fragment] if item.fragment else [],
                    )
                    entries.append(dup_entry)
                    continue

                entry = ScrapeEntry(
                    raw_url=item.raw,
                    fetch_url=item.fetch_url,
                    fragments=[item.fragment] if item.fragment else [],
                )
                seen_fetch_urls[item.fetch_url] = entry
                entries.append(entry)

                cache_key = _url_cache_key(item.fetch_url)
                html_path = pages_dir / f"{cache_key}.html"
                meta_path = pages_dir / f"{cache_key}.meta.json"

                cached_meta: dict[str, Any] | None = None
                cached_html: str | None = None
                if html_path.exists() and meta_path.exists():
                    cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    cached_html = html_path.read_text(encoding="utf-8")

                if not refresh and cached_html is not None and cached_meta is not None:
                    final_url = str(cached_meta["final_url"])
                    canonical_url = canonicalize_page_url(final_url)
                    entry.canonical_url = canonical_url
                    entry.final_url = final_url
                    entry.status = "cached"
                    entry.status_code = int(cached_meta.get("status_code", 200))
                    entry.aliases = list(cached_meta.get("aliases", []))
                    extracted_by_canonical[canonical_url] = extract_page(
                        cached_html, canonical_url=canonical_url, final_url=final_url
                    )
                    continue

                req_headers: dict[str, str] = {}
                if refresh and cached_meta is not None:
                    if cached_meta.get("etag"):
                        req_headers["If-None-Match"] = str(cached_meta["etag"])
                    if cached_meta.get("last_modified"):
                        req_headers["If-Modified-Since"] = str(cached_meta["last_modified"])

                resp, redirects, err = self._get_with_redirects_and_retries(
                    item.fetch_url, extra_headers=req_headers
                )

                if resp is None:
                    if refresh and cached_html is not None and cached_meta is not None:
                        final_url = str(cached_meta["final_url"])
                        canonical_url = canonicalize_page_url(final_url)
                        entry.canonical_url = canonical_url
                        entry.final_url = final_url
                        entry.status = "stale"
                        entry.stale = True
                        entry.reason = f"Refresh failed ({err}); using cached copy"
                        extracted_by_canonical[canonical_url] = extract_page(
                            cached_html, canonical_url=canonical_url, final_url=final_url
                        )
                    else:
                        entry.status = "disallowed" if err and "robots.txt" in err else "failed"
                        entry.reason = err
                    continue

                if resp.status_code == 304 and cached_html is not None and cached_meta is not None:
                    final_url = str(cached_meta["final_url"])
                    canonical_url = canonicalize_page_url(final_url)
                    cached_meta["last_checked_at"] = datetime.now(UTC).isoformat()
                    meta_path.write_text(json.dumps(cached_meta, indent=2), encoding="utf-8")
                    entry.canonical_url = canonical_url
                    entry.final_url = final_url
                    entry.status = "not_modified"
                    entry.status_code = 304
                    extracted_by_canonical[canonical_url] = extract_page(
                        cached_html, canonical_url=canonical_url, final_url=final_url
                    )
                    continue

                if resp.status_code != 200:
                    if refresh and cached_html is not None and cached_meta is not None:
                        final_url = str(cached_meta["final_url"])
                        canonical_url = canonicalize_page_url(final_url)
                        entry.canonical_url = canonical_url
                        entry.final_url = final_url
                        entry.status = "stale"
                        entry.status_code = resp.status_code
                        entry.stale = True
                        entry.reason = (
                            f"Refresh returned HTTP {resp.status_code}; using cached copy"
                        )
                        extracted_by_canonical[canonical_url] = extract_page(
                            cached_html, canonical_url=canonical_url, final_url=final_url
                        )
                    else:
                        entry.status = "failed"
                        entry.status_code = resp.status_code
                        entry.reason = f"HTTP {resp.status_code}"
                    continue

                final_url = str(resp.url)
                canonical_url = canonicalize_page_url(final_url)
                aliases = list(dict.fromkeys([*redirects, item.raw]))
                meta = {
                    "fetch_url": item.fetch_url,
                    "final_url": final_url,
                    "canonical_url": canonical_url,
                    "status_code": resp.status_code,
                    "etag": resp.headers.get("etag"),
                    "last_modified": resp.headers.get("last-modified"),
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "aliases": aliases,
                }
                html_path.write_text(resp.text, encoding="utf-8")
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

                entry.canonical_url = canonical_url
                entry.final_url = final_url
                entry.status = "fetched"
                entry.status_code = resp.status_code
                entry.aliases = aliases
                extracted_by_canonical[canonical_url] = extract_page(
                    resp.text, canonical_url=canonical_url, final_url=final_url
                )

            pages = list(extracted_by_canonical.values())
            counts: dict[str, int] = {}
            for e in entries:
                counts[e.status] = counts.get(e.status, 0) + 1

            summary = ScrapeSummary(
                generated_at=datetime.now(UTC).isoformat(),
                refresh=refresh,
                counts=counts,
                entries=entries,
            )

            summary_path = self.settings.raw_dir / SCRAPE_SUMMARY_FILE
            summary_path.write_text(
                json.dumps(
                    {
                        "generated_at": summary.generated_at,
                        "refresh": summary.refresh,
                        "counts": summary.counts,
                        "entries": [asdict(e) for e in summary.entries],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            pages_path = self.settings.processed_dir / EXTRACTED_PAGES_FILE
            pages_path.write_text(
                json.dumps([p.to_dict() for p in pages], indent=2),
                encoding="utf-8",
            )
            self._write_sample_section(pages)
            return summary, pages
        except Exception as exc:
            raise RuntimeError(f"Scraping execution failed: {exc}") from exc

    def _write_sample_section(self, pages: list[ExtractedPage]) -> None:
        """Write an inspectable sample documentation section with code to disk.

        Args:
            pages: List of extracted page objects containing parsed block elements.
        """
        try:
            sample_path = self.settings.processed_dir / SAMPLE_SECTION_FILE
            for page in pages:
                for block in page.blocks:
                    if block.kind == "code" and block.anchor:
                        section_blocks = [
                            b
                            for b in page.blocks
                            if b.anchor == block.anchor and b.heading_path == block.heading_path
                        ]
                        lines = [
                            f"# {page.title}",
                            f"- Canonical URL: {page.canonical_url}",
                            f"- Section: {' > '.join(block.heading_path)} (#{block.anchor})",
                            "",
                        ]
                        for sb in section_blocks:
                            if sb.kind == "code":
                                lang = sb.language or ""
                                lines.append(f"```{lang}\n{sb.text}```")
                            else:
                                lines.append(sb.text)
                            lines.append("")
                        sample_path.write_text("\n".join(lines), encoding="utf-8")
                        return
        except Exception:
            pass


def load_extracted_pages(processed_dir: Path) -> list[ExtractedPage]:
    """Load cleaned structured pages from data/processed/pages.json.

    Args:
        processed_dir: Path to directory containing the processed pages artifact.

    Returns:
        List of ExtractedPage instances parsed from the JSON file.
    """
    try:
        pages_path = processed_dir / EXTRACTED_PAGES_FILE
        if not pages_path.exists():
            raise FileNotFoundError(
                f"Processed pages not found at {pages_path}. Run the scraper first."
            )
        raw = json.loads(pages_path.read_text(encoding="utf-8"))
        return [ExtractedPage.from_dict(item) for item in raw]
    except Exception as exc:
        raise RuntimeError(f"Failed to load extracted pages from {processed_dir}: {exc}") from exc
