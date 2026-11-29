"""URL normalization, fragment extraction, and page-identity helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


@dataclass(frozen=True)
class ParsedInputURL:
    """Represents one raw line from urls.txt split into fetch URL and optional fragment."""

    raw: str
    fetch_url: str
    fragment: str | None


def normalize_url(raw_url: str) -> tuple[str, str | None]:
    """Normalize a URL for fetch and page identity while preserving paths and queries.

    Ensures extensionless directory paths end in a trailing slash for consistent deduplication,
    lowercases scheme and host, and separates any optional anchor fragment.
    """
    try:
        cleaned = raw_url.strip()
        parts = urlsplit(cleaned)
        scheme = parts.scheme.lower()
        netloc = parts.netloc.lower()
        path = parts.path or "/"
        if not path.endswith("/") and not parts.query:
            last_segment = path.rsplit("/", 1)[-1]
            if "." not in last_segment:
                path = f"{path}/"
        fragment = parts.fragment or None
        canonical_no_fragment = urlunsplit((scheme, netloc, path, parts.query, ""))
        return canonical_no_fragment, fragment
    except Exception as exc:
        raise ValueError(f"Failed to normalize URL '{raw_url}': {exc}") from exc


def canonicalize_page_url(url: str) -> str:
    """Return the normalized canonical page URL with any fragment removed.

    Extracts the base web page identity for deduplication across section links
    and crawler navigation targets.
    """
    try:
        page_url, _ = normalize_url(url)
        return page_url
    except Exception as exc:
        raise ValueError(f"Failed to canonicalize URL '{url}': {exc}") from exc


def build_section_url(canonical_url: str, anchor: str | None) -> str:
    """Combine a canonical page URL with a valid section anchor fragment if provided.

    Produces direct deep-links to specific headings within documentation pages
    for verified citation references.
    """
    try:
        base = canonicalize_page_url(canonical_url)
        if anchor:
            return f"{base}#{anchor.lstrip('#')}"
        return base
    except Exception as exc:
        raise ValueError(f"Failed to build section URL: {exc}") from exc


def read_urls_file(path: Path) -> list[ParsedInputURL]:
    """Read and parse nonblank, non-comment target URLs from the input file.

    Loads URLs while preserving input ordering and normalizes each entry into
    a ParsedInputURL containing its fetch URL and optional anchor fragment.
    """
    try:
        if not path.exists():
            raise FileNotFoundError(f"URLs file not found: {path}")
        items: list[ParsedInputURL] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fetch_url, fragment = normalize_url(stripped)
            items.append(ParsedInputURL(raw=stripped, fetch_url=fetch_url, fragment=fragment))
        return items
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Error reading URLs file '{path}': {exc}") from exc
