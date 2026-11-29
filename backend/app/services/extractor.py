"""HTML-to-structured-document extractor for documentation pages."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Literal

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

BlockKind = Literal["paragraph", "list", "table", "note", "code"]

_CHROME_SELECTORS = (
    "header.article-meta",
    "#pre-footer",
    "nav",
    "footer",
    ".td-page-meta",
    ".td-breadcrumbs",
    ".copy-code-icon",
    "button",
    ".feedback--title",
    ".feedback",
    "#feedback",
    ".td-sidebar",
    ".td-toc",
    "script",
    "style",
    "noscript",
)


@dataclass(frozen=True)
class ContentBlock:
    """One extracted content unit in document order."""

    kind: BlockKind
    text: str
    heading_path: list[str]
    anchor: str | None
    language: str | None = None


@dataclass(frozen=True)
class ExtractedPage:
    """Cleaned structured representation of one documentation page."""

    canonical_url: str
    final_url: str
    title: str
    content_hash: str
    blocks: list[ContentBlock]

    def to_dict(self) -> dict[str, object]:
        """Serialize the extracted page and content blocks into a dictionary representation.

        Produces a JSON-serializable structure preserving URLs, title, hash, and content blocks.
        """
        try:
            return {
                "canonical_url": self.canonical_url,
                "final_url": self.final_url,
                "title": self.title,
                "content_hash": self.content_hash,
                "blocks": [asdict(b) for b in self.blocks],
            }
        except Exception as exc:
            raise RuntimeError(f"Error serializing ExtractedPage: {exc}") from exc

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ExtractedPage:
        """Instantiate an ExtractedPage from a serialized dictionary payload.

        Deserializes raw dictionary entries into typed ContentBlock instances and reconstructs
        the extracted page data object.
        """
        try:
            raw_blocks = data.get("blocks", [])
            blocks = [ContentBlock(**b) for b in raw_blocks]
            return cls(
                canonical_url=str(data["canonical_url"]),
                final_url=str(data["final_url"]),
                title=str(data["title"]),
                content_hash=str(data["content_hash"]),
                blocks=blocks,
            )
        except Exception as exc:
            raise ValueError(f"Error deserializing ExtractedPage: {exc}") from exc


def _collapse_inline_ws(text: str) -> str:
    """Normalize internal whitespace runs in prose text to single spaces.

    Removes extraneous linebreaks and tabs from narrative HTML elements without
    affecting verbatim code payloads.
    """
    try:
        return re.sub(r"\s+", " ", text).strip()
    except Exception:
        return text.strip()


def _extract_table(table: Tag) -> str:
    """Convert an HTML table into a clean markdown table string.

    Parses table header and row cells, balances column widths across rows,
    and returns a formatted markdown table string.
    """
    try:
        rows: list[list[str]] = []
        for tr in table.find_all("tr"):
            cells = [
                _collapse_inline_ws(cell.get_text(" ", strip=True))
                for cell in tr.find_all(["th", "td"])
            ]
            if any(cells):
                rows.append(cells)
        if not rows:
            return ""
        col_count = max(len(r) for r in rows)
        normalized = [r + [""] * (col_count - len(r)) for r in rows]
        lines = [
            "| " + " | ".join(normalized[0]) + " |",
            "| " + " | ".join(["---"] * col_count) + " |",
        ]
        for row in normalized[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)
    except Exception:
        return ""


def _extract_list(list_tag: Tag) -> str:
    """Render an ordered or unordered HTML list preserving item numbering and bullets.

    Iterates direct list item tags and formats each entry with appropriate list prefixes
    while collapsing internal whitespace.
    """
    try:
        ordered = list_tag.name == "ol"
        lines: list[str] = []
        for idx, li in enumerate(list_tag.find_all("li", recursive=False), start=1):
            text = _collapse_inline_ws(li.get_text(" ", strip=True))
            if text:
                prefix = f"{idx}." if ordered else "-"
                lines.append(f"{prefix} {text}")
        return "\n".join(lines)
    except Exception:
        return ""


def _extract_code_block(pre_tag: Tag) -> tuple[str, str | None]:
    """Extract code text verbatim without modifying whitespace or indentation.

    Locates the inner code tag or pre container and extracts unmodified raw code text
    alongside any identified language class attribute.
    """
    try:
        code_el = pre_tag.find("code")
        target = code_el if isinstance(code_el, Tag) else pre_tag
        raw_code = target.get_text()
        lang: str | None = None
        for cls in (target.get("class") or []) + (pre_tag.get("class") or []):
            if isinstance(cls, str) and cls.startswith("language-"):
                lang = cls.removeprefix("language-")
                break
        return raw_code, lang
    except Exception:
        return pre_tag.get_text(), None


def _compute_content_hash(title: str, blocks: list[ContentBlock]) -> str:
    """Compute a deterministic SHA-256 digest of extracted title and content blocks.

    Hashes the page title and sequence of content blocks including exact code whitespace
    to detect modifications for incremental indexing.
    """
    try:
        hasher = hashlib.sha256()
        hasher.update(title.encode("utf-8"))
        for block in blocks:
            hasher.update(b"\x00")
            hasher.update(block.kind.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(" > ".join(block.heading_path).encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update((block.anchor or "").encode("utf-8"))
            hasher.update((block.language or "").encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(block.text.encode("utf-8"))
        return hasher.hexdigest()
    except Exception as exc:
        raise RuntimeError(f"Error computing content hash: {exc}") from exc


def extract_page(html: str, canonical_url: str, final_url: str) -> ExtractedPage:
    """Extract document content in reading order from raw documentation HTML.

    Strips navigation chrome, tracks hierarchical heading paths, extracts paragraphs,
    lists, tables, and verbatim code blocks, and returns a structured ExtractedPage.
    """
    try:
        soup = BeautifulSoup(html, "html.parser")
        container = (
            soup.select_one(".td-content")
            or soup.select_one("main")
            or soup.select_one("article")
            or soup.body
            or soup
        )

        for selector in _CHROME_SELECTORS:
            for el in container.select(selector):
                el.decompose()

        h1 = container.find("h1")
        if h1 is not None:
            title = _collapse_inline_ws(h1.get_text(" ", strip=True))
        elif soup.title and soup.title.string:
            title = _collapse_inline_ws(soup.title.string).strip()
        else:
            title = canonical_url

        blocks: list[ContentBlock] = []
        heading_stack: list[tuple[int, str, str | None]] = []

        def current_heading_path() -> list[str]:
            return [item[1] for item in heading_stack]

        def current_anchor() -> str | None:
            for _, _, anchor in reversed(heading_stack):
                if anchor:
                    return anchor
            return None

        def walk(node: Tag) -> None:
            for child in node.children:
                if isinstance(child, Comment):
                    continue
                if isinstance(child, NavigableString) and str(child).strip():
                    blocks.append(
                        ContentBlock(
                            kind="paragraph",
                            text=_collapse_inline_ws(str(child)),
                            heading_path=current_heading_path(),
                            anchor=current_anchor(),
                        )
                    )
                if not isinstance(child, Tag):
                    continue
                name = child.name.lower()

                if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    level = int(name[1])
                    heading_text = _collapse_inline_ws(child.get_text(" ", strip=True))
                    if not heading_text:
                        continue
                    if level == 1 and heading_text == title and not heading_stack:
                        continue
                    anchor = child.get("id")
                    if not isinstance(anchor, str) or not anchor.strip():
                        anchor = None
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading_text, anchor))
                    continue

                if name == "pre":
                    code_text, lang = _extract_code_block(child)
                    if code_text:
                        blocks.append(
                            ContentBlock(
                                kind="code",
                                text=code_text,
                                heading_path=current_heading_path(),
                                anchor=current_anchor(),
                                language=lang,
                            )
                        )
                    continue

                if name == "div":
                    classes = child.get("class") or []
                    if "alert" in classes and not child.find("pre"):
                        note_text = _collapse_inline_ws(child.get_text(" ", strip=True))
                        if note_text:
                            blocks.append(
                                ContentBlock(
                                    kind="note",
                                    text=note_text,
                                    heading_path=current_heading_path(),
                                    anchor=current_anchor(),
                                )
                            )
                        continue
                    walk(child)
                    continue

                if name == "p":
                    text = _collapse_inline_ws(child.get_text(" ", strip=True))
                    if text:
                        blocks.append(
                            ContentBlock(
                                kind="paragraph",
                                text=text,
                                heading_path=current_heading_path(),
                                anchor=current_anchor(),
                            )
                        )
                    continue

                if name in {"ul", "ol"}:
                    if child.find("pre"):
                        for item in child.find_all("li", recursive=False):
                            walk(item)
                        continue
                    text = _extract_list(child)
                    if text:
                        blocks.append(
                            ContentBlock(
                                kind="list",
                                text=text,
                                heading_path=current_heading_path(),
                                anchor=current_anchor(),
                            )
                        )
                    continue

                if name == "table":
                    text = _extract_table(child)
                    if text:
                        blocks.append(
                            ContentBlock(
                                kind="table",
                                text=text,
                                heading_path=current_heading_path(),
                                anchor=current_anchor(),
                            )
                        )
                    continue

                if name in {
                    "section",
                    "blockquote",
                    "article",
                    "main",
                    "dl",
                    "strong",
                    "em",
                    "span",
                    "a",
                    "code",
                }:
                    walk(child)

        walk(container)
        content_hash = _compute_content_hash(title, blocks)
        return ExtractedPage(
            canonical_url=canonical_url,
            final_url=final_url,
            title=title,
            content_hash=content_hash,
            blocks=blocks,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to extract page content from HTML: {exc}") from exc
