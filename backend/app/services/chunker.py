"""Structure-aware document chunking with intact code payloads."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from backend.app.core.config import Settings
from backend.app.services.extractor import ContentBlock, ExtractedPage
from backend.app.services.urls import build_section_url


@dataclass(frozen=True)
class DocumentChunk:
    """One retrievable chunk separating exact source payload from embedding text."""

    chunk_id: str
    canonical_url: str
    page_title: str
    heading_path: list[str]
    section: str
    anchor: str | None
    section_url: str
    source_text: str
    embed_text: str
    code_blocks: list[str]
    page_content_hash: str


def estimate_tokens(text: str) -> int:
    """Calculate an approximate subword token count for a text string.

    Uses a deterministic ratio of 1.35 tokens per whitespace-delimited word
    to estimate token lengths without invoking tokenizer models.
    """
    try:
        words = len(text.split())
        return max(1, int(words * 1.35)) if words else 0
    except Exception:
        return 0


def _split_long_table(table_text: str, max_tokens: int) -> list[str]:
    """Split an oversized markdown table into row subsets while repeating the header.

    Preserves the first two lines containing headers and column separators across all
    resulting table sub-chunks to maintain structural legibility.
    """
    try:
        lines = table_text.splitlines()
        if len(lines) <= 3 or estimate_tokens(table_text) <= max_tokens:
            return [table_text]

        header = lines[:2]
        rows = lines[2:]
        parts: list[str] = []
        current = list(header)
        for row in rows:
            candidate = "\n".join([*current, row])
            if len(current) > 2 and estimate_tokens(candidate) > max_tokens:
                parts.append("\n".join(current))
                current = [*header, row]
            else:
                current.append(row)
        if len(current) > 2:
            parts.append("\n".join(current))
        return parts
    except Exception:
        return [table_text]


def _split_long_prose(block: ContentBlock, max_tokens: int) -> list[str]:
    """Split oversized prose, list, or table blocks into semantically bounded sub-chunks.

    Divides paragraphs at sentence punctuation, splits lists by item lines, and delegates
    table partitioning to header-preserving row splitters.
    """
    try:
        if block.kind == "table":
            return _split_long_table(block.text, max_tokens)

        if estimate_tokens(block.text) <= max_tokens:
            return [block.text]

        if block.kind == "list":
            lines = block.text.splitlines()
            parts: list[str] = []
            buf: list[str] = []
            for line in lines:
                candidate = "\n".join([*buf, line])
                if buf and estimate_tokens(candidate) > max_tokens:
                    parts.append("\n".join(buf))
                    buf = [line]
                else:
                    buf.append(line)
            if buf:
                parts.append("\n".join(buf))
            return parts

        sentences = re.split(r"(?<=[.!?])\s+", block.text)
        parts = []
        buf = []
        for sent in sentences:
            candidate = " ".join([*buf, sent])
            if buf and estimate_tokens(candidate) > max_tokens:
                parts.append(" ".join(buf))
                buf = [sent]
            else:
                buf.append(sent)
        if buf:
            parts.append(" ".join(buf))
        return parts
    except Exception:
        return [block.text]


def _summarize_code_for_embedding(code_text: str, max_tokens: int) -> str:
    """Generate a compact embedding representation of large code using key identifiers.

    Extracts high-signal lines such as configuration keys, comments, and CLI invocations
    while keeping the total token count within specified limits.
    """
    try:
        kept_lines: list[str] = []
        seen: set[str] = set()
        for raw_line in code_text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            if (
                stripped.startswith("#")
                or ":" in stripped
                or stripped.startswith("- name:")
                or stripped.startswith("kubectl ")
            ) and stripped not in seen:
                seen.add(stripped)
                kept_lines.append(stripped)
            if estimate_tokens("\n".join(kept_lines)) >= max_tokens:
                break

        if not kept_lines:
            words = code_text.split()
            limit = max(1, int(max_tokens / 1.35))
            return " ".join(words[:limit])

        summary = "\n".join(kept_lines)
        if estimate_tokens(summary) > max_tokens:
            words = summary.split()
            limit = max(1, int(max_tokens / 1.35))
            summary = " ".join(words[:limit])
        return summary
    except Exception:
        return code_text[:max_tokens]


def _build_embed_text(
    header_prefix: str,
    prose_parts: list[str],
    code_blocks: list[str],
    source_text: str,
    embed_max_tokens: int,
) -> str:
    """Build a bounded embedding text string while leaving source payload untouched.

    Appends section header paths, prose explanations, and synthesized code summaries
    to produce a dense contextual passage suitable for model embedding.
    """
    try:
        full_candidate = f"{header_prefix}\n{source_text}"
        if estimate_tokens(full_candidate) <= embed_max_tokens:
            return full_candidate

        header_tokens = estimate_tokens(header_prefix)
        prose_text = "\n\n".join(prose_parts)
        prose_tokens = estimate_tokens(prose_text)
        remaining = max(60, embed_max_tokens - header_tokens - min(prose_tokens, 200))

        if prose_tokens > 200:
            prose_words = prose_text.split()
            prose_text = " ".join(prose_words[: int(200 / 1.35)])

        code_summaries = [
            _summarize_code_for_embedding(cb, max(40, remaining // max(1, len(code_blocks))))
            for cb in code_blocks
        ]
        parts = [header_prefix]
        if prose_text:
            parts.append(prose_text)
        if code_summaries:
            parts.append("\n".join(code_summaries))
        result = "\n\n".join(parts)
        if estimate_tokens(result) > embed_max_tokens:
            result = " ".join(result.split()[: int(embed_max_tokens / 1.35)])
        return result
    except Exception:
        return f"{header_prefix}\n{source_text}"[:embed_max_tokens]


def _stable_chunk_id(
    canonical_url: str,
    anchor: str | None,
    heading_path: list[str],
    section_index: int,
) -> str:
    """Generate a deterministic 24-character hexadecimal chunk identifier.

    Hashes the canonical page URL, section anchor, full heading breadcrumbs,
    and sequence index to maintain consistent IDs across indexing runs.
    """
    try:
        raw = f"{canonical_url}|{anchor or ''}|{' > '.join(heading_path)}|{section_index}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    except Exception as exc:
        raise RuntimeError(f"Error computing stable chunk id: {exc}") from exc


def chunk_page(page: ExtractedPage, settings: Settings) -> list[DocumentChunk]:
    """Partition an extracted documentation page into structured, retrievable chunks.

    Groups contiguous blocks sharing section headings and anchor identifiers,
    guaranteeing that code examples and explanatory text remain coherent.
    """
    try:
        if not page.blocks:
            return []

        sections: list[tuple[list[str], str | None, list[ContentBlock]]] = []
        for block in page.blocks:
            if (
                sections
                and sections[-1][0] == block.heading_path
                and sections[-1][1] == block.anchor
            ):
                sections[-1][2].append(block)
            else:
                sections.append((block.heading_path, block.anchor, [block]))

        return [
            chunk
            for heading_path, anchor, blocks in sections
            for chunk in _chunk_section(page, settings, heading_path, anchor, blocks)
        ]
    except Exception as exc:
        raise RuntimeError(f"Failed to chunk page '{page.canonical_url}': {exc}") from exc


def _chunk_section(
    page: ExtractedPage,
    settings: Settings,
    heading_path: list[str],
    anchor: str | None,
    blocks: list[ContentBlock],
) -> list[DocumentChunk]:
    """Construct document chunks within one isolated section boundary.

    Assembles prose and atomic code blocks into chunks respecting token bounds
    and ensures internal buffer state never leaks across heading boundaries.
    """
    try:
        chunks: list[DocumentChunk] = []
        section_name = heading_path[-1] if heading_path else page.title
        section_url = build_section_url(page.canonical_url, anchor)
        header_prefix = f"{page.title} | {' > '.join(heading_path)}" if heading_path else page.title
        header_tokens = estimate_tokens(header_prefix)
        target_body_tokens = max(80, settings.chunk_target_tokens - header_tokens)
        max_body_tokens = max(120, settings.chunk_max_tokens - header_tokens)

        items: list[tuple[str, str, str | None]] = []
        for b in blocks:
            if b.kind == "code":
                items.append(("code", b.text, b.language))
            else:
                for piece in _split_long_prose(b, max_body_tokens):
                    items.append((b.kind, piece, None))

        buf_items: list[tuple[str, str, str | None]] = []
        buf_tokens = 0
        section_chunk_idx = 0

        def flush() -> None:
            nonlocal buf_items, buf_tokens, section_chunk_idx
            if not buf_items:
                return
            prose_parts: list[str] = []
            code_blocks: list[str] = []
            rendered_parts: list[str] = []
            for kind, text, lang in buf_items:
                if kind == "code":
                    code_blocks.append(text)
                    fence = f"```{lang or ''}\n{text}```"
                    rendered_parts.append(fence)
                else:
                    prose_parts.append(text)
                    rendered_parts.append(text)

            source_text = "\n\n".join(rendered_parts)
            embed_text = _build_embed_text(
                header_prefix=header_prefix,
                prose_parts=prose_parts,
                code_blocks=code_blocks,
                source_text=source_text,
                embed_max_tokens=settings.embed_max_tokens,
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=_stable_chunk_id(
                        page.canonical_url, anchor, heading_path, section_chunk_idx
                    ),
                    canonical_url=page.canonical_url,
                    page_title=page.title,
                    heading_path=list(heading_path),
                    section=section_name,
                    anchor=anchor,
                    section_url=section_url,
                    source_text=source_text,
                    embed_text=embed_text,
                    code_blocks=code_blocks,
                    page_content_hash=page.content_hash,
                )
            )
            section_chunk_idx += 1
            buf_items = []
            buf_tokens = 0

        for kind, text, lang in items:
            item_tokens = estimate_tokens(text)
            if kind == "code":
                if buf_items and buf_tokens > 180 and (buf_tokens + item_tokens > max_body_tokens):
                    flush()
                buf_items.append((kind, text, lang))
                buf_tokens += item_tokens
                if buf_tokens >= target_body_tokens:
                    flush()
            else:
                if buf_items and (buf_tokens + item_tokens > target_body_tokens):
                    flush()
                buf_items.append((kind, text, lang))
                buf_tokens += item_tokens

        flush()
        return chunks
    except Exception as exc:
        raise RuntimeError(f"Error in _chunk_section for '{page.canonical_url}': {exc}") from exc
