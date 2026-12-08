"""Load markdown documents and split them into section-level chunks with metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from datetime import date
from pathlib import Path

import yaml

from .config import GENERAL_TEAM, PRINCIPAL_TEAMS

MAX_WORDS_PER_CHUNK = 300
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_SUBHEADING_RE = re.compile(r"^###\s+(.+?)\s*$", re.MULTILINE)
_NUMBERED_RE = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+(.*)$")
REQUIRED_META = ("doc_id", "title", "team", "version", "status")


def _normalize_meta(meta: dict, path: Path) -> dict:
    """Map assignment front matter (date, team=all, status=current) to internal fields."""
    out = dict(meta)
    missing = [f for f in REQUIRED_META if f not in out]
    if missing:
        raise ValueError(f"{path.name}: missing front matter fields {missing}")
    if "effective_date" not in out:
        if "date" not in out:
            raise ValueError(f"{path.name}: missing effective_date (or date)")
        out["effective_date"] = out["date"]

    team = str(out["team"]).strip().lower()
    if team == "all":
        team = GENERAL_TEAM
    if team not in PRINCIPAL_TEAMS:
        raise ValueError(f"{path.name}: unknown team {out['team']!r}")
    out["team"] = team

    raw_status = str(out["status"]).strip().lower()
    if raw_status in ("active", "current"):
        out["status"] = "active"
    elif raw_status.startswith("superseded") or raw_status in ("archived", "inactive", "deprecated"):
        out["status"] = "superseded"
    else:
        raise ValueError(
            f"{path.name}: status must be active/current or superseded, got {out['status']!r}"
        )
    return out


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<doc_id>@<version>#<section_id>[.partN]"
    doc_id: str
    title: str
    team: str
    version: str
    effective_date: str
    status: str  # "active" | "superseded"
    section_id: str
    section_title: str
    text: str
    part: int = 0
    source_file: str = ""

    @property
    def embed_text(self) -> str:
        """Text used for embeddings and reranking: context-enriched with title and section."""
        return f"{self.title} - {self.section_title}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _split_long(text: str) -> list[str]:
    """Pack paragraphs into pieces of at most MAX_WORDS_PER_CHUNK words."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    current: list[str] = []
    words = 0
    for paragraph in paragraphs:
        n = len(paragraph.split())
        if current and words + n > MAX_WORDS_PER_CHUNK:
            pieces.append("\n\n".join(current))
            current, words = [], 0
        current.append(paragraph)
        words += n
    if current:
        pieces.append("\n\n".join(current))
    return pieces or [text.strip()]


def _numbered_subsections(section_text: str) -> list[tuple[str, str, str]]:
    """Split a ## section on numbered ### headings (handbook subsections such as 5.3)."""
    matches = list(_SUBHEADING_RE.finditer(section_text))
    if not matches:
        return []
    out: list[tuple[str, str, str]] = []
    for i, match in enumerate(matches):
        numbered = _NUMBERED_RE.match(match.group(1).strip())
        if not numbered:
            continue
        section_id, section_title = numbered.group(1), numbered.group(2)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(section_text)
        text = section_text[match.end() : end].strip()
        if text:
            out.append((section_id, section_title, text))
    return out


def _append_chunks(
    chunks: list[Chunk],
    seen_sections: set[str],
    meta: dict,
    effective: str,
    path: Path,
    section_id: str,
    section_title: str,
    section_text: str,
) -> None:
    if section_id in seen_sections:
        raise ValueError(f"{path.name}: duplicate section id {section_id!r}")
    seen_sections.add(section_id)
    for part, piece in enumerate(_split_long(section_text)):
        suffix = f".part{part}" if part else ""
        chunks.append(
            Chunk(
                chunk_id=f"{meta['doc_id']}@{meta['version']}#{section_id}{suffix}",
                doc_id=str(meta["doc_id"]),
                title=str(meta["title"]),
                team=str(meta["team"]),
                version=str(meta["version"]),
                effective_date=effective,
                status=str(meta["status"]),
                section_id=section_id,
                section_title=section_title,
                text=piece,
                part=part,
                source_file=path.name,
            )
        )


def parse_document(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER_RE.match(raw)
    if not match:
        raise ValueError(f"{path.name}: missing front matter")
    meta = _normalize_meta(yaml.safe_load(match.group(1)) or {}, path)

    effective = meta["effective_date"]
    effective = effective.isoformat() if isinstance(effective, date) else str(effective)
    body = raw[match.end():]

    headings = list(_HEADING_RE.finditer(body))
    if not headings:
        raise ValueError(f"{path.name}: no '## ' sections found")

    chunks: list[Chunk] = []
    seen_sections: set[str] = set()
    for i, heading in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        section_text = body[heading.end():end].strip()
        if not section_text:
            continue
        subsections = _numbered_subsections(section_text)
        if subsections:
            for section_id, section_title, piece in subsections:
                _append_chunks(chunks, seen_sections, meta, effective, path, section_id, section_title, piece)
            continue
        label = heading.group(1)
        numbered = _NUMBERED_RE.match(label)
        section_id, section_title = (numbered.group(1), numbered.group(2)) if numbered else (_slug(label), label)
        _append_chunks(chunks, seen_sections, meta, effective, path, section_id, section_title, section_text)
    return chunks


def load_corpus(corpus_dir: Path) -> list[Chunk]:
    files = sorted(corpus_dir.rglob("*.md"))
    if not files:
        raise FileNotFoundError(f"No markdown documents found under {corpus_dir}")
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path in files:
        for chunk in parse_document(path):
            if chunk.chunk_id in seen:
                raise ValueError(f"Duplicate chunk id {chunk.chunk_id}")
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    return chunks
