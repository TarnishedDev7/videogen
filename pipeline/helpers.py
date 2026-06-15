"""Pure-Python helpers: env loading, IO, line chunking, slugs, outline merge.

No third-party dependencies. Everything here is deterministic and testable
without the API (used by --dry-run).
"""

from __future__ import annotations

import json
import re
from pathlib import Path


# --------------------------------------------------------------------------- #
# Environment / config
# --------------------------------------------------------------------------- #
def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ (no overwrite)."""
    import os

    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: Path) -> dict:
    defaults = {
        "model": "deepseek-v4-flash",
        "disable_thinking": True,
        "base_url": "https://api.deepseek.com",
        "request_timeout_seconds": 240,
        "max_retries": 5,
        # Stage 1 (outline detection from candidate heading lines; md fallback)
        "outline_candidate_batch": 800,
        "outline_temperature": 0.0,
        # Stage 2 (core content extraction). Large budget -> usually 1 call/unit.
        "clean_chunk_tokens": 40000,
        "clean_temperature": 0.2,
        "clean_max_output_tokens": 16384,
        # Stage 3 (slide-deck JSON generation).
        "slides_temperature": 0.5,
        "slides_max_output_tokens": 16384,
        "target_slide_count": 10,
        # "content" = build slides from the cleaned lessons/*.md (keeps them).
        # "raw"     = build slides straight from the PDF text (~70% fewer
        #             tokens, skips Stage 2, no standalone core-content files).
        "slides_source": "content",
        # OCR / PDF segmentation.
        "ocr_language": "eng+nep",   # mixed default; degrades to eng if nep pack absent
        "ocr_dpi": 300,
        "fallback_pages_per_unit": 16,
        "outline_pdf_pages": 12,
    }
    if path.exists():
        defaults.update(json.loads(path.read_text(encoding="utf-8")))
    return defaults


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_lines(path: Path) -> list[str]:
    return read_text(path).splitlines()


# --------------------------------------------------------------------------- #
# Text utilities
# --------------------------------------------------------------------------- #
def slugify(title: str, max_len: int = 60) -> str:
    s = title.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = s.strip("-")
    return s[:max_len].strip("-") or "lesson"


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for chunk budgeting."""
    return max(1, len(text) // 4)


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def number_lines(lines: list[str], start_index: int) -> str:
    """Render lines as 'NNNN| text' using 1-based absolute line numbers."""
    out = []
    for offset, text in enumerate(lines):
        out.append(f"{start_index + offset + 1}| {text}")
    return "\n".join(out)


FOOTER_RE = re.compile(r"science.*tech?n?\s*ology.*grade", re.IGNORECASE)
SUBSECTION_RE = re.compile(r"^\(?[0-9]{1,2}\s*[.)]\s*[0-9]")  # 1.1 / 2)3 etc.


def extract_heading_candidates(lines: list[str]) -> list[tuple[int, str]]:
    """Return (1-based line, text) for lines that *could* be unit headings.

    This is the token-saving core of Stage 1: instead of sending the whole
    18k-line file to the model, we deterministically keep only isolated,
    title-like lines (typically a few hundred) and let the model pick the real
    top-level units from those. Cuts outline input by ~50x.
    """
    n = len(lines)

    def blank(i: int) -> bool:
        return i < 0 or i >= n or not lines[i].strip()

    out: list[tuple[int, str]] = []
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or not (blank(i - 1) and blank(i + 1)):
            continue  # headings sit on their own line, framed by blanks
        if not (4 <= len(s) <= 70):
            continue
        if FOOTER_RE.search(s) or SUBSECTION_RE.match(s):
            continue
        words = [w for w in s.split() if w]
        # Allow single-word units (e.g. "Matter") but keep the Title-Case rule
        # below so lowercase stray words ("laboratory") are still dropped.
        letters = sum(c.isalpha() for c in s)
        if letters / len(s) < 0.6:
            continue
        caps = sum(1 for w in words if w[:1].isupper())
        if caps / len(words) < 0.6:  # Title Case-ish
            continue
        out.append((i + 1, s))
    return out


def pretrim(lines: list[str]) -> list[str]:
    """Conservatively drop OCR noise before sending text to the cleaner.

    Removes running footers and standalone page numbers, and collapses runs of
    blank lines to one. Never touches real content lines. Saves ~10-20% of
    Stage 2 input tokens.
    """
    out: list[str] = []
    prev_blank = False
    for raw in lines:
        s = raw.strip()
        if not s:
            if prev_blank:
                continue  # collapse consecutive blanks
            prev_blank = True
            out.append("")
            continue
        prev_blank = False
        if FOOTER_RE.search(s):
            continue
        if s.isdigit() and len(s) <= 4:  # lone page number
            continue
        out.append(raw)
    return out


def chunk_text_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Split text into chunks of <= ~max_tokens, breaking on line boundaries.

    Lets a whole unit be cleaned in as few calls as possible (one, usually)
    given the model's large context, while still capping any single request.
    """
    lines = text.splitlines()
    budget_chars = max_tokens * 4
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for ln in lines:
        add = len(ln) + 1
        if cur and cur_len + add > budget_chars:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0
        cur.append(ln)
        cur_len += add
    if cur:
        chunks.append("\n".join(cur))
    return chunks or [""]


def chunk_by_lines(
    lines: list[str], chunk_size: int, overlap: int
) -> list[tuple[int, int]]:
    """Yield (start_index, end_index_exclusive) windows over `lines`.

    Indices are 0-based into `lines`. Windows overlap by `overlap` lines so a
    heading sitting on a boundary is still seen whole in one window.
    """
    n = len(lines)
    if n == 0:
        return []
    step = max(1, chunk_size - overlap)
    windows = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        windows.append((start, end))
        if end >= n:
            break
        start += step
    return windows


# --------------------------------------------------------------------------- #
# Outline (lesson boundary) merging
# --------------------------------------------------------------------------- #
def merge_outline(detections: list[dict], total_lines: int) -> list[dict]:
    """Collapse overlapping/duplicate heading detections into final lessons.

    Each detection is {"line": int (1-based), "title": str}.

    Table-of-contents entries cluster tightly (a few lines apart) while real
    chapter starts are far apart. So when the same title is detected more than
    once we keep the occurrence with the LARGEST gap to the next heading; this
    naturally discards TOC/index copies in favour of the body occurrence.
    """
    clean = []
    for d in detections:
        line = d.get("line")
        title = (d.get("title") or "").strip()
        if not isinstance(line, int) or line < 1 or not title:
            continue
        if len(title) > 90 or "...." in title:  # dotted TOC leaders
            continue
        clean.append({"line": line, "title": title})

    if not clean:
        return []

    clean.sort(key=lambda d: d["line"])

    # gap to the next detection (real chapters have big gaps)
    for i, d in enumerate(clean):
        nxt = clean[i + 1]["line"] if i + 1 < len(clean) else total_lines + 1
        d["gap"] = nxt - d["line"]

    best_by_title: dict[str, dict] = {}
    for d in clean:
        key = normalize_title(d["title"])
        if key not in best_by_title or d["gap"] > best_by_title[key]["gap"]:
            best_by_title[key] = d

    survivors = sorted(best_by_title.values(), key=lambda d: d["line"])

    # Drop near-duplicate boundaries within ~5 lines of each other.
    deduped: list[dict] = []
    for d in survivors:
        if deduped and d["line"] - deduped[-1]["line"] < 5:
            continue
        deduped.append(d)

    # Assign end lines (exclusive of next start).
    lessons = []
    for i, d in enumerate(deduped):
        end = deduped[i + 1]["line"] - 1 if i + 1 < len(deduped) else total_lines
        lessons.append(
            {
                "index": i + 1,
                "title": d["title"],
                "start_line": d["line"],
                "end_line": end,
            }
        )
    return lessons


def extract_json(text: str) -> object:
    """Parse JSON from a model response, tolerating ```json fences / prose."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n", "", text)
        text = re.sub(r"\n```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Grab the first {...} or [...] span as a fallback.
        for opener, closer in (("{", "}"), ("[", "]")):
            i, j = text.find(opener), text.rfind(closer)
            if i != -1 and j != -1 and j > i:
                try:
                    return json.loads(text[i : j + 1])
                except json.JSONDecodeError:
                    continue
        raise


def detect_course_meta(lines: list[str]) -> dict:
    """Best-effort grade + subject sniff from the first lines of report.md."""
    head = "\n".join(lines[:60])
    grade_match = re.search(r"\bgrade\s*([0-9]{1,2})\b", head, re.IGNORECASE)
    grade = grade_match.group(1) if grade_match else ""
    subject = ""
    for ln in lines[:10]:
        s = ln.strip()
        if len(s) > 3 and not s.lower().startswith("grade"):
            subject = s
            break
    return {"grade": grade, "subject": subject}
