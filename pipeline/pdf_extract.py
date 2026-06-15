"""PDF text extraction + deterministic unit/lesson segmentation (PyMuPDF).

Why this exists: the OCR text layer inside the scanned PDF is identical in
*quality* to the hand-made report.md (same OCR typos), BUT the PDF gives us
exact PAGE boundaries and the book's printed Contents page. That lets us split
the book into its units *deterministically* — no AI tokens, nothing missed —
which fixes the earlier problem where only 5 of 11 units were detected from the
flat text.

Strategy:
  1. Find the printed "Contents" page and parse (title, printed_page) pairs.
  2. Calibrate the constant offset between printed page numbers and PDF page
     indices (printed page 1 == PDF page index 4  ->  offset 3 for this book).
  3. unit start index = printed_page + offset. Ranges run to the next start.

A manual <class>/units.json override and an LLM-free design keep it robust.
"""

from __future__ import annotations

import os
import re
import statistics
from pathlib import Path
from shutil import which

try:
    import fitz  # PyMuPDF
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "PyMuPDF is required for PDF input. Install it with:\n"
        "    python -m pip install pymupdf"
    ) from e


def _norm(s: str) -> str:
    """Casefold + collapse to word characters, Unicode-aware.

    Uses ``\\w`` (not ``[a-z0-9]``) so non-Latin scripts survive — Devanagari
    titles in Nepali books would otherwise normalise to an empty string and
    never match in the body. For ASCII text the result is unchanged.
    """
    return re.sub(r"[\W_]+", " ", s.casefold(), flags=re.UNICODE).strip()


def open_pdf(path):
    return fitz.open(str(path))


# --------------------------------------------------------------------------- #
# OCR for image-only (scanned) PDFs — uses PyMuPDF's built-in Tesseract.
#
# Some textbooks ship as pure page images with no text layer. We detect that
# and OCR each page on demand the first time its text is requested, caching the
# result to _work/ocr/NNNN.txt so re-runs are instant and free. Only Tesseract
# is required (no Ghostscript), and the rest of the pipeline is unchanged: it
# keeps calling page_text() and transparently gets OCR text back.
# --------------------------------------------------------------------------- #
_TESS_DIRS = [
    r"C:\Program Files\Tesseract-OCR",
    r"C:\Program Files (x86)\Tesseract-OCR",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR"),
]
_OCR_STATE: dict[int, dict] = {}   # id(doc) -> {dir, lang, dpi, tessdata, mem}


def _locate_tesseract() -> str | None:
    """Return the tessdata dir, putting tesseract.exe on PATH if found."""
    found_dir = None
    if which("tesseract"):
        found_dir = os.path.dirname(which("tesseract"))
    else:
        for d in _TESS_DIRS:
            if os.path.exists(os.path.join(d, "tesseract.exe")):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
                found_dir = d
                break
    if not found_dir:
        return None
    tessdata = os.environ.get("TESSDATA_PREFIX") or os.path.join(found_dir, "tessdata")
    os.environ.setdefault("TESSDATA_PREFIX", tessdata)
    return tessdata


def needs_ocr(doc, min_total_chars: int = 200) -> bool:
    """True if the PDF has essentially no extractable text (a scanned book)."""
    total = 0
    for i in range(doc.page_count):
        total += len(doc[i].get_text("text").strip())
        if total >= min_total_chars:
            return False
    return True


_DEVANAGARI = (0x0900, 0x097F)
_COMMON_EN = {"the", "and", "of", "to", "in", "is", "for", "on", "with", "as",
              "are", "this", "that", "page", "grade", "book", "name", "an",
              "at", "it", "or", "be", "by", "we", "you", "they", "school"}


def _script_counts(text: str) -> tuple[int, int]:
    """Return (Devanagari code points, ASCII letters) in `text`."""
    dev = asc = 0
    for ch in text:
        o = ord(ch)
        if _DEVANAGARI[0] <= o <= _DEVANAGARI[1]:
            dev += 1
        elif ch.isascii() and ch.isalpha():
            asc += 1
    return dev, asc


def text_layer_garbled(doc, sample_pages: int = 6) -> bool:
    """True if the PDF *has* a text layer but it is unusable gibberish.

    Catches legacy Devanagari font encodings (Preeti/Kantipur etc.) that store
    Nepali as remapped ASCII bytes: ``get_text()`` returns symbol-heavy nonsense
    that is not real text, so such books must be OCR'd instead of trusting the
    layer. Returns False for genuine English (real Latin words) and for genuine
    Unicode Devanagari (which is perfectly usable).
    """
    start = min(doc.page_count // 5, 10)   # sample the body, not cover/TOC
    sample = "\n".join(doc[p].get_text("text")
                       for p in range(start, min(start + sample_pages, doc.page_count)))
    if len(sample.strip()) < 100:
        return False                       # too little to judge; needs_ocr covers empty
    dev, asc = _script_counts(sample)
    if dev >= 0.10 * (dev + asc + 1):
        return False                       # real Devanagari Unicode -> usable
    words = re.findall(r"[a-z]{2,}", sample.lower())
    if len(words) < 30:
        return False                       # not enough Latin words to call it garbage
    hit_rate = sum(1 for w in words if w in _COMMON_EN) / len(words)
    return hit_rate < 0.02                 # real English hits common words far more often


def enable_ocr(doc, work_dir, language: str = "eng", dpi: int = 300,
               force: bool = False) -> None:
    """Turn on transparent, cached OCR for `doc`. Raises if Tesseract is missing.

    `language` is a Tesseract code, optionally a '+'-joined combo (e.g. "eng",
    "nep", "eng+nep" for a mixed English/Nepali book). `force=True` OCRs every
    page even when it already has a text layer — needed to re-OCR a digital PDF
    in another language. The cache lives in a per-language subfolder so switching
    languages never serves stale text.
    """
    tessdata = _locate_tesseract()
    if not tessdata or not os.path.isdir(tessdata):
        raise SystemExit(
            "This PDF has no text layer and needs OCR, but Tesseract was not found.\n"
            "Install it (Windows):  winget install --id UB-Mannheim.TesseractOCR -e\n"
            "then reopen the terminal and re-run."
        )
    requested = [l for l in language.split("+") if l]
    present = [l for l in requested
               if os.path.exists(os.path.join(tessdata, f"{l}.traineddata"))]
    if not present:
        raise SystemExit(
            f"Tesseract has no language data for: {', '.join(requested) or language} "
            f"(looked in {tessdata}).\n"
            "Download the matching <lang>.traineddata from "
            "https://github.com/tesseract-ocr/tessdata and drop it there.\n"
            "Nepali is 'nep'; for a mixed book use --ocr-lang eng+nep."
        )
    if len(present) < len(requested):
        dropped = [l for l in requested if l not in present]
        print(f"    note: no OCR language data for {', '.join(dropped)} -> "
              f"using '{'+'.join(present)}' (install the pack for better results).")
    language = "+".join(present)
    safe_lang = re.sub(r"[^a-z0-9]+", "_", language.lower()).strip("_") or "eng"
    cdir = Path(work_dir) / "ocr" / safe_lang
    cdir.mkdir(parents=True, exist_ok=True)
    _OCR_STATE[id(doc)] = {"dir": cdir, "lang": language, "dpi": dpi,
                           "tessdata": tessdata, "mem": {}, "force": force}


def _ocr_page(doc, idx: int, st: dict) -> str:
    if idx in st["mem"]:
        return st["mem"][idx]
    cache = st["dir"] / f"{idx:04d}.txt"
    if cache.exists():
        txt = cache.read_text(encoding="utf-8")
    else:
        print(f"    OCR page {idx + 1}...", flush=True)
        page = doc[idx]   # keep one reference alive for the textpage's lifetime
        tp = page.get_textpage_ocr(flags=0, language=st["lang"],
                                   dpi=st["dpi"], full=True, tessdata=st["tessdata"])
        txt = page.get_text("text", textpage=tp)
        cache.write_text(txt, encoding="utf-8")
    st["mem"][idx] = txt
    return txt


def page_text(doc, idx: int) -> str:
    raw = doc[idx].get_text("text")
    st = _OCR_STATE.get(id(doc))
    if st is None:
        return raw
    if raw.strip() and not st.get("force"):
        return raw
    return _ocr_page(doc, idx, st)


def find_title_page(doc, title: str, exclude: set[int]) -> int | None:
    """First page (not in `exclude`) whose leading text contains `title`."""
    nt = _norm(title)
    for p in range(doc.page_count):
        if p in exclude:
            continue
        if nt and nt in _norm(page_text(doc, p)[:120]):
            return p
    return None


_TOC_HEADERS = {"contents", "table of contents", "index", "units", "chapters"}


def find_contents_page(doc, titles_hint: list[str] | None = None) -> int | None:
    """Locate the printed table-of-contents page within the first ~15 pages.

    Matches several common header spellings ("Contents", "Table of Contents",
    "Index", ...). This is only a *hint*: detect_units() also scans the front
    matter and scores each page, so a missed/odd header is not fatal.
    """
    for p in range(min(15, doc.page_count)):
        head = _norm(page_text(doc, p)[:200])
        if any(head.startswith(h) or f" {h} " in f" {head} " for h in _TOC_HEADERS):
            return p
    # Fallback: the page mentioning the most unit titles.
    if titles_hint:
        best, best_n = None, 0
        for p in range(min(15, doc.page_count)):
            n = sum(1 for h in titles_hint if _norm(h) in _norm(page_text(doc, p)))
            if n > best_n:
                best, best_n = p, n
        if best_n >= 4:
            return best
    return None


def parse_contents(text: str) -> list[tuple[str, int | None]]:
    """Parse '<unit no> / <title> / <printed page>' triples from the TOC text.

    Unit numbers are expected to run 1, 2, 3, ... which disambiguates them from
    the page numbers that share the same column. Titles may span lines.
    """
    lines = [l.strip() for l in text.splitlines()]
    # Start after the 'Contents' header if present.
    start = 0
    for i, l in enumerate(lines):
        if l.lower() == "contents":
            start = i + 1
            break

    units: list[tuple[str, int | None]] = []
    expected = 1
    i = start
    n = len(lines)
    while i < n:
        l = lines[i]
        if l.isdigit() and int(l) == expected:
            title_parts: list[str] = []
            page: int | None = None
            j = i + 1
            while j < n:
                lj = lines[j]
                if not lj:
                    j += 1
                    continue
                if lj.isdigit():
                    page = int(lj)
                    j += 1
                    break
                title_parts.append(lj)
                j += 1
            title = " ".join(" ".join(title_parts).split())
            if title:
                units.append((title, page))
                expected += 1
                i = j
                continue
        i += 1
    return units


# --------------------------------------------------------------------------- #
# Additional TOC parsers (robust across book layouts)
#
# parse_contents() above handles the strict "unit-number / title / page"
# multi-line layout. Real books vary a lot, so detect_units() also tries the
# two parsers below and keeps whichever yields the most sane entries.
# --------------------------------------------------------------------------- #
_LEAD_LABEL_RE = re.compile(r"^(?:chapter|unit|lesson|ch|section)\s+\d+\s*[:.)\-]?\s*", re.I)
_LEAD_NUM_RE = re.compile(r"^\d+\s*[:.)\-]+\s*")
# "Title .......... 12"  /  "Title ____ 12"  /  "Title - 12"
_LEADER_RE = re.compile(r"^(.*\S)[\s.…_\-]{2,}(\d{1,4})$")
# "Title 12"  (a non-digit run, a space, then a trailing page number)
_TRAIL_NUM_RE = re.compile(r"^(.*?\D)\s+(\d{1,4})$")


def _clean_toc_title(title: str) -> str:
    """Normalise whitespace and strip leaders / leading 'Chapter 3:' / '3.' etc."""
    t = " ".join(title.split())
    t = re.sub(r"[\s.…_\-]+$", "", t)   # trailing dot/underscore/dash leaders
    t = _LEAD_LABEL_RE.sub("", t)            # "Chapter 3:" / "Unit 3"
    t = _LEAD_NUM_RE.sub("", t)              # "3." / "3)" / "3-"
    return t.strip(" .…_-:")


def parse_contents_singleline(text: str) -> list[tuple[str, int | None]]:
    """Each TOC entry on its own line, ending in a page number (dot leaders ok)."""
    entries: list[tuple[str, int | None]] = []
    for raw in text.splitlines():
        l = raw.strip()
        if not l or l.isdigit() or l.lower() in _TOC_HEADERS:
            continue
        m = _LEADER_RE.match(l) or _TRAIL_NUM_RE.match(l)
        if not m:
            continue
        title, page = _clean_toc_title(m.group(1)), int(m.group(2))
        if len(title) >= 3 and not title.isdigit():
            entries.append((title, page))
    return entries


def parse_contents_multiline(text: str) -> list[tuple[str, int | None]]:
    """Generic: one or more title lines terminated by a page-number-only line.

    Unlike parse_contents(), this does not require sequential unit numbers, so
    it also handles TOCs whose entries carry no unit number at all.
    """
    entries: list[tuple[str, int | None]] = []
    title_parts: list[str] = []
    for raw in text.splitlines():
        l = raw.strip()
        if not l or l.lower() in _TOC_HEADERS:
            title_parts = []
            continue
        if l.isdigit():
            title = _clean_toc_title(" ".join(title_parts))
            if len(title) >= 3 and not title.isdigit():
                entries.append((title, int(l)))
            title_parts = []
        else:
            title_parts.append(l)
    return entries


def _sanitize_entries(entries, page_count: int) -> list[tuple[str, int | None]]:
    """Drop junk and enforce strictly increasing, in-range printed page numbers."""
    out: list[tuple[str, int | None]] = []
    last = 0
    for title, page in entries:
        if not title or title.isdigit() or len(title) > 90:
            continue
        if page is None:                       # resolved later by title search
            out.append((title, None))
            continue
        if page < 1 or page > page_count or page <= last:
            continue
        out.append((title, page))
        last = page
    return out


def best_toc_parse(text: str, page_count: int) -> tuple[list[tuple[str, int | None]], int]:
    """Run every parser on `text`; return (entries, score) for the best one.

    Score = number of entries that carry a real page number (the strong signal).
    Parsers are tried strict-first so they win ties.
    """
    best, best_score = [], 0
    for parser in (parse_contents, parse_contents_singleline, parse_contents_multiline):
        ent = _sanitize_entries(parser(text), page_count)
        score = sum(1 for _, p in ent if p is not None)
        if score > best_score:
            best, best_score = ent, score
    return best, best_score


def calibrate_offset(doc, units, contents_idx: int) -> int:
    """Median of (actual title page index - printed page number)."""
    offsets = []
    for title, printed in units:
        if printed is None:
            continue
        idx = find_title_page(doc, title, exclude={contents_idx})
        if idx is not None:
            offsets.append(idx - printed)
    return int(statistics.median(offsets)) if offsets else 0


def _fixed_chunk_units(doc, pages_per_unit: int) -> list[dict]:
    """Last-resort split into equal page ranges when no TOC can be parsed."""
    pages_per_unit = max(1, pages_per_unit)
    units = []
    for i, start in enumerate(range(0, doc.page_count, pages_per_unit)):
        end = min(start + pages_per_unit - 1, doc.page_count - 1)
        units.append({"index": i + 1, "title": f"Section {i + 1}",
                      "start_page": start, "end_page": end})
    return units


def detect_units(doc, fallback_pages_per_unit: int = 0) -> list[dict]:
    """Return [{index, title, start_page, end_page}] using 0-based page indices.

    start_page/end_page are inclusive PDF page indices. If no Contents page can
    be parsed and `fallback_pages_per_unit` > 0, the book is split into equal
    page-range "Section N" units instead of failing.
    """
    # Scan the front matter and keep the page that parses into the most units.
    # The detected header page (if any) is tried first so it wins ties.
    header_idx = find_contents_page(doc)
    candidates = ([header_idx] if header_idx is not None else []) + [
        p for p in range(min(15, doc.page_count)) if p != header_idx
    ]

    contents_idx, parsed, best_score = None, [], 0
    for p in candidates:
        text = page_text(doc, p)
        ent, score = best_toc_parse(text, doc.page_count)
        # A TOC may span two facing pages — try the pair too.
        if p + 1 < doc.page_count:
            ent2, score2 = best_toc_parse(text + "\n" + page_text(doc, p + 1), doc.page_count)
            if score2 > score:
                ent, score = ent2, score2
        if score > best_score:
            contents_idx, parsed, best_score = p, ent, score

    if contents_idx is None or best_score < 2:
        if fallback_pages_per_unit > 0:
            units = _fixed_chunk_units(doc, fallback_pages_per_unit)
            print(f"  no Contents page found -> split into {len(units)} fixed "
                  f"{fallback_pages_per_unit}-page sections "
                  f"(add units.json to customize)")
            return units
        raise ValueError(
            "Could not find or parse a Contents page automatically. Add a manual "
            "override at classes/<class>/<subject>/units.json — a list of "
            '[{"title": "...", "start_page": <1-based PDF page>}, ...].'
        )

    offset = calibrate_offset(doc, parsed, contents_idx)

    starts = []
    for title, printed in parsed:
        if printed is not None:
            idx = printed + offset
        else:
            idx = find_title_page(doc, title, exclude={contents_idx})
        if idx is None:
            continue
        idx = max(0, min(doc.page_count - 1, idx))
        starts.append((idx, title))

    return _finalize_units(doc, starts)


def _finalize_units(doc, starts: list[tuple[int, str]]) -> list[dict]:
    """Sort (start_idx, title) pairs, drop non-increasing dupes, build ranges."""
    starts = sorted(starts, key=lambda x: x[0])
    cleaned: list[tuple[int, str]] = []
    for idx, title in starts:
        if cleaned and idx <= cleaned[-1][0]:
            continue
        cleaned.append((idx, title))

    units = []
    for i, (idx, title) in enumerate(cleaned):
        end = cleaned[i + 1][0] - 1 if i + 1 < len(cleaned) else doc.page_count - 1
        units.append(
            {"index": i + 1, "title": title, "start_page": idx, "end_page": end}
        )
    return units


# --------------------------------------------------------------------------- #
# AI-assisted outline (for scanned books whose OCR'd Contents page is too noisy
# to parse with rules). We OCR the front matter, let the model turn it into a
# clean list of chapter titles, then locate each chapter's real page by finding
# its title as a heading in the OCR'd body — so garbled printed page numbers in
# the Contents don't matter.
# --------------------------------------------------------------------------- #
def front_matter_text(doc, pages: int = 14) -> str:
    """OCR/text of the first `pages` pages, with page markers, for the model."""
    out = []
    for p in range(min(pages, doc.page_count)):
        out.append(f"[[PAGE {p + 1}]]")
        out.append(page_text(doc, p))
    return "\n".join(out)


def toc_payload_text(doc, fallback_pages: int = 12) -> str:
    """Tight payload for the AI outline: the title page (grade/subject/language)
    plus the detected Table-of-Contents page and its two neighbours (a TOC often
    spans 2-3 pages). Falls back to the first `fallback_pages` pages when no TOC
    header is found. Sends far fewer tokens than all of the front matter.
    """
    pages = {0}
    ci = find_contents_page(doc)
    if ci is not None:
        pages.update(p for p in (ci, ci + 1, ci + 2) if p < doc.page_count)
    else:
        pages.update(range(min(fallback_pages, doc.page_count)))
    out = []
    for p in sorted(pages):
        out.append(f"[[PAGE {p + 1}]]")
        out.append(page_text(doc, p))
    return "\n".join(out)


def units_cover_book(units, page_count: int) -> bool:
    """Sanity-check a parsed outline: does it plausibly span the whole book?

    A correct outline has >= 2 units, starts near the front, and covers most of
    the pages. A mis-parse (e.g. only the tail of a themed multi-page TOC was
    read) starts deep into the book or covers little — that fails here and tells
    the caller to fall up to the AI outline.
    """
    if not units or len(units) < 2:
        return False
    first = units[0]["start_page"]
    last = units[-1]["end_page"]
    if first > 0.25 * page_count:
        return False
    return (last - first + 1) >= 0.5 * page_count


def locate_titles_in_order(doc, titles: list[str], start_idx: int = 0) -> dict[str, int]:
    """Map each title to the first page (>= start_idx, in order) whose top text
    contains it. Searching forward in chapter order avoids substring/duplicate
    mismatches (e.g. '...sum of 10' vs '...sum of 100')."""
    found: dict[str, int] = {}
    cur = max(0, start_idx)
    for title in titles:
        nt = _norm(title)
        if not nt:
            continue
        for p in range(cur, doc.page_count):
            if nt in _norm(page_text(doc, p)[:220]):
                found[title] = p
                cur = p  # next chapter starts at or after this page
                break
    return found


def units_from_ai(doc, ai_units: list[dict], contents_idx: int | None = None) -> list[dict]:
    """Build units from model-extracted [{title, page}] entries.

    Page is located primarily by finding the title in the OCR'd body (robust to
    garbled Contents page numbers); the model's printed page + a calibrated
    offset is the fallback when a title can't be found.
    """
    titles = [u["title"] for u in ai_units if u.get("title")]
    if contents_idx is None:
        # Search starts AFTER the Contents page; otherwise every title would
        # match the Contents listing first. Locate it by header or title density.
        found = find_contents_page(doc, titles)
        contents_idx = found if found is not None else 0
    located = locate_titles_in_order(doc, titles, contents_idx + 1)

    offs = [located[u["title"]] - u["page"]
            for u in ai_units
            if u.get("title") in located and isinstance(u.get("page"), int)]
    offset = int(statistics.median(offs)) if offs else 0

    starts = []
    for u in ai_units:
        title = u.get("title")
        if not title:
            continue
        if title in located:
            idx = located[title]
        elif isinstance(u.get("page"), int):
            idx = u["page"] + offset
        else:
            continue
        starts.append((max(0, min(doc.page_count - 1, idx)), title))

    return _finalize_units(doc, starts)


def units_from_override(doc, override: list[dict]) -> list[dict]:
    """Build units from a manual list of {title, start_page} (1-based pages)."""
    rows = sorted(override, key=lambda d: d["start_page"])
    units = []
    for i, d in enumerate(rows):
        start = d["start_page"] - 1  # to 0-based
        end = (rows[i + 1]["start_page"] - 2) if i + 1 < len(rows) else doc.page_count - 1
        units.append(
            {"index": i + 1, "title": d["title"], "start_page": start, "end_page": end}
        )
    return units


def unit_pages_text(doc, unit: dict) -> str:
    """Concatenate the text of all pages in a unit, with page markers."""
    parts = []
    for p in range(unit["start_page"], unit["end_page"] + 1):
        parts.append(f"[[PAGE {p + 1}]]")
        parts.append(page_text(doc, p))
    return "\n".join(parts)
