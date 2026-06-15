#!/usr/bin/env python3
"""Lesson -> core content -> video & slide prompts pipeline (DeepSeek powered).

Source of truth is the class PDF (text extracted locally with PyMuPDF, so
nothing is missed and segmentation is exact). If no PDF is present it falls back
to report.md.

Each book lives in its own self-contained folder under classes/, so the system
scales to many PDFs. Run from the project root:

    python pipeline/run.py class8/science          # one book (subject)
    python pipeline/run.py class8                  # all subjects in class8
    python pipeline/run.py --all                    # every book under classes/
    python pipeline/run.py class8/science --dry-run        # plan only, no API calls
    python pipeline/run.py class8/science --stage outline  # just detect lessons
    python pipeline/run.py class8/science --only 6         # only lesson #6
    python pipeline/run.py class8/science --force          # ignore cached outputs

A "book" is any folder that directly holds a PDF (or report.md). Nest freely:
classes/<class>/<subject>/ — outputs are generated INSIDE that subject folder.

    classes/class8/science/
        *.pdf                  the textbook PDF (preferred source)
        report.md              OCR text fallback if no PDF is present
        units.json   OPTIONAL  manual unit boundaries, [{"title","start_page"}]
                               (start_page is the 1-based PDF page number)
        meta.json    OPTIONAL  {"grade": "8", "subject": "Science"}
        _work/outline.json     detected lessons (cache)
        lessons/NN-slug.md     core content per lesson           (output)
        slides/NN-slug/        slide deck per lesson (.pptx/.json/.md)  (output)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import helpers as H
from deepseek import DeepSeekClient, DeepSeekError

PIPELINE_DIR = Path(__file__).resolve().parent
TEMPLATES = PIPELINE_DIR / "templates"


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
def load_template(name: str) -> str:
    return H.read_text(TEMPLATES / name)


def make_client(cfg: dict) -> DeepSeekClient:
    H.load_dotenv(PIPELINE_DIR / ".env")
    H.load_dotenv(Path.cwd() / ".env")
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    model = os.environ.get("DEEPSEEK_MODEL") or cfg["model"]
    return DeepSeekClient(
        api_key=api_key,
        model=model,
        base_url=cfg["base_url"],
        timeout=cfg["request_timeout_seconds"],
        max_retries=cfg["max_retries"],
        disable_thinking=cfg.get("disable_thinking", True),
    )


def find_source(class_dir: Path):
    """Return ('pdf', path) | ('md', path) | (None, None)."""
    pdfs = sorted(class_dir.glob("*.pdf"))
    if pdfs:
        return "pdf", pdfs[0]
    md = class_dir / "report.md"
    if md.exists():
        return "md", md
    return None, None


def course_meta(class_dir: Path, sniff_text: str) -> dict:
    meta_path = class_dir / "meta.json"
    if meta_path.exists():
        m = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        m = H.detect_course_meta(sniff_text.splitlines())
    m.setdefault("grade", "")
    m.setdefault("subject", "the subject")
    return m


# --------------------------------------------------------------------------- #
# Stage 1 — outline (lesson detection)
# --------------------------------------------------------------------------- #
def ai_outline_pdf(doc, class_dir, work_dir, client, cfg):
    """Scanned-book outline: OCR'd front matter -> DeepSeek -> clean units.

    Also auto-writes meta.json (grade/subject) and units.json (editable, 1-based
    start pages) so subsequent runs are deterministic and need no API call.
    """
    import pdf_extract as PDF

    system = load_template("outline_pdf.txt")
    payload = PDF.front_matter_text(doc, cfg.get("outline_pdf_pages", 14))
    reply = client.chat(system, payload, temperature=cfg.get("outline_temperature", 0.0),
                        max_tokens=4096, json_mode=True)
    data = H.extract_json(reply)
    if not isinstance(data, dict):
        raise DeepSeekError("AI outline did not return a JSON object")

    ai_units = [u for u in data.get("units", []) if isinstance(u, dict) and u.get("title")]
    if len(ai_units) < 2:
        raise DeepSeekError("AI outline found fewer than 2 chapters in the front matter")
    units = PDF.units_from_ai(doc, ai_units)

    # Persist meta.json (only if the user hasn't provided one).
    meta_path = class_dir / "meta.json"
    if not meta_path.exists():
        grade = str(data.get("grade", "")).strip()
        subject = str(data.get("subject", "")).strip()
        if grade or subject:
            H.write_text(meta_path, json.dumps({"grade": grade, "subject": subject}) + "\n")
            print(f"  wrote meta.json  (grade {grade or '?'}, {subject or '?'})")

    # Persist an editable units.json (1-based start pages) for stable re-runs.
    rows = [{"title": u["title"], "start_page": u["start_page"] + 1} for u in units]
    H.write_text(class_dir / "units.json", json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    return units


def outline_pdf(doc, class_dir, work_dir, force, dry_run, fallback_pages_per_unit=0,
                scanned=False, client=None, cfg=None):
    import pdf_extract as PDF

    out_path = work_dir / "outline.json"
    override = class_dir / "units.json"

    if override.exists():
        units = PDF.units_from_override(doc, json.loads(override.read_text("utf-8")))
        H.write_text(out_path, json.dumps(units, indent=2))
        print(f"  using units.json override -> {len(units)} units")
        return units

    if out_path.exists() and not force:
        units = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"  cached outline -> {len(units)} units (use --force to redo)")
        return units

    # Scanned books: the OCR'd Contents page is too noisy for rule-based parsing,
    # so have the model read the front matter. Needs a real run (no API in dry-run).
    if scanned and client is not None:
        print("  scanned PDF -> AI outline from OCR'd front matter")
        units = ai_outline_pdf(doc, class_dir, work_dir, client, cfg)
        H.write_text(out_path, json.dumps(units, indent=2))
        print(f"  detected {len(units)} units (AI) -> wrote units.json + meta.json:")
    elif scanned and client is None:
        print("  scanned PDF + --dry-run: AI outline needs a real run; "
              "showing a rough fixed-section preview instead")
        return PDF._fixed_chunk_units(doc, fallback_pages_per_unit or 16)
    else:
        units = PDF.detect_units(doc, fallback_pages_per_unit)  # deterministic, 0 tokens
        H.write_text(out_path, json.dumps(units, indent=2))
        print(f"  detected {len(units)} units from PDF structure (0 tokens):")

    for u in units:
        n = u["end_page"] - u["start_page"] + 1
        print(f"    {u['index']:>2}. {u['title']}  (pages {u['start_page']+1}-{u['end_page']+1}, {n}p)")
    return units


def outline_md(lines, cfg, client, work_dir, force, dry_run):
    out_path = work_dir / "outline.json"
    if out_path.exists() and not force:
        units = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"  cached outline -> {len(units)} units")
        return units
    candidates = H.extract_heading_candidates(lines)
    batch = cfg["outline_candidate_batch"]
    n_calls = max(1, (len(candidates) + batch - 1) // batch)
    print(f"  {len(candidates)} candidate heading lines -> {n_calls} small call(s)")
    if dry_run:
        return []
    system = load_template("outline.txt")
    detections = []
    for k in range(n_calls):
        part = candidates[k * batch : (k + 1) * batch]
        payload = "\n".join(f"{ln}| {t}" for ln, t in part)
        try:
            reply = client.chat(system, payload, temperature=cfg["outline_temperature"],
                                 max_tokens=2048, json_mode=True)
            data = H.extract_json(reply)
            detections.extend(data.get("units", []) if isinstance(data, dict) else [])
        except (DeepSeekError, json.JSONDecodeError, ValueError) as e:
            print(f"    call {k+1}: skipped ({e})")
    lessons = H.merge_outline(detections, len(lines))
    for L in lessons:  # carry line ranges
        L["start_line"], L["end_line"] = L["start_line"], L["end_line"]
    H.write_text(out_path, json.dumps(lessons, indent=2))
    print(f"  detected {len(lessons)} lessons")
    return lessons


# --------------------------------------------------------------------------- #
# Stage 2 — core content extraction
# --------------------------------------------------------------------------- #
def stage_content(lessons, get_raw, cfg, client, struct_dir, meta, dry_run, force, only):
    template = load_template("core_content.txt")
    budget = cfg["clean_chunk_tokens"]
    for L in lessons:
        if only and L["index"] != only:
            continue
        slug = f"{L['index']:02d}-{H.slugify(L['title'])}"
        out_path = struct_dir / f"{slug}.md"
        if out_path.exists() and not force:
            print(f"  [{L['index']:>2}] cached: {out_path.name}")
            continue

        raw = "\n".join(H.pretrim(get_raw(L).splitlines()))
        sub_chunks = H.chunk_text_by_tokens(raw, budget)
        parts = len(sub_chunks)

        if dry_run:
            print(f"  [{L['index']:>2}] {L['title']}: ~{H.estimate_tokens(raw)} tok -> "
                  f"{parts} clean call(s) -> {out_path.name}")
            continue

        pieces = []
        for p, chunk in enumerate(sub_chunks, 1):
            system = template.format(
                subject=meta["subject"], grade=meta["grade"],
                title=L["title"], part=p, parts=parts,
            )
            cleaned = client.chat(system, chunk, temperature=cfg["clean_temperature"],
                                  max_tokens=cfg["clean_max_output_tokens"])
            pieces.append(cleaned.strip())
            print(f"  [{L['index']:>2}] {L['title']}: cleaned part {p}/{parts}")

        content = pieces[0] if parts == 1 else _merge_parts(L["title"], pieces)
        H.write_text(out_path, content + "\n")
        print(f"  [{L['index']:>2}] wrote {out_path.name}")


def _merge_parts(title, pieces):
    merged = [f"# {title}"]
    for piece in pieces:
        body = piece.splitlines()
        if body and body[0].strip().startswith("# "):
            body = body[1:]
        merged.append("\n".join(body).strip())
    return "\n\n".join(b for b in merged if b).strip()


# --------------------------------------------------------------------------- #
# Stage 3 — slide decks (structured JSON -> .pptx + .md)
# --------------------------------------------------------------------------- #
def _cap_slides(deck: dict, limit: int) -> dict:
    """Safety net: keep the deck within `limit` slides (first N-1 + the last)."""
    slides = deck.get("slides") or []
    if len(slides) > limit:
        deck["slides"] = slides[: limit - 1] + slides[-1:]
    return deck


def stage_slides(lessons, get_raw, cfg, client, struct_dir, slides_dir, meta,
                 source, dry_run, force, only):
    slides_tpl = load_template("slides_prompt.txt")
    limit = cfg["target_slide_count"]

    for L in lessons:
        if only and L["index"] != only:
            continue
        slug = f"{L['index']:02d}-{H.slugify(L['title'])}"
        content_path = struct_dir / f"{slug}.md"
        lesson_dir = slides_dir / slug          # each lesson gets its own folder
        pptx_path = lesson_dir / f"{slug}.pptx"
        json_path = lesson_dir / f"{slug}.json"
        md_path = lesson_dir / f"{slug}.md"

        # "content" mode needs the cleaned lesson file; "raw" reads the source.
        if source == "content" and not content_path.exists():
            print(f"  [{L['index']:>2}] SKIP (no core content yet; run --stage content "
                  f"or set slides_source=raw): {content_path.name}")
            continue
        if pptx_path.exists() and not force:
            print(f"  [{L['index']:>2}] cached: {lesson_dir.name}/")
            continue
        if dry_run:
            print(f"  [{L['index']:>2}] {L['title']}: would generate {lesson_dir.name}/ "
                  f"(<= {limit} slides: .pptx + .json + .md)")
            continue

        import slides_pptx as SP

        if source == "raw":
            core = "\n".join(H.pretrim(get_raw(L).splitlines()))
        else:
            core = H.read_text(content_path)
        system = slides_tpl.format(
            subject=meta["subject"], grade=meta["grade"], title=L["title"], slide_count=limit
        )
        reply = client.chat(system, core, temperature=cfg["slides_temperature"],
                            max_tokens=cfg["slides_max_output_tokens"], json_mode=True)
        try:
            deck = _cap_slides(H.extract_json(reply), limit)
        except (json.JSONDecodeError, ValueError) as e:
            print(f"  [{L['index']:>2}] FAILED to parse slide JSON ({e}); skipping {slug}")
            continue

        H.write_text(json_path, json.dumps(deck, indent=2, ensure_ascii=False))
        H.write_text(md_path, SP.render_markdown(deck))
        n = SP.render_pptx(deck, pptx_path)
        print(f"  [{L['index']:>2}] wrote {lesson_dir.name}/{pptx_path.name} ({n} slides) + .json + .md")


# --------------------------------------------------------------------------- #
# Book discovery (scalable + nested: classes/<class>/<subject>/ ... any depth)
# A "book" is any directory that directly contains a PDF (or report.md). Its
# outputs (lessons/, slides/, _work/) live inside it. So you can nest freely:
#   classes/class8/science/test.pdf   -> book "class8/science"
#   classes/class9/math/algebra.pdf   -> book "class9/math"
# --------------------------------------------------------------------------- #
BOOKS_DIR = "classes"
_OUTPUT_DIRS = {"lessons", "slides", "_work"}


def has_source(d: Path) -> bool:
    return any(d.glob("*.pdf")) or (d / "report.md").exists()


def find_books_under(base: Path) -> list[Path]:
    """Every directory under `base` that directly holds a PDF/report.md."""
    if not base.is_dir():
        return []
    books = set()
    if has_source(base):
        books.add(base)
    for p in list(base.rglob("*.pdf")) + list(base.rglob("report.md")):
        if p.parent.name not in _OUTPUT_DIRS:
            books.add(p.parent)
    return sorted(books)


def discover_books(root: Path) -> list[Path]:
    return find_books_under(root / BOOKS_DIR)


def resolve_target(root: Path, name: str) -> Path | None:
    """Resolve a name to a directory (a book, or a class containing books)."""
    for cand in (root / BOOKS_DIR / name, root / name, Path(name)):
        if cand.is_dir():
            return cand
    return None


def book_label(root: Path, book_dir: Path) -> str:
    base = root / BOOKS_DIR
    try:
        return book_dir.relative_to(base).as_posix()
    except ValueError:
        return book_dir.name


def process_book(book_dir: Path, root: Path, args, cfg: dict, client) -> None:
    """Run the requested stages for a single self-contained book folder."""
    kind, src = find_source(book_dir)
    label = book_label(root, book_dir)
    work_dir = book_dir / "_work"
    struct_dir = book_dir / "lessons"   # core content per lesson
    slides_dir = book_dir / "slides"    # .pptx + .json + .md per lesson

    print("=" * 70)
    if kind == "pdf":
        import pdf_extract as PDF
        doc = PDF.open_pdf(src)
        scanned = PDF.needs_ocr(doc)
        if scanned:
            PDF.enable_ocr(doc, work_dir, cfg.get("ocr_language", "eng"), cfg.get("ocr_dpi", 300))
            print("Scanned/image-only PDF detected -> OCR enabled "
                  "(first run is slow; text cached in _work/ocr/).")
        print(f"Source: {src.name}  ({doc.page_count} pages)  |  Model: {cfg['model']}  |  dry-run: {args.dry_run}")
        print("\nStage 1: outline")
        lessons = outline_pdf(doc, book_dir, work_dir, args.force, args.dry_run,
                              cfg.get("fallback_pages_per_unit", 0), scanned, client, cfg)
        meta = course_meta(book_dir, PDF.page_text(doc, 0) + "\n" + PDF.page_text(doc, 1))
        print(f"Book: {label}  |  Grade {meta['grade'] or '?'}  |  {meta['subject']}")
        get_raw = lambda L: PDF.unit_pages_text(doc, L)
    else:
        lines = H.read_lines(src)
        meta = course_meta(book_dir, "\n".join(lines[:60]))
        print(f"Book: {label}  |  Grade {meta['grade'] or '?'}  |  {meta['subject']}")
        print(f"Source: {src.name}  ({len(lines):,} lines, OCR fallback)  |  Model: {cfg['model']}\n")
        print("Stage 1: outline (from report.md)")
        lessons = outline_md(lines, cfg, client, work_dir, args.force, args.dry_run)
        get_raw = lambda L: "\n".join(lines[L["start_line"] - 1 : L["end_line"]])

    slides_source = (args.slides_source or cfg["slides_source"]).lower()

    # In "raw" mode slides are built straight from the source, so the core-content
    # pass isn't needed (unless the user explicitly asks for --stage content).
    run_content = args.stage == "content" or (args.stage == "all" and slides_source == "content")
    if run_content and (lessons or args.dry_run):
        print("\nStage 2: core content")
        stage_content(lessons, get_raw, cfg, client, struct_dir, meta, args.dry_run, args.force, args.only)
    elif args.stage == "all" and slides_source == "raw":
        print("\nStage 2: core content — skipped (slides_source=raw)")

    if args.stage in ("slides", "all") and (lessons or args.dry_run):
        print(f"\nStage 3: slide decks (.pptx)  [source: {slides_source}]")
        stage_slides(lessons, get_raw, cfg, client, struct_dir, slides_dir, meta,
                     slides_source, args.dry_run, args.force, args.only)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("book", nargs="?",
                    help="a book (e.g. class8/science) or a class to process all its "
                         "subjects (e.g. class8)")
    ap.add_argument("--all", action="store_true", help="process every book under classes/")
    ap.add_argument("--stage", choices=["outline", "content", "slides", "all"], default="all")
    ap.add_argument("--slides-source", choices=["content", "raw"], default=None,
                    help="build slides from cleaned core content (default) or straight "
                         "from the PDF (raw = ~70%% fewer tokens, skips Stage 2)")
    ap.add_argument("--only", type=int, default=0, help="process only this lesson number")
    ap.add_argument("--force", action="store_true", help="ignore cached outputs and regenerate")
    ap.add_argument("--dry-run", action="store_true", help="plan only; make no API calls")
    ap.add_argument("--config", default=str(PIPELINE_DIR / "config.json"))
    args = ap.parse_args()

    root = Path.cwd()
    cfg = H.load_config(Path(args.config))

    if args.all:
        books = discover_books(root)
        if not books:
            print(f"ERROR: no books with a PDF/report.md under {root / BOOKS_DIR}/.", file=sys.stderr)
            return 1
    elif args.book:
        target = resolve_target(root, args.book)
        if target is None:
            print(f"ERROR: '{args.book}' not found under {root / BOOKS_DIR}/.", file=sys.stderr)
            return 1
        # A book itself, or a class/folder containing one or more books.
        books = [target] if has_source(target) else find_books_under(target)
        if not books:
            print(f"ERROR: no PDF/report.md in '{args.book}' or its subfolders.", file=sys.stderr)
            return 1
    else:
        ap.error("provide a book/class name (e.g. class8 or class8/science) or --all")
        return 2

    client = None if args.dry_run else make_client(cfg)

    print(f"Processing {len(books)} book(s): {', '.join(book_label(root, b) for b in books)}")
    for b in books:
        process_book(b, root, args, cfg, client)

    print("=" * 70)
    if client is not None:
        print(f"Done. Usage: {client.usage_summary()}")
    else:
        print("Dry run complete. No API calls were made.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except DeepSeekError as e:
        print(f"\nAPI error: {e}", file=sys.stderr)
        sys.exit(1)
