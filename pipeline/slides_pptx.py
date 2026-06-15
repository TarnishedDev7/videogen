"""Render a structured slide-deck JSON into a real .pptx (and a readable .md).

Dependency: python-pptx (`python -m pip install python-pptx`). The .pptx opens
in PowerPoint, LibreOffice, Keynote, and imports cleanly into Google Slides
(upload to Drive -> Open with Google Slides).

Expected JSON shape (see templates/slides_prompt.txt):
{
  "title": str, "subtitle": str,
  "theme": {"primary","accent","background","text"},   # #RRGGBB
  "master_prompt": str,
  "slides": [
    {"layout": "title|section|bullets|two_column|closing",
     "title": str, "subtitle"?: str, "bullets"?: [str],
     "columns"?: [[str],[str]], "visual"?: str, "notes"?: str}
  ]
}
"""

from __future__ import annotations

from pathlib import Path

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.enum.shapes import MSO_SHAPE
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "python-pptx is required to render slides. Install it with:\n"
        "    python -m pip install python-pptx"
    ) from e

# 16:9 canvas
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
MARGIN = Inches(0.7)


def _rgb(hexstr: str, fallback: str) -> RGBColor:
    s = (hexstr or "").strip().lstrip("#")
    if len(s) != 6:
        s = fallback.lstrip("#")
    try:
        return RGBColor(int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        f = fallback.lstrip("#")
        return RGBColor(int(f[0:2], 16), int(f[2:4], 16), int(f[4:6], 16))


class _Theme:
    def __init__(self, theme: dict):
        theme = theme or {}
        self.primary = _rgb(theme.get("primary"), "#2C5F8A")
        self.accent = _rgb(theme.get("accent"), "#FF9800")
        self.background = _rgb(theme.get("background"), "#FFFFFF")
        self.text = _rgb(theme.get("text"), "#222222")
        self.white = RGBColor(0xFF, 0xFF, 0xFF)
        self.muted = RGBColor(0x88, 0x88, 0x88)


def _bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def _textbox(slide, left, top, width, height):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    return tf


def _set(p, text, size, color, bold=False, align=PP_ALIGN.LEFT):
    p.text = text
    p.alignment = align
    r = p.runs[0]
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


def _notes(slide, notes: str, visual: str | None):
    parts = []
    if notes:
        parts.append(notes)
    if visual:
        parts.append(f"Visual suggestion: {visual}")
    if parts:
        slide.notes_slide.notes_text_frame.text = "\n\n".join(parts)


def _blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])  # blank layout


def _title_band(slide, theme, title):
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, Inches(1.4))
    band.fill.solid()
    band.fill.fore_color.rgb = theme.primary
    band.line.fill.background()
    tf = band.text_frame
    tf.margin_left = MARGIN
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _set(tf.paragraphs[0], title, 30, theme.white, bold=True)


def _bullets_into(tf, items, theme, size=20):
    first = True
    for item in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        _set(p, f"•  {item}", size, theme.text)
        p.space_after = Pt(8)
        first = False


def add_title_slide(prs, theme, s, deck_subtitle):
    slide = _blank(prs)
    _bg(slide, theme.primary)
    tf = _textbox(slide, MARGIN, Inches(2.6), SLIDE_W - 2 * MARGIN, Inches(2.5))
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _set(tf.paragraphs[0], s.get("title", ""), 44, theme.white, bold=True, align=PP_ALIGN.CENTER)
    sub = s.get("subtitle") or deck_subtitle
    if sub:
        p = tf.add_paragraph()
        _set(p, sub, 22, theme.white, align=PP_ALIGN.CENTER)
    _notes(slide, s.get("notes", ""), s.get("visual"))


def add_section_slide(prs, theme, s):
    slide = _blank(prs)
    _bg(slide, theme.accent)
    tf = _textbox(slide, MARGIN, Inches(3.0), SLIDE_W - 2 * MARGIN, Inches(1.6))
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _set(tf.paragraphs[0], s.get("title", ""), 38, theme.white, bold=True, align=PP_ALIGN.CENTER)
    _notes(slide, s.get("notes", ""), s.get("visual"))


def add_bullets_slide(prs, theme, s):
    slide = _blank(prs)
    _bg(slide, theme.background)
    _title_band(slide, theme, s.get("title", ""))
    tf = _textbox(slide, MARGIN, Inches(1.8), SLIDE_W - 2 * MARGIN, Inches(5.0))
    _bullets_into(tf, s.get("bullets", []) or [], theme)
    _notes(slide, s.get("notes", ""), s.get("visual"))


def add_two_column_slide(prs, theme, s):
    slide = _blank(prs)
    _bg(slide, theme.background)
    _title_band(slide, theme, s.get("title", ""))
    cols = s.get("columns") or [[], []]
    colw = (SLIDE_W - 2 * MARGIN - Inches(0.4)) / 2
    for i, items in enumerate(cols[:2]):
        left = MARGIN + i * (colw + Inches(0.4))
        tf = _textbox(slide, left, Inches(1.8), colw, Inches(5.0))
        _bullets_into(tf, items or [], theme, size=18)
    _notes(slide, s.get("notes", ""), s.get("visual"))


def add_closing_slide(prs, theme, s):
    slide = _blank(prs)
    _bg(slide, theme.primary)
    tf = _textbox(slide, MARGIN, Inches(2.2), SLIDE_W - 2 * MARGIN, Inches(3.2))
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _set(tf.paragraphs[0], s.get("title", "Summary"), 36, theme.white, bold=True, align=PP_ALIGN.CENTER)
    for item in s.get("bullets", []) or []:
        p = tf.add_paragraph()
        _set(p, item, 20, theme.white, align=PP_ALIGN.CENTER)
    _notes(slide, s.get("notes", ""), s.get("visual"))


_DISPATCH = {
    "title": add_title_slide,
    "section": add_section_slide,
    "bullets": add_bullets_slide,
    "two_column": add_two_column_slide,
    "closing": add_closing_slide,
}


def render_pptx(deck: dict, out_path: Path) -> int:
    """Render the deck JSON to a .pptx. Returns the number of slides."""
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    theme = _Theme(deck.get("theme"))
    deck_subtitle = deck.get("subtitle", "")

    slides = deck.get("slides") or []
    for s in slides:
        layout = (s.get("layout") or "bullets").lower()
        fn = _DISPATCH.get(layout, add_bullets_slide)
        if fn is add_title_slide:
            fn(prs, theme, s, deck_subtitle)
        else:
            fn(prs, theme, s)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return len(slides)


def render_markdown(deck: dict) -> str:
    """A human-readable outline of the deck (also pasteable into AI slide tools)."""
    lines = [f"# {deck.get('title','Slide Deck')}"]
    if deck.get("subtitle"):
        lines.append(f"*{deck['subtitle']}*")
    theme = deck.get("theme") or {}
    if theme:
        lines.append("")
        lines.append("**Theme:** " + ", ".join(f"{k} `{v}`" for k, v in theme.items()))
    lines.append("")
    for i, s in enumerate(deck.get("slides", []) or [], 1):
        lines.append(f"## Slide {i} — {s.get('title','')}  _({s.get('layout','bullets')})_")
        for b in s.get("bullets", []) or []:
            lines.append(f"- {b}")
        for col in s.get("columns", []) or []:
            for b in col:
                lines.append(f"- {b}")
        if s.get("visual"):
            lines.append(f"- _Visual:_ {s['visual']}")
        if s.get("notes"):
            lines.append(f"- _Notes:_ {s['notes']}")
        lines.append("")
    if deck.get("master_prompt"):
        lines.append("## Master prompt (for external AI slide tools)")
        lines.append(deck["master_prompt"])
    return "\n".join(lines).strip() + "\n"
