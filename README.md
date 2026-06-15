# Lesson → Slide Deck Pipeline

Turn a textbook **PDF** into, **per lesson (unit)**:

1. a clean **core-content** Markdown file, and
2. a ready-to-use **slide deck** — a real **`.pptx`** file (plus the structured
   `.json` it was built from and a readable `.md`).

Powered by the **DeepSeek API** (`deepseek-v4-flash` by default, in fast
**non-thinking** mode) for the content, and **python-pptx** to render the decks
locally. The PDF is read **locally** with PyMuPDF, so unit splitting is exact and
nothing is missed.

---

## Why the PDF (and not just the .md)

The first version read a hand-made `report.md`. That text was a lossy OCR dump,
so heading detection missed units (only 5 of 11 were found). Reading the PDF
fixes this because the PDF gives us **exact page boundaries** and the book's
**printed Contents page** — so units are split *deterministically* (see below),
not by guessing from noisy text.

Important honesty note: the PDF here is a *scanned* book whose embedded text
layer has the **same OCR typos** as the old `report.md` (e.g. "n1etals"). So
reading the PDF does **not** give cleaner characters — it gives **completeness +
correct segmentation**. The OCR typos are then repaired by the AI cleaning step
(Stage 2). If you ever need truly clean text, that requires sending page
*images* to a vision model — far more expensive (see "Token cost" below).

---

## Folder layout

A **book** = any folder that directly holds a PDF. Nest by **class → subject**,
and outputs are generated **inside that subject folder**. Add as many classes and
subjects as you like.

```
video generation/                 <- project root (run commands from here)
├── pipeline/                      <- the system (this code)
│   ├── run.py                     main CLI
│   ├── pdf_extract.py             PDF text + deterministic unit segmentation
│   ├── slides_pptx.py             renders slide JSON -> .pptx
│   ├── deepseek.py                API client
│   ├── helpers.py                 chunking / parsing / IO
│   ├── config.json                tunable settings
│   ├── requirements.txt           pymupdf + python-pptx
│   ├── .env.example               -> copy to .env, add your key + model
│   └── templates/                 the AI prompts (edit to change output style)
│
└── classes/
    ├── class8/
    │   ├── science/               <- a "book": holds the PDF + its outputs
    │   │   ├── test.pdf           INPUT: the textbook PDF (any *.pdf works)
    │   │   ├── units.json         OPTIONAL: manual unit boundaries
    │   │   ├── meta.json          OPTIONAL: {"grade":"8","subject":"Science"}
    │   │   ├── _work/             cache (outline.json)
    │   │   ├── lessons/           OUTPUT: core content, one file per unit
    │   │   │   ├── 01-scientific-learning.md
    │   │   │   └── ...
    │   │   └── slides/            OUTPUT: one folder per unit
    │   │       └── 01-scientific-learning/
    │   │           ├── 01-scientific-learning.pptx   <- PowerPoint/Google Slides
    │   │           ├── 01-scientific-learning.json   <- structured deck spec
    │   │           └── 01-scientific-learning.md     <- readable outline
    │   └── math/                  another subject (its own PDF + outputs)
    └── class9/
        └── science/               another class, same idea
```

Add a book: make a `classes/<class>/<subject>/` folder, drop one PDF in it, then:
- `python pipeline/run.py class8/science` — that one subject
- `python pipeline/run.py class8` — every subject in class8
- `python pipeline/run.py --all` — every book under `classes/`

---

## Setup (one time)

1. Install the one dependency:
   ```powershell
   python -m pip install -r pipeline/requirements.txt
   ```
2. Get a DeepSeek API key: <https://platform.deepseek.com/> → **API keys**.
3. Copy `pipeline/.env.example` to `pipeline/.env`, paste your key, pick a model:
   ```
   DEEPSEEK_API_KEY=sk-...
   DEEPSEEK_MODEL=deepseek-v4-flash
   ```
   `DEEPSEEK_MODEL` (env) overrides `model` in `config.json`. Use
   `deepseek-v4-flash` for cheapest/fastest, or `deepseek-v4-pro` for stronger
   output at ~3x the price.

---

## Usage

Run from the **project root**.

```powershell
# 0. Preview the plan WITHOUT spending tokens (recommended first):
python pipeline/run.py class8/science --dry-run

# 1. Full run for one book: split units -> core content -> slide decks (.pptx)
python pipeline/run.py class8/science

# A whole class (all its subjects), or EVERY book under classes/:
python pipeline/run.py class8
python pipeline/run.py --all

# Single stage / single unit / force regen / cheaper raw mode:
python pipeline/run.py class8/science --stage outline
python pipeline/run.py class8/science --stage content
python pipeline/run.py class8/science --stage slides
python pipeline/run.py class8/science --only 6
python pipeline/run.py class8/science --force
python pipeline/run.py class8/science --slides-source raw
```

**Resumable:** every output file is cached; re-running skips finished work and
continues where it stopped. `--force` redoes.

---

## How it works (3 stages)

1. **Outline (deterministic, 0 tokens)** — finds the printed *Contents* page,
   parses `(title, page)` for every unit, calibrates the constant offset between
   printed page numbers and PDF page indices, and slices the book into units by
   page range. For class8 this yields all **11 units** exactly. No API call.

2. **Core content** — each unit's pages are pre-trimmed (footers/page-numbers/
   blank runs removed) and sent to DeepSeek, which repairs OCR typos, drops
   exercises/filler, and emits clean structured Markdown →
   `class8structure/NN-slug.md`. A whole unit fits one call thanks to the 1M
   context.

3. **Slides** — DeepSeek turns each core-content file into a **structured slide
   deck (JSON)**, and **python-pptx renders it to a real `.pptx`** locally. Each
   unit gets **its own folder** `slides/NN-slug/` with three files:
   - `NN-slug.pptx` — the finished deck (themed title/section/bullets/two-column/
     closing layouts, with speaker notes + a visual suggestion per slide).
   - `NN-slug.json` — the structured spec it was built from (edit + re-render).
   - `NN-slug.md` — a readable outline, also usable as a prompt for external AI
     slide tools (Gamma, etc.) via the embedded `master_prompt`.

   **Slide limit:** capped at **~10 slides** per deck (set by
   `target_slide_count` in `config.json`). The model condenses the most
   important concepts to fit; a hard safety cap trims any overflow.

### Slides → PowerPoint / Google Slides
The `.pptx` opens directly in **PowerPoint**, **LibreOffice**, and **Keynote**.
For **Google Slides**: upload the `.pptx` to Google Drive and choose *Open with →
Google Slides* (or *File → Import slides*). No Google API or account setup is
needed. Want images on the slides? Each slide carries a *visual suggestion* in
its notes — add pictures by hand or with an image tool.

---

## Token cost (your question)

For a ~337-page book like this:

- **What this pipeline does (text path):** the whole book is ~**120K tokens** of
  text. It passes through the cleaner once (Stage 2 input ≈ 120K), plus prompt
  generation output (Stage 3, now uncapped). Ballpark total **a few hundred K
  tokens**, i.e. roughly **US$0.10–0.30** on `deepseek-v4-flash`
  (~$0.14/M input, ~$0.28/M output; cache hits are far cheaper). The run prints
  an exact token summary at the end.
- **Sending the PDF as images (vision path, to fix OCR):** ~337 pages ×
  ~1.5–2K tokens/page ≈ **0.5–0.7M tokens per pass** — several times more, and
  DeepSeek's text API can't accept images anyway (you'd need a vision model like
  Claude/Gemini). Not recommended unless OCR quality is unacceptable.

So the cheapest way to "not miss anything" is exactly what we do: read the PDF's
text + page structure locally (0 tokens for extraction/segmentation) and only
spend tokens on cleaning + slide generation.

**Want it even cheaper?** Measured cost of a full book is ~$0.07. Most of that is
making the full `lessons/*.md` core content and then re-reading it to build
slides. If you don't need those files, run with **`--slides-source raw`** (or set
`"slides_source": "raw"` in config) to build slides straight from the PDF in one
pass — about **70% fewer tokens (~$0.02/book)**. Stage 2 is skipped entirely.

---

## Tuning (`pipeline/config.json`)

| Key | Meaning |
| --- | --- |
| `model` | `deepseek-v4-flash` or `deepseek-v4-pro`. Env `DEEPSEEK_MODEL` overrides. |
| `disable_thinking` | `true` = non-thinking mode = far fewer output tokens |
| `clean_chunk_tokens` | token budget per cleaning call (40k → ~1 call/unit) |
| `target_slide_count` | max slides per deck (default 10) |
| `slides_source` | `content` = build slides from cleaned `lessons/*.md` (default); `raw` = build straight from the PDF (~70% fewer tokens, skips Stage 2, no core-content files). Override per run with `--slides-source`. |
| `clean_max_output_tokens` / `slides_max_output_tokens` | output caps; raise if long output gets cut off |
| `*_temperature` | creativity per stage |

To change the **style/format** of the output, edit `pipeline/templates/*`.

---

## Overrides

- **Wrong unit split?** Add `class8/science/units.json` (page numbers are 1-based):
  ```json
  [
    {"title": "Scientific Learning", "start_page": 5},
    {"title": "Information and Communication Technology", "start_page": 22}
  ]
  ```
- **Wrong grade/subject?** Add `class8/science/meta.json`:
  ```json
  {"grade": "8", "subject": "Science and Technology"}
  ```
- **No PDF?** If the class folder has only `report.md`, the pipeline falls back
  to OCR-text mode (AI heading detection). The PDF path is preferred.

---

## Notes

- Spot-check the `class8structure/*.md` core-content files before generating
  slide decks — the AI repairs OCR but isn't perfect.
- The pipeline is instructed never to invent facts; it stays faithful to the
  extracted content.
