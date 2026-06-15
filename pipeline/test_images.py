#!/usr/bin/env python3
"""Standalone tester for AI image generation (NOT wired into the pipeline).
Use it to judge illustration quality before deciding to integrate images into
the slide decks.

Default provider: Cloudflare Workers AI — FREE, no credit card (~230 Flux
images/day). Needs a free Cloudflare account: set CF_ACCOUNT_ID + CF_API_TOKEN
in pipeline/.env (token needs the "Workers AI" permission).
Other providers: --provider pollinations (now gated, often 402) or
--provider gemini (needs paid credits + GEMINI_API_KEY).

Usage (run from the project root):

    # 2 built-in Grade-8 science samples (free, Cloudflare):
    python pipeline/test_images.py

    # your own prompt(s):
    python pipeline/test_images.py "a labelled water cycle, flat vector style"

    # pull the visual: prompts from a generated slide deck:
    python pipeline/test_images.py --deck classes/class8/science/slides/06-force-and-motion/06-force-and-motion.json --max 4

Images are saved to image_tests/ (override with --out). Nothing else is touched.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import helpers as H  # only for load_dotenv (Gemini provider)

PIPELINE_DIR = Path(__file__).resolve().parent

DEFAULT_STYLE = (
    "clean flat vector educational illustration, bright friendly colors, "
    "simple shapes, white background, high clarity, no watermark, minimal text"
)

SAMPLE_PROMPTS = [
    "Balanced versus unbalanced forces on a wooden box: two equal arrows pushing "
    "from opposite sides (box still), beside two unequal arrows (box moving)",
    "The water cycle: sun, ocean, evaporation rising, a cloud, and rain falling "
    "back to the sea, with simple directional arrows",
]


# --------------------------------------------------------------------------- #
# Pollinations.ai — free, keyless
# --------------------------------------------------------------------------- #
def generate_pollinations(prompt, width, height, model, seed, timeout=180, max_retries=5):
    q = urllib.parse.quote(prompt, safe="")
    params = urllib.parse.urlencode(
        {"width": width, "height": height, "model": model, "seed": seed, "nologo": "true"}
    )
    url = f"https://image.pollinations.ai/prompt/{q}?{params}"
    headers = {"User-Agent": "Mozilla/5.0 (slide-pipeline image tester)"}

    last_err = "unknown error"
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ctype = resp.headers.get("Content-Type", "")
                data = resp.read()
            if ctype.startswith("image/") and len(data) > 1000:
                return ctype, data
            last_err = f"non-image response (type={ctype}, {len(data)}B)"
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            last_err = str(e)
        wait = min(2 ** attempt, 20)
        print(f"    retry {attempt}/{max_retries} in {wait}s... ({last_err[:120]})")
        time.sleep(wait)
    sys.exit(f"Pollinations failed after {max_retries} attempts: {last_err}")


# --------------------------------------------------------------------------- #
# Cloudflare Workers AI — free, no credit card
# --------------------------------------------------------------------------- #
def generate_cloudflare(prompt, model, timeout=120, max_retries=5):
    H.load_dotenv(PIPELINE_DIR / ".env")
    H.load_dotenv(Path.cwd() / ".env")
    acct = os.environ.get("CF_ACCOUNT_ID", "").strip()
    token = os.environ.get("CF_API_TOKEN", "").strip()
    if not (acct and token):
        sys.exit(
            "Set CF_ACCOUNT_ID and CF_API_TOKEN in pipeline/.env.\n"
            "  1. Sign up free at https://dash.cloudflare.com (no card).\n"
            "  2. Account ID: on the Workers & Pages overview page.\n"
            "  3. Token: My Profile -> API Tokens -> Create Token -> 'Workers AI' template."
        )
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{model}"
    body = json.dumps({"prompt": prompt}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}

    last_err = "unknown error"
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ctype = resp.headers.get("Content-Type", "")
                data = resp.read()
            if "application/json" in ctype:  # flux-1-schnell returns base64 in JSON
                j = json.loads(data)
                if not j.get("success", False):
                    sys.exit(f"Cloudflare error: {json.dumps(j.get('errors') or j)[:300]}")
                b64 = (j.get("result") or {}).get("image")
                if b64:
                    return "image/jpeg", base64.b64decode(b64)
                sys.exit(f"No image in response: {json.dumps(j)[:300]}")
            if ctype.startswith("image/"):  # SDXL models return raw bytes
                return ctype, data
            last_err = f"unexpected response type {ctype} ({len(data)}B)"
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:400]
            if e.code in (401, 403):
                sys.exit(f"Cloudflare auth failed — check CF_API_TOKEN has 'Workers AI' permission:\n{detail}")
            last_err = f"HTTP {e.code}: {detail}"
            if e.code == 429 or 500 <= e.code < 600:
                time.sleep(min(2 ** attempt, 20))
                continue
            sys.exit(last_err)
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = str(e)
            time.sleep(min(2 ** attempt, 20))
    sys.exit(f"Cloudflare failed after {max_retries} attempts: {last_err}")


# --------------------------------------------------------------------------- #
# Gemini — paid (needs credits)
# --------------------------------------------------------------------------- #
def _gemini_key() -> str:
    H.load_dotenv(PIPELINE_DIR / ".env")
    H.load_dotenv(Path.cwd() / ".env")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        sys.exit("No GEMINI_API_KEY in pipeline/.env (needed for --provider gemini).")
    return key


def generate_gemini(prompt, model, timeout=120, max_retries=5):
    api_key = _gemini_key()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    last_err = "unknown error"
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            parts = ((payload.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            for p in parts:
                inline = p.get("inlineData") or p.get("inline_data")
                if inline and inline.get("data"):
                    return inline.get("mimeType", "image/png"), base64.b64decode(inline["data"])
            sys.exit(f"No image returned: {json.dumps(payload)[:300]}")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            low = detail.lower()
            if e.code == 429 and ("depleted" in low or "billing" in low or "prepay" in low):
                sys.exit(f"Gemini billing error (needs credits): {detail[:400]}")
            last_err = f"HTTP {e.code}: {detail[:400]}"
            if e.code == 429 or 500 <= e.code < 600:
                time.sleep(min(2 ** attempt, 30))
                continue
            sys.exit(last_err)
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = str(e)
            time.sleep(min(2 ** attempt, 30))
    sys.exit(f"Gemini failed after {max_retries} attempts: {last_err}")


# --------------------------------------------------------------------------- #
def collect_prompts(args) -> list[str]:
    if args.deck:
        deck = json.loads(Path(args.deck).read_text(encoding="utf-8"))
        prompts = [s["visual"] for s in deck.get("slides", []) if s.get("visual")]
        if not prompts:
            sys.exit(f"No 'visual' prompts found in {args.deck}")
        return prompts[: args.max]
    return args.prompts or SAMPLE_PROMPTS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", nargs="*", help="image prompt(s); omit for built-in samples")
    ap.add_argument("--provider", choices=["cloudflare", "pollinations", "gemini"], default="cloudflare")
    ap.add_argument("--deck", help="a generated slide deck .json — use its visual: prompts")
    ap.add_argument("--max", type=int, default=4, help="max images when using --deck")
    ap.add_argument("--out", default="image_tests", help="output folder")
    ap.add_argument("--model", default=None, help="override model (flux/turbo, or a Gemini id)")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--no-style", action="store_true", help="don't append the default style suffix")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between calls")
    args = ap.parse_args()

    prompts = collect_prompts(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    default_model = {
        "cloudflare": "@cf/black-forest-labs/flux-1-schnell",
        "pollinations": "flux",
        "gemini": "gemini-2.5-flash-image",
    }
    model = args.model or default_model[args.provider]

    print(f"Provider: {args.provider}  |  model: {model}  |  images: {len(prompts)}  |  out: {out_dir}/\n")
    manifest = []
    for i, base_prompt in enumerate(prompts, 1):
        prompt = base_prompt if args.no_style else f"{base_prompt}. {DEFAULT_STYLE}"
        print(f"[{i}/{len(prompts)}] {base_prompt[:70]}...")
        if args.provider == "cloudflare":
            mime, data = generate_cloudflare(prompt, model)
        elif args.provider == "pollinations":
            mime, data = generate_pollinations(prompt, args.width, args.height, model, seed=i)
        else:
            mime, data = generate_gemini(prompt, model)
        ext = "jpg" if "jpeg" in mime else "png"
        path = out_dir / f"{i:02d}.{ext}"
        path.write_bytes(data)
        print(f"    saved {path}  ({len(data) // 1024} KB)")
        manifest.append(f"{path.name}\t{base_prompt}")
        if i < len(prompts):
            time.sleep(args.delay)

    (out_dir / "prompts.txt").write_text("\n".join(manifest), encoding="utf-8")
    print(f"\nDone. Open {out_dir}/ to view the images (prompts logged in prompts.txt).")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
