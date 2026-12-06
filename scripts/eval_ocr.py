"""OCR accuracy on simulated scans of real Arabic and English documents.

No hand transcription is needed: each source PDF has a text layer, which is the
ground truth. Every page is rendered to an image, optionally degraded like a
office scan (grey, slight skew, blur, noise, JPEG), wrapped in an image-only PDF,
and run through Full Sight's own `extract_document`, which must take its OCR
path because no text layer is left. Character error rate is computed against
the text layer after the benchmark's scoring normalisation.

    python scripts/eval_ocr.py data/uploads/*/*.pdf
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from full_sight.config import settings  # noqa: E402
from full_sight.eval.metrics import cer, normalise_for_scoring  # noqa: E402
from full_sight.ingest.extract import extract_document, ocr_available  # noqa: E402

SEED = 13


def scan(img: Image.Image, degrade: bool, rng: random.Random) -> Image.Image:
    img = img.convert("L")
    if not degrade:
        return img
    img = img.rotate(rng.uniform(-1.0, 1.0), expand=True, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    noise = Image.effect_noise(img.size, 18).convert("L")
    img = Image.blend(img, noise, 0.08)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=55)
    return Image.open(io.BytesIO(buf.getvalue()))


def image_pdf(images: list[Image.Image], path: Path) -> None:
    doc = pymupdf.open()
    for img in images:
        buf = io.BytesIO()
        img.save(buf, "PNG")
        page = doc.new_page(width=img.width * 72 / settings.ocr_dpi, height=img.height * 72 / settings.ocr_dpi)
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(path)


def word_f1(ref: str, hyp: str) -> tuple[float, float]:
    """Order-free word overlap: what retrieval needs, unaffected by reading order."""
    from collections import Counter
    r = Counter(normalise_for_scoring(ref).split())
    h = Counter(normalise_for_scoring(hyp).split())
    match = sum((r & h).values())
    recall = match / sum(r.values()) if r else 0.0
    precision = match / sum(h.values()) if h else 0.0
    return recall, (2 * precision * recall / (precision + recall) if precision + recall else 0.0)


def arabic_share(text: str) -> float:
    ar = len(re.findall(r"[؀-ۿ]", text))
    la = len(re.findall(r"[A-Za-z]", text))
    return ar / (ar + la) if ar + la else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdfs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data/experiments/ocr")
    args = ap.parse_args()
    if not ocr_available():
        sys.exit("tesseract is not installed: brew install tesseract tesseract-lang")
    args.out.mkdir(parents=True, exist_ok=True)

    # One copy of each document, even if uploaded to several meetings.
    unique: dict[str, Path] = {}
    for p in args.pdfs:
        unique.setdefault(p.name, p)

    rows = []
    rng = random.Random(SEED)
    for name, path in sorted(unique.items()):
        truth_doc = extract_document(path)
        truth = {}
        for u in truth_doc.units:
            m = re.match(r"p\. (\d+)", u.locator)
            if m:
                truth[int(m[1])] = truth.get(int(m[1]), "") + "\n" + u.text
        src = pymupdf.open(path)
        for condition in ("clean", "degraded"):
            images = [scan(Image.open(io.BytesIO(p.get_pixmap(dpi=settings.ocr_dpi).tobytes("png"))),
                           condition == "degraded", rng) for p in src]
            with tempfile.TemporaryDirectory() as tmp:
                scanned = Path(tmp) / name
                image_pdf(images, scanned)
                ocr_doc = extract_document(scanned)
            got: dict[int, str] = {}
            for u in ocr_doc.units:
                m = re.match(r"p\. (\d+)", u.locator)
                if m:
                    got[int(m[1])] = got.get(int(m[1]), "") + "\n" + u.text
            for page, ref in truth.items():
                if len(ref.strip()) < 20:
                    continue
                rows.append({"document": name, "page": page, "condition": condition,
                             "script": "arabic" if arabic_share(ref) > 0.5 else "latin",
                             "ref_chars": len(normalise_for_scoring(ref).replace(" ", "")),
                             "cer": cer(ref, got.get(page, "")),
                             "word_recall": word_f1(ref, got.get(page, ""))[0],
                             "word_f1": word_f1(ref, got.get(page, ""))[1],
                             "ocr_pages": ocr_doc.ocr_pages[:3]})
            print(f"{name} [{condition}]: {sum(1 for r in rows if r['document'] == name and r['condition'] == condition)} pages", flush=True)

    (args.out / "pages.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# OCR accuracy on simulated scans", "",
             f"Generated by `scripts/eval_ocr.py`. {len(unique)} documents; ground truth is each "
             "PDF's own text layer. Degraded = grey, ±1° skew, blur, noise, JPEG q55. "
             f"Tesseract `{settings.ocr_languages}` at {settings.ocr_dpi} dpi through `extract_document`.", "",
             "CER is sensitive to reading order (slides with columns and charts are read in a "
             "different order from the text layer); word recall and F1 are order-free and are "
             "what retrieval depends on.", "",
             "| Script | Condition | Pages | Characters | CER (char-weighted) | Word recall | Word F1 |",
             "|---|---|---|---|---|---|---|"]
    for script in ("arabic", "latin"):
        for condition in ("clean", "degraded"):
            sel = [r for r in rows if r["script"] == script and r["condition"] == condition]
            if not sel:
                continue
            chars = sum(r["ref_chars"] for r in sel)
            weighted = sum(r["cer"] * r["ref_chars"] for r in sel) / chars
            recall = sum(r["word_recall"] for r in sel) / len(sel)
            f1 = sum(r["word_f1"] for r in sel) / len(sel)
            lines.append(f"| {script} | {condition} | {len(sel)} | {chars} | {weighted:.1%} | {recall:.1%} | {f1:.1%} |")
    (args.out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
