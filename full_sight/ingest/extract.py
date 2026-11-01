"""Document text extraction with OCR fallback for scanned pages.

Each file becomes a list of `Passage` units carrying a locator ("p. 4",
"slide 7", "§ 2") so that every agenda item and every answer can point back at
a place a human can open and check (proposal §2, §4).

Extraction accuracy is itself an evaluated quantity, so `ocr` is recorded per
unit rather than silently merged into the text.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..config import settings
from ..types import ExtractedDocument, Passage
from ..utils import detect_language

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".pptx", ".txt", ".md"}

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def ocr_available() -> bool:
    """True only if both the python wrapper and the tesseract binary are present."""
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _clean(text: str) -> str:
    text = text.replace("­", "")                  # soft hyphen
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Drop the zero-width marks OCR of Arabic scatters through output.
    text = re.sub(r"[​-‏‪-‮]", "", text)
    return text.strip()


def _unit(doc_id: str, order: int, text: str, source: str, locator: str,
          ocr: bool = False) -> Passage | None:
    text = _clean(text)
    if len(text) < 2:
        return None
    return Passage(
        id=f"{doc_id}:{order}",
        text=text,
        source=source,
        locator=locator,
        kind="document",
        language=detect_language(text),
        ocr=ocr,
        order=order,
    )


# --------------------------------------------------------------------------- #

def _extract_pdf(path: Path, doc_id: str) -> tuple[list[Passage], int, list[int]]:
    import fitz  # pymupdf

    units: list[Passage] = []
    ocr_pages: list[int] = []
    use_ocr = settings.ocr_enabled and ocr_available()

    with fitz.open(path) as pdf:
        for pno, page in enumerate(pdf, start=1):
            text = _page_text(page)
            # A page with almost no extractable text is a scan, not an empty page.
            if len(text.strip()) < settings.ocr_min_chars_per_page and use_ocr:
                ocr_text = _ocr_page(page)
                if len(ocr_text.strip()) > len(text.strip()):
                    text, was_ocr = ocr_text, True
                    ocr_pages.append(pno)
                else:
                    was_ocr = False
            else:
                was_ocr = False
            u = _unit(doc_id, pno, text, path.name, f"p. {pno}", ocr=was_ocr)
            if u:
                units.append(u)
        page_count = pdf.page_count
    return units, page_count, ocr_pages


# --------------------------------------------------------------------------- #
# Arabic lines in PDFs
#
# A PDF stores glyphs, not sentences. Browsers and many PDF writers emit an
# Arabic line as several runs in *visual* order, so plain extraction returns
# "2026 أغسطس31 مارس إلى1": every number pulled to the wrong end of its
# phrase. Ligatures add a second fault: lam-alef is often stored back to front
# ("األولى" for "الأولى"). Both break exactly what the meeting tools rely on —
# amounts, dates, names — so Arabic lines are rebuilt from glyph positions,
# which are reliable whatever order the writer stored them in.
# --------------------------------------------------------------------------- #

_AR_CHAR = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
_LTR_CHAR = re.compile(r"[A-Za-z0-9٠-٩۰-۹]")
_LTR_JOINERS = set(".,:/-'_ ")
"""Kept inside a left-to-right run when they sit between two LTR characters:
"1,240", "8.9", "15/10", "Full Sight". Anything else (%, brackets, Arabic
punctuation) takes the direction of the surrounding Arabic."""


def _page_text(page) -> str:  # noqa: ANN001
    """Page text with Arabic lines in logical order.

    Pages without Arabic go through PyMuPDF's own text output unchanged.
    """
    text = page.get_text("text") or ""
    if not _AR_CHAR.search(text):
        return text
    lines: list[str] = []
    for block in page.get_text("rawdict").get("blocks", []):
        for line in block.get("lines", []):
            chars = [c for span in line.get("spans", []) for c in span.get("chars", [])]
            lines.append(_line_text(chars))
    return "\n".join(lines)


def _glyph_clusters(chars: list[dict]) -> list[tuple[float, str]]:
    """Group characters into (x, text) units that move together.

    A combining vowel mark belongs to the character before it. A zero-width
    letter whose next glyph ends where it sits is half of a ligature written
    back to front (lam-alef stored as "أ" then "ل"): the pair becomes one unit
    in logical order.
    """
    import unicodedata

    out: list[list] = []
    i = 0
    while i < len(chars):
        c = chars[i]
        ch = c["c"]
        x0, x1 = c["bbox"][0], c["bbox"][2]
        nxt = chars[i + 1] if i + 1 < len(chars) else None
        if unicodedata.category(ch) == "Mn" and out:
            out[-1][1] += ch
        elif (x1 - x0 < 0.05 and nxt is not None and not ch.isspace()
              and abs(nxt["bbox"][2] - x0) < 0.6):
            out.append([nxt["bbox"][0], nxt["c"] + ch])
            i += 1
        else:
            out.append([x0, ch])
        i += 1
    return [(x, t) for x, t in out]


def _reverse_runs(text: str, is_run_char, joiners: set[str]) -> str:
    """Reverse each maximal run of `is_run_char` characters, letting `joiners`
    continue a run only when another run character follows."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if not is_run_char(text[i]):
            out.append(text[i])
            i += 1
            continue
        j = i
        while j + 1 < n and (is_run_char(text[j + 1]) or (
                text[j + 1] in joiners and j + 2 < n and is_run_char(text[j + 2]))):
            j += 1
        out.append(text[i:j + 1][::-1])
        i = j + 1
    return "".join(out)


def _line_text(chars: list[dict]) -> str:
    """One PDF line in reading order, from its glyphs' positions."""
    import unicodedata

    raw = "".join(c["c"] for c in chars)
    if not _AR_CHAR.search(raw):
        return raw
    clusters = _glyph_clusters(chars)
    order = sorted(range(len(clusters)), key=lambda k: (clusters[k][0], k))
    visual = [clusters[k][1] for k in order]          # left to right on the page

    arabic = len(_AR_CHAR.findall(raw))
    latin = len(re.findall(r"[A-Za-z]", raw))
    if arabic >= latin:
        # Right-to-left line: read the glyphs right to left, then turn numbers
        # and Latin words, which are always laid out left to right, back round.
        text = _reverse_runs("".join(reversed(visual)),
                             lambda ch: bool(_LTR_CHAR.match(ch)), _LTR_JOINERS)
    else:
        # A mainly English line quoting Arabic: only the Arabic runs are mirrored.
        # Clusters are reversed as units so ligatures keep their inner order.
        units = visual
        text, i = "", 0
        while i < len(units):
            if _AR_CHAR.search(units[i]):
                j = i
                while j + 1 < len(units) and (_AR_CHAR.search(units[j + 1]) or (
                        units[j + 1].isspace() and j + 2 < len(units) and _AR_CHAR.search(units[j + 2]))):
                    j += 1
                text += "".join(reversed(units[i:j + 1]))
                i = j + 1
            else:
                text += units[i]
                i += 1
    # Presentation-form glyphs (U+FB50–FEFF) back to plain letters.
    return unicodedata.normalize("NFKC", text) if re.search(r"[ﭐ-﻿]", text) else text


def _ocr_page(page) -> str:  # noqa: ANN001
    """Rasterise one PDF page and OCR it in Arabic + English."""
    import io

    import pytesseract
    from PIL import Image

    try:
        pix = page.get_pixmap(dpi=settings.ocr_dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img, lang=settings.ocr_languages)
    except Exception:
        return ""


def _extract_docx(path: Path, doc_id: str) -> tuple[list[Passage], int, list[int]]:
    import docx

    d = docx.Document(str(path))
    units: list[Passage] = []
    buf: list[str] = []
    heading = "§ 1"
    section = 1
    order = 0

    def flush() -> None:
        nonlocal buf, order
        if buf:
            order += 1
            u = _unit(doc_id, order, "\n".join(buf), path.name, heading)
            if u:
                units.append(u)
            buf = []

    for para in d.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if para.style.name.lower().startswith("heading"):
            flush()
            section += 1
            heading = f"§ {section}: {text[:40]}"
        buf.append(text)
        # Keep units bounded so a long document still yields precise locators.
        if sum(len(b) for b in buf) > 1800:
            flush()
    flush()

    for ti, table in enumerate(d.tables, start=1):
        rows = [" | ".join(c.text.strip() for c in r.cells) for r in table.rows]
        order += 1
        u = _unit(doc_id, order, "\n".join(rows), path.name, f"table {ti}")
        if u:
            units.append(u)

    return units, len(units), []


def _extract_pptx(path: Path, doc_id: str) -> tuple[list[Passage], int, list[int]]:
    from pptx import Presentation

    prs = Presentation(str(path))
    units: list[Passage] = []
    for sno, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text.strip())
            elif getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append("[notes] " + slide.notes_slide.notes_text_frame.text.strip())
        u = _unit(doc_id, sno, "\n".join(parts), path.name, f"slide {sno}")
        if u:
            units.append(u)
    return units, len(prs.slides), []


def _extract_plain(path: Path, doc_id: str) -> tuple[list[Passage], int, list[int]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    units = []
    for i, b in enumerate(blocks, start=1):
        u = _unit(doc_id, i, b, path.name, f"¶ {i}")
        if u:
            units.append(u)
    return units, len(blocks), []


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".txt": _extract_plain,
    ".md": _extract_plain,
}


# --------------------------------------------------------------------------- #

def extract_document(path: str | Path, doc_id: str | None = None) -> ExtractedDocument:
    """Extract one file. Failures are returned, not raised: one bad upload must
    not abort the organizer's whole batch."""
    path = Path(path)
    doc_id = doc_id or re.sub(r"\W+", "_", path.stem)[:32]
    suffix = path.suffix.lower()

    if suffix not in _EXTRACTORS:
        return ExtractedDocument(
            filename=path.name, path=str(path), units=[],
            error=f"unsupported file type {suffix!r} (supported: "
                  f"{', '.join(sorted(SUPPORTED_SUFFIXES))})",
        )
    try:
        units, page_count, ocr_pages = _EXTRACTORS[suffix](path, doc_id)
    except Exception as exc:
        return ExtractedDocument(
            filename=path.name, path=str(path), units=[],
            error=f"{type(exc).__name__}: {exc}",
        )

    for u in units:
        u.text = u.text.translate(_ARABIC_DIGITS)

    return ExtractedDocument(
        filename=path.name,
        path=str(path),
        units=units,
        page_count=page_count,
        ocr_pages=ocr_pages,
        chars=sum(len(u.text) for u in units),
    )


def extract_many(paths: list[str | Path]) -> list[ExtractedDocument]:
    return [extract_document(p) for p in paths]
