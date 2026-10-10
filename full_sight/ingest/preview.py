"""Local document previews. PDF is rendered directly; Office uses LibreOffice.

If Office conversion is unavailable, return extracted text with an explicit
layout limitation. Never upload meeting documents to a conversion service.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import pymupdf

_LOCK = threading.Lock()


def preview_pdf(doc) -> Path:
    source = Path(doc.path)
    if not source.is_file():
        raise RuntimeError("source file unavailable")
    if source.suffix.lower() == ".pdf":
        return source
    if source.suffix.lower() not in (".docx", ".pptx"):
        raise RuntimeError("This file has a text preview only.")
    binary = shutil.which("soffice")
    if not binary:
        raise RuntimeError("Install LibreOffice for layout-preserving Word and PowerPoint previews.")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    cache = source.parent / ".previews" / digest
    converted = cache / source.with_suffix(".pdf").name
    with _LOCK:
        if not converted.is_file():
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="fullsight-office-") as profile:
                result = subprocess.run(
                    [binary, f"-env:UserInstallation={Path(profile).as_uri()}", "--headless",
                     "--convert-to", "pdf", "--outdir", str(cache), str(source)],
                    capture_output=True, timeout=90, check=False,
                )
            if result.returncode or not converted.is_file():
                raise RuntimeError("Office preview conversion failed; download the source or read the extracted text.")
    return converted


def preview_info(doc) -> dict:
    try:
        with pymupdf.open(preview_pdf(doc)) as pdf:
            return {"mode": "pages", "pages": pdf.page_count,
                    "label": "Slide" if Path(doc.path).suffix.lower() == ".pptx" else "Page"}
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        return {"mode": "text", "pages": max(1, len(doc.units)), "warning": str(exc),
                "units": [{"text": p.text, "locator": p.locator} for p in doc.units]}


def preview_page(doc, page: int) -> bytes:
    with pymupdf.open(preview_pdf(doc)) as pdf:
        if not 1 <= page <= pdf.page_count:
            raise ValueError("page out of range")
        return pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).tobytes("png")
