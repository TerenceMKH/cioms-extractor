"""Batch PDF processor with robust exception and edge-case handling."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterable, Optional

import pymupdf

from .field_extractor import extract_cioms_fields
from .models import ExtractionResult, ExtractionStatus
from .ocr_engine import OfflineOCREngine, get_ocr_engine
from .page_detector import detect_cioms_page

ProgressCallback = Callable[[int, int, str, ExtractionResult], None]


def collect_pdf_files(paths: Iterable[str | Path], recursive: bool = True) -> list[Path]:
    """Expand a mix of PDF file paths and folders into a deduplicated, sorted list of PDF paths."""
    collected: list[Path] = []
    seen: set[str] = set()

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            # Preserve missing path so caller can report it as unhandled if passed directly
            norm = str(p)
            if norm not in seen:
                seen.add(norm)
                collected.append(p)
            continue

        if p.is_file():
            if p.suffix.lower() == ".pdf":
                key = str(p.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    collected.append(p)
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.glob("*")
            for child in sorted(iterator):
                if child.is_file() and child.suffix.lower() == ".pdf":
                    key = str(child.resolve()).lower()
                    if key not in seen:
                        seen.add(key)
                        collected.append(child)

    return collected


def process_single_pdf(
    pdf_path: str | Path,
    ocr_engine: Optional[OfflineOCREngine] = None,
    allow_ocr: bool = True,
) -> ExtractionResult:
    """Process a single PDF file safely, catching all file/encryption/corruption errors."""
    p = Path(pdf_path)
    file_name = p.name
    file_path = str(p)

    if not p.exists() or not p.is_file():
        return ExtractionResult(
            file_name=file_name,
            file_path=file_path,
            status=ExtractionStatus.UNHANDLED,
            reasons=["File does not exist"],
        )

    if os.path.getsize(p) == 0:
        return ExtractionResult(
            file_name=file_name,
            file_path=file_path,
            status=ExtractionStatus.UNHANDLED,
            reasons=["Empty PDF file (0 bytes)"],
        )

    doc: Optional[pymupdf.Document] = None
    try:
        doc = pymupdf.open(str(p))
    except Exception as exc:
        return ExtractionResult(
            file_name=file_name,
            file_path=file_path,
            status=ExtractionStatus.UNHANDLED,
            reasons=[f"Failed to open PDF (corrupted or invalid): {exc}"],
        )

    try:
        if doc.needs_pass:
            # Try empty password (some PDFs have owner-only permissions lock)
            if not doc.authenticate(""):
                return ExtractionResult(
                    file_name=file_name,
                    file_path=file_path,
                    status=ExtractionStatus.UNHANDLED,
                    reasons=["Password-protected / encrypted PDF"],
                )

        if len(doc) == 0:
            return ExtractionResult(
                file_name=file_name,
                file_path=file_path,
                status=ExtractionStatus.UNHANDLED,
                reasons=["PDF contains 0 pages"],
            )

        engine = ocr_engine if (ocr_engine is not None or not allow_ocr) else get_ocr_engine()
        detection = detect_cioms_page(doc, ocr_engine=engine, allow_ocr=allow_ocr)

        if detection.page_index is None:
            return ExtractionResult(
                file_name=file_name,
                file_path=file_path,
                status=ExtractionStatus.UNHANDLED,
                reasons=[detection.reason or "CIOMS Form I page not found"],
            )

        page = doc[detection.page_index]
        return extract_cioms_fields(
            page=page,
            detection=detection,
            file_name=file_name,
            file_path=file_path,
            ocr_engine=engine if allow_ocr else None,
        )
    except Exception as exc:
        return ExtractionResult(
            file_name=file_name,
            file_path=file_path,
            status=ExtractionStatus.UNHANDLED,
            reasons=[f"Unexpected processing error: {exc}"],
        )
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def process_batch(
    pdf_paths: list[Path],
    allow_ocr: bool = True,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> list[ExtractionResult]:
    """Process a batch of PDFs sequentially with progress reporting and cancellation support."""
    results: list[ExtractionResult] = []
    total = len(pdf_paths)
    engine = get_ocr_engine() if allow_ocr else None

    for idx, path in enumerate(pdf_paths, start=1):
        if cancel_check is not None and cancel_check():
            break
        res = process_single_pdf(path, ocr_engine=engine, allow_ocr=allow_ocr)
        results.append(res)
        if progress_callback is not None:
            progress_callback(idx, total, path.name, res)

    return results
