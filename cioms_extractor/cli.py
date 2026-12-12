"""Command-line interface for headless batch extraction of CIOMS Form I PDFs."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

from .excel_exporter import export_results_to_excel
from .models import ExtractionResult, ExtractionStatus
from .processor import collect_pdf_files, process_batch


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cioms-extractor",
        description="Offline batch extractor for CIOMS Form I PDFs (24b, 24c, Date of Report, 25a Report Type).",
    )
    parser.add_argument(
        "-i",
        "--input",
        nargs="+",
        required=True,
        help="One or more PDF files or folders containing PDF files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="",
        help="Output Excel (.xlsx) path. Defaults to CIOMS_Extracted_<timestamp>.xlsx.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not scan subfolders when input contains directories.",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable offline OCR fallback for scanned PDFs.",
    )
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    pdfs = collect_pdf_files(args.input, recursive=not args.no_recursive)
    if not pdfs:
        print("No PDF files found in the specified input path(s).", file=sys.stderr)
        return 1

    out_path = (
        Path(args.output)
        if args.output
        else Path(f"CIOMS_Extracted_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
    )
    if out_path.suffix.lower() != ".xlsx":
        out_path = out_path.with_suffix(".xlsx")

    def _on_progress(idx: int, total: int, fname: str, res: ExtractionResult) -> None:
        print(
            f"[{idx}/{total}] {fname} -> {res.status.value} "
            f"| 24b={res.mfr_control_no!r} | 24c={res.date_received!r} "
            f"| Date={res.date_of_report!r} | Type={res.report_type!r}"
            + (f" | Notes: {res.reason_text}" if res.reason_text else "")
        )

    results = process_batch(pdfs, allow_ocr=not args.no_ocr, progress_callback=_on_progress)
    saved = export_results_to_excel(results, out_path)

    ok = sum(1 for r in results if r.status == ExtractionStatus.OK)
    rev = sum(1 for r in results if r.status == ExtractionStatus.NEEDS_REVIEW)
    fail = sum(1 for r in results if r.status == ExtractionStatus.UNHANDLED)
    print(f"\nSaved Excel report to: {saved.resolve()}")
    print(f"Summary: Total={len(results)}, OK={ok}, Needs Review={rev}, Unhandled={fail}")
    return 0
