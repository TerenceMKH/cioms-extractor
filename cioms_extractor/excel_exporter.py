"""Excel (.xlsx) exporter for CIOMS Form I batch extraction results."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .models import ExtractionResult, ExtractionStatus

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Calibri", size=10, color="1F2937")
BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="1F2937")

STATUS_FILLS = {
    ExtractionStatus.OK: PatternFill(start_color="E6F4EA", end_color="E6F4EA", fill_type="solid"),
    ExtractionStatus.NEEDS_REVIEW: PatternFill(start_color="FEF7E0", end_color="FEF7E0", fill_type="solid"),
    ExtractionStatus.UNHANDLED: PatternFill(start_color="FCE8E6", end_color="FCE8E6", fill_type="solid"),
}
STATUS_FONTS = {
    ExtractionStatus.OK: Font(name="Calibri", size=10, bold=True, color="137333"),
    ExtractionStatus.NEEDS_REVIEW: Font(name="Calibri", size=10, bold=True, color="B06000"),
    ExtractionStatus.UNHANDLED: Font(name="Calibri", size=10, bold=True, color="C5221F"),
}

ZEBRA_FILL = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
THIN_SIDE = Side(border_style="thin", color="D1D5DB")
CELL_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)


def _style_header(ws, headers: list[str]) -> None:
    ws.append(headers)
    ws.row_dimensions[1].height = 26
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        cell.border = CELL_BORDER
    ws.freeze_panes = "A2"


def _autofit_columns(ws, min_width: int = 12, max_width: int = 52) -> None:
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        longest = min_width
        for cell in col:
            val = "" if cell.value is None else str(cell.value)
            # Handle multi-line values
            line_len = max((len(line) for line in val.splitlines()), default=0)
            if line_len + 3 > longest:
                longest = line_len + 3
        ws.column_dimensions[col_letter].width = min(max_width, longest)


def export_results_to_excel(results: list[ExtractionResult], output_path: str | Path) -> Path:
    """Write extraction results to a formatted two-sheet Excel workbook.

    Sheet 1 ('Extracted Data'):
        File Name + the 4 target CIOMS fields + Page + Method + Status + Notes.
    Sheet 2 ('Needs Review & Unhandled'):
        Filtered exception list of all files requiring review or that could not be handled,
        including exact reasons and full file path.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()

    # --- Sheet 1: Extracted Data ---
    ws1 = wb.active
    ws1.title = "Extracted Data"
    headers_1 = [
        "File Name",
        "24b. MFR Control No.",
        "24c. Date Received by Manufacturer",
        "Date of This Report",
        "25a. Report Type",
        "CIOMS Page",
        "Method",
        "Status",
        "Notes",
    ]
    _style_header(ws1, headers_1)

    for row_idx, res in enumerate(results, start=2):
        row_values = [
            res.file_name,
            res.mfr_control_no,
            res.date_received,
            res.date_of_report,
            res.report_type,
            res.cioms_page if res.cioms_page is not None else "",
            res.method,
            res.status.value,
            res.reason_text,
        ]
        ws1.append(row_values)
        ws1.row_dimensions[row_idx].height = 20

        is_even = (row_idx % 2) == 0
        for col_idx in range(1, len(headers_1) + 1):
            cell = ws1.cell(row=row_idx, column=col_idx)
            cell.font = BODY_FONT
            cell.border = CELL_BORDER
            cell.alignment = Alignment(
                horizontal="center" if col_idx in (6, 7, 8) else "left",
                vertical="center",
                wrap_text=(col_idx == 9),
            )
            # Keep extracted string fields explicitly as text so Excel never strips leading zeros
            # or misparses ambiguous DD/MM vs MM/DD dates.
            if col_idx in (2, 3, 4, 5):
                cell.number_format = "@"

            if col_idx == 8:
                cell.fill = STATUS_FILLS[res.status]
                cell.font = STATUS_FONTS[res.status]
            elif res.status == ExtractionStatus.UNHANDLED:
                cell.fill = PatternFill(start_color="FFF5F5", end_color="FFF5F5", fill_type="solid")
            elif res.status == ExtractionStatus.NEEDS_REVIEW:
                cell.fill = PatternFill(start_color="FFFBEB", end_color="FFFBEB", fill_type="solid")
            elif not is_even:
                cell.fill = ZEBRA_FILL

    if results:
        ws1.auto_filter.ref = f"A1:{get_column_letter(len(headers_1))}{len(results) + 1}"
    _autofit_columns(ws1)

    # --- Sheet 2: Needs Review & Unhandled ---
    ws2 = wb.create_sheet(title="Needs Review & Unhandled")
    headers_2 = [
        "File Name",
        "Status",
        "Reason",
        "CIOMS Page",
        "24b. MFR Control No.",
        "24c. Date Received by Manufacturer",
        "Date of This Report",
        "25a. Report Type",
        "Full File Path",
    ]
    _style_header(ws2, headers_2)

    exceptions = [r for r in results if r.status != ExtractionStatus.OK]
    if not exceptions:
        ws2.append(["All files processed successfully with no exceptions."])
        ws2.cell(row=2, column=1).font = Font(name="Calibri", size=10, italic=True, color="137333")
    else:
        for row_idx, res in enumerate(exceptions, start=2):
            ws2.append(
                [
                    res.file_name,
                    res.status.value,
                    res.reason_text or "Incomplete extraction",
                    res.cioms_page if res.cioms_page is not None else "",
                    res.mfr_control_no,
                    res.date_received,
                    res.date_of_report,
                    res.report_type,
                    res.file_path,
                ]
            )
            ws2.row_dimensions[row_idx].height = 20
            for col_idx in range(1, len(headers_2) + 1):
                cell = ws2.cell(row=row_idx, column=col_idx)
                cell.font = BODY_FONT
                cell.border = CELL_BORDER
                cell.alignment = Alignment(
                    horizontal="center" if col_idx in (2, 4) else "left",
                    vertical="center",
                    wrap_text=(col_idx in (3, 9)),
                )
                if col_idx in (5, 6, 7, 8):
                    cell.number_format = "@"
                if col_idx == 2:
                    cell.fill = STATUS_FILLS[res.status]
                    cell.font = STATUS_FONTS[res.status]
        ws2.auto_filter.ref = f"A1:{get_column_letter(len(headers_2))}{len(exceptions) + 1}"

    _autofit_columns(ws2)
    wb.save(str(out))
    return out
