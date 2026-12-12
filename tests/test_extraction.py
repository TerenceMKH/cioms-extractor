"""Comprehensive automated test suite for CIOMS Form I offline batch extraction."""

from __future__ import annotations

from pathlib import Path

from openpyxl import load_workbook
import pytest

from cioms_extractor.cli import run_cli
from cioms_extractor.excel_exporter import export_results_to_excel
from cioms_extractor.models import ExtractionStatus
from cioms_extractor.processor import collect_pdf_files, process_batch, process_single_pdf

from .generate_samples import (
    make_acroform_pdf,
    make_encrypted_pdf,
    make_linear_cioms_pdf,
    make_multipage_pdf,
    make_non_cioms_pdf,
    make_scanned_pdf,
    make_standard_pdf,
)


def test_standard_vector_followup_with_number(tmp_path: Path) -> None:
    pdf = make_standard_pdf(
        tmp_path / "case_01_followup.pdf",
        mfr_ctrl="US-PHARMA-2026-00142",
        date_received="15-Jan-2026",
        date_of_report="20-Jan-2026",
        initial_box="empty",
        followup_box="x",
        followup_num="2",
    )
    res = process_single_pdf(pdf)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.cioms_page == 1
    assert res.method == "Text"
    assert res.mfr_control_no == "US-PHARMA-2026-00142"
    assert res.date_received == "15-Jan-2026"
    assert res.date_of_report == "20-Jan-2026"
    assert res.report_type == "Follow-up 2"


def test_standard_vector_initial_filled_box(tmp_path: Path) -> None:
    pdf = make_standard_pdf(
        tmp_path / "case_02_initial.pdf",
        mfr_ctrl="EU-BIO-2026-00007",
        date_received="02-Feb-2026",
        date_of_report="04-Feb-2026",
        initial_box="fill",
        followup_box="empty",
        followup_num="",
    )
    res = process_single_pdf(pdf)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.mfr_control_no == "EU-BIO-2026-00007"
    assert res.date_received == "02-Feb-2026"
    assert res.date_of_report == "04-Feb-2026"
    assert res.report_type == "Initial"


def test_multipage_pdf_locates_cioms_on_page_2(tmp_path: Path) -> None:
    pdf = make_multipage_pdf(
        tmp_path / "case_03_multipage.pdf",
        mfr_ctrl="HK-CLIN-2026-551",
        date_received="10-Mar-2026",
        date_of_report="12-Mar-2026",
        initial_box="empty",
        followup_box="check",
        followup_num="#4",
    )
    res = process_single_pdf(pdf)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.cioms_page == 2
    assert res.mfr_control_no == "HK-CLIN-2026-551"
    assert res.date_received == "10-Mar-2026"
    assert res.date_of_report == "12-Mar-2026"
    assert res.report_type == "Follow-up 4"


def test_bracket_text_checkbox_and_parenthesized_followup(tmp_path: Path) -> None:
    pdf = make_standard_pdf(
        tmp_path / "case_04_brackets.pdf",
        mfr_ctrl="DE-VEEVA-2026-883",
        date_received="2026-04-01",
        date_of_report="2026-04-03",
        initial_box="empty",
        followup_box="x",
        followup_num="(12)",
        checkbox_mode="bracket_text",
    )
    res = process_single_pdf(pdf)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.mfr_control_no == "DE-VEEVA-2026-883"
    assert res.date_received == "2026-04-01"
    assert res.date_of_report == "2026-04-03"
    assert res.report_type == "Follow-up 12"


def test_followup_without_number(tmp_path: Path) -> None:
    pdf = make_standard_pdf(
        tmp_path / "case_05_followup_no_num.pdf",
        mfr_ctrl="UK-ARGUS-2026-119",
        date_received="19/05/2026",
        date_of_report="21/05/2026",
        initial_box="empty",
        followup_box="x",
        followup_num="",
        checkbox_mode="unicode",
    )
    res = process_single_pdf(pdf)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.report_type == "Follow-up"


def test_borderless_alt_labels_plain_text_report_type(tmp_path: Path) -> None:
    pdf = make_standard_pdf(
        tmp_path / "case_06_borderless.pdf",
        mfr_ctrl="FR-SPON-2026-042",
        date_received="08-Jun-2026",
        date_of_report="09-Jun-2026",
        initial_box="empty",
        followup_box="x",
        followup_num="5",
        checkbox_mode="plain_text",
        draw_borders=False,
        label_variant="alt_labels",
    )
    res = process_single_pdf(pdf)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.mfr_control_no == "FR-SPON-2026-042"
    assert res.date_received == "08-Jun-2026"
    assert res.date_of_report == "09-Jun-2026"
    assert res.report_type == "Follow-up 5"


def test_linear_key_value_cioms_layout(tmp_path: Path) -> None:
    pdf = make_linear_cioms_pdf(
        tmp_path / "case_07_linear.pdf",
        mfr_ctrl="US-LIN-2026-009",
        date_received="2026-02-14",
        date_of_report="2026-02-18",
        report_type="Follow-up 1",
    )
    res = process_single_pdf(pdf)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.mfr_control_no == "US-LIN-2026-009"
    assert res.date_received == "2026-02-14"
    assert res.date_of_report == "2026-02-18"
    assert res.report_type == "Follow-up 1"


def test_fillable_acroform_pdf(tmp_path: Path) -> None:
    pdf = make_acroform_pdf(
        tmp_path / "case_08_acroform.pdf",
        mfr_ctrl="JP-ACRO-2026-778",
        date_received="03-Mar-2026",
        date_of_report="05-Mar-2026",
        is_followup=True,
        followup_num="7",
    )
    res = process_single_pdf(pdf)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.method == "AcroForm"
    assert res.mfr_control_no == "JP-ACRO-2026-778"
    assert res.date_received == "03-Mar-2026"
    assert res.date_of_report == "05-Mar-2026"
    assert res.report_type == "Follow-up 7"


def test_scanned_image_only_pdf_uses_offline_ocr(tmp_path: Path) -> None:
    pdf = make_scanned_pdf(
        tmp_path / "case_09_scanned.pdf",
        mfr_ctrl="TW-SCAN-2026-305",
        date_received="14-Jul-2026",
        date_of_report="16-Jul-2026",
        initial_box="empty",
        followup_box="x",
        followup_num="3",
        dpi=200,
    )
    res = process_single_pdf(pdf, allow_ocr=True)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.method == "OCR"
    assert res.cioms_page == 1
    assert res.mfr_control_no == "TW-SCAN-2026-305"
    assert res.date_received == "14-Jul-2026"
    assert res.date_of_report == "16-Jul-2026"
    assert res.report_type == "Follow-up 3"


def test_rotated_scanned_pdf_auto_recovers(tmp_path: Path) -> None:
    pdf = make_scanned_pdf(
        tmp_path / "case_10_scanned_rotated90.pdf",
        rotate_image_deg=90,
        mfr_ctrl="SG-ROT-2026-901",
        date_received="22-Aug-2026",
        date_of_report="25-Aug-2026",
        initial_box="fill",
        followup_box="empty",
        followup_num="",
        dpi=200,
    )
    res = process_single_pdf(pdf, allow_ocr=True)
    assert res.status == ExtractionStatus.OK, res.reasons
    assert res.method == "OCR"
    assert res.mfr_control_no == "SG-ROT-2026-901"
    assert res.date_received == "22-Aug-2026"
    assert res.date_of_report == "25-Aug-2026"
    assert res.report_type == "Initial"


def test_special_cases_missing_fields_and_ambiguous_checkboxes(tmp_path: Path) -> None:
    # Missing 24c & unchecked report type -> Needs Review
    pdf_missing = make_standard_pdf(
        tmp_path / "case_11_missing.pdf",
        mfr_ctrl="US-MISS-2026-001",
        date_received="",
        date_of_report="11-Sep-2026",
        initial_box="empty",
        followup_box="empty",
        followup_num="",
    )
    res1 = process_single_pdf(pdf_missing)
    assert res1.status == ExtractionStatus.NEEDS_REVIEW
    assert res1.mfr_control_no == "US-MISS-2026-001"
    assert res1.date_received == ""
    assert res1.date_of_report == "11-Sep-2026"
    assert res1.report_type == ""
    assert any("24c" in r for r in res1.reasons)

    # Both checkboxes checked -> Needs Review
    pdf_both = make_standard_pdf(
        tmp_path / "case_12_both_checked.pdf",
        mfr_ctrl="US-BOTH-2026-002",
        date_received="01-Oct-2026",
        date_of_report="02-Oct-2026",
        initial_box="x",
        followup_box="x",
        followup_num="1",
    )
    res2 = process_single_pdf(pdf_both)
    assert res2.status == ExtractionStatus.NEEDS_REVIEW
    assert res2.report_type == ""


def test_unhandled_files_non_cioms_corrupt_encrypted_empty(tmp_path: Path) -> None:
    p_non = make_non_cioms_pdf(tmp_path / "not_cioms.pdf")
    p_corrupt = tmp_path / "corrupt.pdf"
    p_corrupt.write_bytes(b"%PDF-1.4\nnot valid pdf data")
    p_empty = tmp_path / "empty.pdf"
    p_empty.write_bytes(b"")
    p_enc = make_encrypted_pdf(tmp_path / "encrypted.pdf")

    r_non = process_single_pdf(p_non)
    assert r_non.status == ExtractionStatus.UNHANDLED
    assert "not found" in r_non.reason_text.lower()

    r_corrupt = process_single_pdf(p_corrupt)
    assert r_corrupt.status == ExtractionStatus.UNHANDLED
    assert "failed to open" in r_corrupt.reason_text.lower()

    r_empty = process_single_pdf(p_empty)
    assert r_empty.status == ExtractionStatus.UNHANDLED
    assert "empty" in r_empty.reason_text.lower()

    r_enc = process_single_pdf(p_enc)
    assert r_enc.status == ExtractionStatus.UNHANDLED
    assert "password" in r_enc.reason_text.lower()


def test_batch_excel_export_and_cli(tmp_path: Path) -> None:
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    make_standard_pdf(batch_dir / "a_ok.pdf", mfr_ctrl="OK-001", followup_box="x", followup_num="2")
    make_standard_pdf(batch_dir / "b_missing.pdf", mfr_ctrl="REV-002", date_received="", followup_box="empty")
    make_non_cioms_pdf(batch_dir / "c_invoice.pdf")

    out_xlsx = tmp_path / "out.xlsx"
    rc = run_cli(["--input", str(batch_dir), "--output", str(out_xlsx)])
    assert rc == 0
    assert out_xlsx.exists()

    wb = load_workbook(str(out_xlsx))
    assert wb.sheetnames == ["Extracted Data", "Needs Review & Unhandled"]

    ws1 = wb["Extracted Data"]
    # Header + 3 rows
    assert ws1.max_row == 4
    assert ws1.cell(2, 1).value == "a_ok.pdf"
    assert ws1.cell(2, 2).value == "OK-001"
    assert ws1.cell(2, 5).value == "Follow-up 2"
    assert ws1.cell(2, 8).value == "OK"

    # Sheet 2 should only list b_missing.pdf and c_invoice.pdf
    ws2 = wb["Needs Review & Unhandled"]
    assert ws2.max_row == 3
    names_s2 = [ws2.cell(r, 1).value for r in range(2, ws2.max_row + 1)]
    assert names_s2 == ["b_missing.pdf", "c_invoice.pdf"]
