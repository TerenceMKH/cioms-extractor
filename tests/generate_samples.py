"""Synthetic CIOMS Form I PDF generator for testing diverse real-world layouts and edge cases."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pymupdf
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def _draw_checkbox(c: canvas.Canvas, x: float, y: float, size: float = 8.0, style: str = "empty") -> None:
    """Draw a vector checkbox at (x, y) bottom-left in ReportLab coordinates."""
    c.saveState()
    c.setLineWidth(0.8)
    c.rect(x, y, size, size, stroke=1, fill=0)
    if style == "x":
        c.setLineWidth(1.2)
        c.line(x + 1.2, y + 1.2, x + size - 1.2, y + size - 1.2)
        c.line(x + 1.2, y + size - 1.2, x + size - 1.2, y + 1.2)
    elif style == "check":
        c.setLineWidth(1.3)
        c.line(x + 1.5, y + size * 0.45, x + size * 0.42, y + 1.5)
        c.line(x + size * 0.42, y + 1.5, x + size - 1.2, y + size - 1.5)
    elif style == "fill":
        c.setFillColorRGB(0.05, 0.05, 0.05)
        c.rect(x + 1.2, y + 1.2, size - 2.4, size - 2.4, stroke=0, fill=1)
    c.restoreState()


def draw_standard_cioms_page(
    c: canvas.Canvas,
    mfr_ctrl: str = "US-PHARMA-2026-00142",
    date_received: str = "15-Jan-2026",
    date_of_report: str = "20-Jan-2026",
    initial_box: str = "empty",
    followup_box: str = "x",
    followup_num: str = "2",
    checkbox_mode: str = "vector",  # "vector", "bracket_text", "unicode", "plain_text"
    draw_borders: bool = True,
    label_variant: str = "standard",  # "standard", "alt_labels"
) -> None:
    """Draw a realistic CIOMS Form I page matching https://cioms.ch/wp-content/uploads/2017/05/cioms-form1.pdf."""
    w, h = A4  # 595.27 x 841.89

    # Top title
    c.setFont("Helvetica-Bold", 11)
    c.drawRightString(w - 40, h - 50, "CIOMS FORM")
    c.setFont("Helvetica-Bold", 11)
    c.drawString(85, h - 105, "SUSPECT ADVERSE REACTION REPORT")
    if draw_borders:
        c.rect(60, h - 130, 480, 65)

    # Section I-III summary blocks
    c.setFont("Helvetica-Bold", 9)
    c.drawCentredString(w / 2, h - 150, "I. REACTION INFORMATION")
    if draw_borders:
        c.rect(60, h - 320, 480, 160)
    c.setFont("Helvetica", 7.5)
    c.drawString(65, h - 172, "1. PATIENT INITIALS")
    c.drawString(160, h - 172, "1a. COUNTRY")
    c.drawString(240, h - 172, "2. DATE OF BIRTH")
    c.drawString(65, h - 220, "7 + 13 DESCRIBE REACTION(S) (including relevant tests/lab data)")
    c.drawString(70, h - 240, "Patient experienced mild rash and fever two days after administration.")

    c.setFont("Helvetica-Bold", 9)
    c.drawCentredString(w / 2, h - 340, "II. SUSPECT DRUG(S) INFORMATION")
    if draw_borders:
        c.rect(60, h - 460, 480, 110)
    c.setFont("Helvetica", 7.5)
    c.drawString(65, h - 365, "14. SUSPECT DRUG(S) (include generic name)")
    c.drawString(70, h - 380, "EXAMPLEDRUG 50MG TABLET")

    c.setFont("Helvetica-Bold", 9)
    c.drawCentredString(w / 2, h - 480, "III. CONCOMITANT DRUG(S) AND HISTORY")
    if draw_borders:
        c.rect(60, h - 575, 480, 85)
    c.setFont("Helvetica", 7.5)
    c.drawString(65, h - 500, "22. CONCOMITANT DRUG(S) AND DATES OF ADMINISTRATION")
    c.drawString(65, h - 540, "23. OTHER RELEVANT HISTORY")

    # Section IV: MANUFACTURER INFORMATION (Exact CIOMS Form I grid layout)
    c.setFont("Helvetica-Bold", 9)
    c.drawCentredString(w / 2, h - 598, "IV. MANUFACTURER INFORMATION")

    # Outer Section IV box: y from 75 to 235 (height 160), x from 60 to 540
    # Left half: x 60..320 (width 260), split into Col 1 (60..190) and Col 2 (190..320)
    # Right half (Reporter): x 320..540
    x_left, x_mid, x_div, x_right = 60, 190, 320, 540
    y_top = 235
    y_r1 = 185  # bottom of 24a
    y_r2 = 150  # bottom of 24b
    y_r3 = 110  # bottom of 24c / 24d
    y_bot = 70  # bottom of Date of this report / 25a

    if draw_borders:
        c.setLineWidth(0.75)
        c.rect(x_left, y_bot, x_right - x_left, y_top - y_bot)
        c.line(x_div, y_bot, x_div, y_top)  # vertical divider between left half & reporter
        c.line(x_left, y_r1, x_div, y_r1)
        c.line(x_left, y_r2, x_div, y_r2)
        c.line(x_left, y_r3, x_div, y_r3)
        c.line(x_mid, y_bot, x_mid, y_r1)  # vertical split between Col 1 & Col 2 below 24a

    # Right half reporter text (to ensure no cross-column bleed!)
    c.setFont("Helvetica", 7.5)
    c.drawString(x_div + 8, y_top - 14, "26-26a. NAME AND ADDRESS OF REPORTER")
    c.drawString(x_div + 8, y_top - 30, "Dr. Jane Smith, MD")
    c.drawString(x_div + 8, y_top - 44, "General Hospital, New York, NY 10001")
    c.drawString(x_div + 8, y_r3 - 14, "Phone: 555-0199")

    # 24a
    c.setFont("Helvetica", 7.5)
    c.drawString(x_left + 5, y_top - 12, "24a. NAME AND ADDRESS OF MANUFACTURER")
    c.setFont("Helvetica", 8.5)
    c.drawString(x_left + 8, y_top - 28, "ACME Pharmaceuticals Ltd.")
    c.drawString(x_left + 8, y_top - 40, "100 Clinical Way, Boston, MA")

    # 24b
    c.setFont("Helvetica", 7.5)
    lbl_24b = "24b. MANUFACTURER CONTROL NO." if label_variant == "alt_labels" else "24b. MFR CONTROL NO."
    c.drawString(x_mid + 4, y_r1 - 11, lbl_24b)
    if mfr_ctrl:
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(x_mid + 6, y_r1 - 26, mfr_ctrl)

    # 24c
    c.setFont("Helvetica", 7.2)
    c.drawString(x_left + 5, y_r2 - 11, "24c. DATE RECEIVED")
    c.drawString(x_left + 20, y_r2 - 20, "BY MANUFACTURER")
    if date_received:
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(x_left + 12, y_r2 - 33, date_received)

    # 24d
    c.setFont("Helvetica", 7.2)
    c.drawString(x_mid + 4, y_r2 - 11, "24d. REPORT SOURCE")
    c.drawString(x_mid + 12, y_r2 - 22, "STUDY    LITERATURE")
    c.drawString(x_mid + 12, y_r2 - 33, "HEALTH PROFESSIONAL")

    # DATE OF THIS REPORT
    c.setFont("Helvetica", 7.5)
    lbl_dor = "DATE OF REPORT" if label_variant == "alt_labels" else "DATE OF THIS REPORT"
    c.drawString(x_left + 5, y_r3 - 12, lbl_dor)
    if date_of_report:
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(x_left + 12, y_r3 - 28, date_of_report)

    # 25a. REPORT TYPE
    c.setFont("Helvetica", 7.5)
    c.drawString(x_mid + 4, y_r3 - 12, "25a. REPORT TYPE")

    if checkbox_mode == "vector":
        _draw_checkbox(c, x_mid + 7, y_r3 - 29, size=8.0, style=initial_box)
        c.setFont("Helvetica", 7.5)
        c.drawString(x_mid + 18, y_r3 - 28, "INITIAL")
        _draw_checkbox(c, x_mid + 58, y_r3 - 29, size=8.0, style=followup_box)
        fu_label = f"FOLLOWUP {followup_num}".strip() if followup_num else "FOLLOWUP"
        c.drawString(x_mid + 69, y_r3 - 28, fu_label)
    elif checkbox_mode == "bracket_text":
        c.setFont("Helvetica", 7.5)
        i_mark = "[X]" if initial_box != "empty" else "[ ]"
        f_mark = "[X]" if followup_box != "empty" else "[ ]"
        fu_label = f"FOLLOW-UP {followup_num}".strip() if followup_num else "FOLLOW-UP"
        c.drawString(x_mid + 5, y_r3 - 28, f"{i_mark} INITIAL   {f_mark} {fu_label}")
    elif checkbox_mode == "unicode":
        # ReportLab Helvetica lacks ☐/☑ so use X / blank or DejaVu? Use plain X markers cleanly
        c.setFont("Helvetica-Bold", 8)
        if initial_box != "empty":
            c.drawString(x_mid + 6, y_r3 - 28, "X")
        if followup_box != "empty":
            c.drawString(x_mid + 58, y_r3 - 28, "X")
        c.setFont("Helvetica", 7.5)
        c.drawString(x_mid + 16, y_r3 - 28, "INITIAL")
        fu_label = f"FOLLOWUP {followup_num}".strip() if followup_num else "FOLLOWUP"
        c.drawString(x_mid + 68, y_r3 - 28, fu_label)
    elif checkbox_mode == "plain_text":
        c.setFont("Helvetica-Bold", 8.5)
        if initial_box != "empty":
            c.drawString(x_mid + 10, y_r3 - 28, "Initial")
        elif followup_box != "empty":
            fu_label = f"Follow-up {followup_num}".strip() if followup_num else "Follow-up"
            c.drawString(x_mid + 10, y_r3 - 28, fu_label)


def make_standard_pdf(out_path: Path, **kwargs) -> Path:
    c = canvas.Canvas(str(out_path), pagesize=A4)
    draw_standard_cioms_page(c, **kwargs)
    c.showPage()
    c.save()
    return out_path


def make_multipage_pdf(out_path: Path, **kwargs) -> Path:
    """Create a 4-page PDF: Cover letter (p1), CIOMS Form I (p2), Narrative Continued (p3), Lab (p4)."""
    c = canvas.Canvas(str(out_path), pagesize=A4)
    w, h = A4

    # Page 1: Cover letter
    c.setFont("Helvetica-Bold", 14)
    c.drawString(70, h - 100, "SAFETY REPORT TRANSMITTAL COVER LETTER")
    c.setFont("Helvetica", 10)
    c.drawString(70, h - 140, "Dear Investigator,")
    c.drawString(70, h - 165, "Please find attached the CIOMS Form for SUSAR notification.")
    c.drawString(70, h - 190, "Date sent: 25-Feb-2026")
    c.showPage()

    # Page 2: CIOMS Form I
    draw_standard_cioms_page(c, **kwargs)
    c.showPage()

    # Page 3: CIOMS Narrative Continuation Page
    c.setFont("Helvetica-Bold", 11)
    c.drawRightString(w - 40, h - 50, "CIOMS FORM (CONTINUED)")
    c.setFont("Helvetica-Bold", 9)
    c.drawString(65, h - 100, "7 + 13 DESCRIBE REACTION(S) - ADDITIONAL INFORMATION")
    c.setFont("Helvetica", 9)
    c.drawString(65, h - 130, "Follow-up narrative details: patient recovered completely without sequelae.")
    c.showPage()

    # Page 4: Lab attachment
    c.setFont("Helvetica-Bold", 12)
    c.drawString(70, h - 100, "LABORATORY RESULTS ATTACHMENT")
    c.setFont("Helvetica", 9)
    c.drawString(70, h - 130, "ALT: 32 U/L | AST: 28 U/L | WBC: 6.4 x10^9/L")
    c.showPage()

    c.save()
    return out_path


def make_linear_cioms_pdf(
    out_path: Path,
    mfr_ctrl: str = "US-LIN-2026-009",
    date_received: str = "2026-02-14",
    date_of_report: str = "2026-02-18",
    report_type: str = "Follow-up 1",
) -> Path:
    """Create a vertical key-value style CIOMS export (no 2-column table)."""
    c = canvas.Canvas(str(out_path), pagesize=A4)
    w, h = A4
    c.setFont("Helvetica-Bold", 12)
    c.drawString(60, h - 60, "CIOMS FORM - SUSPECT ADVERSE REACTION REPORT")
    c.setFont("Helvetica-Bold", 10)
    c.drawString(60, h - 120, "IV. MANUFACTURER INFORMATION")
    c.setFont("Helvetica", 10)
    c.drawString(60, h - 150, "24a. NAME AND ADDRESS OF MANUFACTURER: Global BioPharma Inc.")
    c.drawString(60, h - 180, f"24b. MFR CONTROL NO.: {mfr_ctrl}")
    c.drawString(60, h - 210, f"24c. DATE RECEIVED BY MANUFACTURER: {date_received}")
    c.drawString(60, h - 240, "24d. REPORT SOURCE: Study")
    c.drawString(60, h - 270, f"DATE OF THIS REPORT: {date_of_report}")
    c.drawString(60, h - 300, f"25a. REPORT TYPE: {report_type}")
    c.showPage()
    c.save()
    return out_path


def make_acroform_pdf(
    out_path: Path,
    mfr_ctrl: str = "JP-ACRO-2026-778",
    date_received: str = "03-Mar-2026",
    date_of_report: str = "05-Mar-2026",
    is_followup: bool = True,
    followup_num: str = "7",
) -> Path:
    """Create a fillable PDF with AcroForm text fields and checkboxes over a blank CIOMS Form I."""
    base_pdf = out_path.with_suffix(".base.pdf")
    make_standard_pdf(
        base_pdf,
        mfr_ctrl="",
        date_received="",
        date_of_report="",
        initial_box="empty",
        followup_box="empty",
        followup_num="",
        checkbox_mode="vector",
    )
    doc = pymupdf.open(str(base_pdf))
    page = doc[0]
    h = page.rect.height  # Convert ReportLab bottom-up y to PyMuPDF top-down y

    def add_text_widget(name: str, rect: pymupdf.Rect, value: str) -> None:
        w = pymupdf.Widget()
        w.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        w.field_name = name
        w.rect = rect
        w.field_value = value
        w.text_fontsize = 9
        page.add_widget(w)

    def add_checkbox_widget(name: str, rect: pymupdf.Rect, checked: bool) -> None:
        w = pymupdf.Widget()
        w.field_type = pymupdf.PDF_WIDGET_TYPE_CHECKBOX
        w.field_name = name
        w.rect = rect
        w.field_value = checked
        page.add_widget(w)

    # 24b box in ReportLab: x 190..320, y 150..185 -> PyMuPDF y: h-185 .. h-150
    add_text_widget("f_24b", pymupdf.Rect(195, h - 172, 315, h - 154), mfr_ctrl)
    # 24c box: x 60..190, y 110..150 -> PyMuPDF y: h-150 .. h-110
    add_text_widget("f_24c", pymupdf.Rect(68, h - 128, 182, h - 113), date_received)
    # Date of report: x 60..190, y 70..110 -> PyMuPDF y: h-110 .. h-70
    add_text_widget("f_dor", pymupdf.Rect(68, h - 94, 182, h - 75), date_of_report)
    # 25a checkboxes: Initial at (197, y_r3-29=81) -> PyMuPDF y: h-89..h-81
    add_checkbox_widget("cb_initial", pymupdf.Rect(197, h - 89, 205, h - 81), not is_followup)
    add_checkbox_widget("cb_followup", pymupdf.Rect(248, h - 89, 256, h - 81), is_followup)
    if is_followup and followup_num:
        add_text_widget("f_fu_num", pymupdf.Rect(298, h - 91, 318, h - 78), followup_num)

    doc.save(str(out_path))
    doc.close()
    base_pdf.unlink(missing_ok=True)
    return out_path


def make_scanned_pdf(
    out_path: Path,
    rotate_image_deg: int = 0,
    dpi: int = 200,
    **kwargs,
) -> Path:
    """Create a 100% rasterized (image-only, zero text layer) scanned CIOMS Form I PDF."""
    temp_pdf = out_path.with_suffix(".vec.pdf")
    make_standard_pdf(temp_pdf, **kwargs)

    src = pymupdf.open(str(temp_pdf))
    pix = src[0].get_pixmap(dpi=dpi, alpha=False)
    src.close()
    temp_pdf.unlink(missing_ok=True)

    # Optionally rotate raster pixels (simulating a sideways/upside-down physical scan)
    import cv2
    import numpy as np

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    if rotate_image_deg == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotate_image_deg == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif rotate_image_deg == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    ok, png_buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok

    out_doc = pymupdf.open()
    pw = 595.27 if rotate_image_deg in (0, 180) else 841.89
    ph = 841.89 if rotate_image_deg in (0, 180) else 595.27
    page = out_doc.new_page(width=pw, height=ph)
    page.insert_image(page.rect, stream=png_buf.tobytes())
    out_doc.save(str(out_path))
    out_doc.close()
    return out_path


def make_non_cioms_pdf(out_path: Path) -> Path:
    c = canvas.Canvas(str(out_path), pagesize=A4)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(70, 760, "INVOICE #2026-9981")
    c.setFont("Helvetica", 10)
    c.drawString(70, 720, "Item: Laboratory Equipment Maintenance")
    c.drawString(70, 700, "Total Amount Due: $1,250.00")
    c.showPage()
    c.save()
    return out_path


def make_encrypted_pdf(out_path: Path, password: str = "secret123") -> Path:
    temp_pdf = out_path.with_suffix(".plain.pdf")
    make_standard_pdf(temp_pdf)
    doc = pymupdf.open(str(temp_pdf))
    doc.save(
        str(out_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw=password,
        owner_pw=password,
    )
    doc.close()
    temp_pdf.unlink(missing_ok=True)
    return out_path
