"""Multi-strategy detector for CIOMS Form I field 25a. REPORT TYPE (Initial / Follow-up + number)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pymupdf

from .models import BBox, TextToken
from .ocr_engine import OfflineOCREngine

# Unicode / Wingdings / ZapfDingbats glyphs representing checked vs unchecked boxes
CHECKED_CHARS = set("☑☒✓✔✅■●▪◼◾✖✗✘✕")
UNCHECKED_CHARS = set("☐□▢◯○◻◽▫")
# Wingdings / Webdings / ZapfDingbats private-use or ASCII-mapped checked characters
DINGBAT_CHECKED = {
    "\uf0fe",  # Wingdings ballot box with check
    "\uf0fd",  # Wingdings ballot box with X
    "\uf0fc",  # Wingdings checkmark
    "\uf0fb",  # Wingdings cross
    "\uf078",  # Wingdings x-box
    "\uf052",  # Wingdings 2 check
    "\uf053",  # Wingdings 2 X
    "\uf054",  # Wingdings 2 boxed check
    "\uf055",  # Wingdings 2 boxed X
    "\uf06e",  # Wingdings filled square
    "þ",       # Latin-1 0xFE in Wingdings
    "ý",       # Latin-1 0xFD in Wingdings
    "ü",       # Latin-1 0xFC in Wingdings
    "4",       # ZapfDingbats checkmark
    "5",       # ZapfDingbats heavy checkmark
    "6",       # ZapfDingbats X
    "7",       # ZapfDingbats X
    "8",       # ZapfDingbats heavy X
    "n",       # Wingdings solid square
}
DINGBAT_UNCHECKED = {
    "\uf0a8",  # Wingdings empty square
    "\uf06f",  # Wingdings hollow box
    "\uf0a3",  # Wingdings empty box
    "¨",       # Latin-1 0xA8 in Wingdings
    "o",       # Wingdings hollow square
    "p",       # Wingdings hollow square
    "q",       # Wingdings hollow square
}


@dataclass
class ReportTypeDetection:
    value: str = ""  # e.g., "Initial", "Follow-up", "Follow-up 2"
    confidence: float = 0.0
    detail: str = ""
    needs_review: bool = False


def _is_dingbat_font(font_name: str) -> bool:
    fn = (font_name or "").lower()
    return any(k in fn for k in ("wingding", "webding", "dingbat", "symbol", "marlett"))


def _is_checked_token(tok: TextToken) -> bool:
    t = tok.text.strip()
    if not t:
        return False
    if any(ch in CHECKED_CHARS for ch in t):
        return True
    if _is_dingbat_font(tok.font_name) and any(ch in DINGBAT_CHECKED for ch in t):
        return True
    if re.fullmatch(r"[\[\(]?[xX✓✔vV][\]\)]?", t):
        return True
    return False


def _is_unchecked_token(tok: TextToken) -> bool:
    t = tok.text.strip()
    if not t:
        return False
    if all(ch in UNCHECKED_CHARS or ch.isspace() for ch in t):
        return True
    if _is_dingbat_font(tok.font_name) and all(ch in DINGBAT_UNCHECKED or ch.isspace() for ch in t):
        return True
    if re.fullmatch(r"[\[\(]\s*[\]\)]", t):
        return True
    return False


def _normalize_followup_number(raw_num: str) -> Optional[str]:
    m = re.search(r"\d{1,3}", raw_num or "")
    if not m:
        return None
    val = int(m.group(0))
    if val <= 0:
        return None
    return str(val)


def _extract_followup_number(
    cell_tokens: list[TextToken],
    followup_tok: Optional[TextToken],
    page: pymupdf.Page,
    cell_bbox: BBox,
    ocr_engine: Optional[OfflineOCREngine] = None,
) -> Optional[str]:
    """Find a follow-up number near FOLLOWUP (e.g., 'FOLLOWUP 2', 'FOLLOW-UP #3', '(1)', 'No. 4')."""
    # 1. Check inline on the same token or concatenated line text after FOLLOWUP
    # Build sorted lines inside the cell, excluding the "25a. REPORT TYPE" header tokens
    filtered = [
        t for t in cell_tokens
        if not re.search(r"\b25\s*\.?\s*a\b", t.text, re.IGNORECASE)
        and "REPORT TYPE" not in t.text.upper()
        and "REPORTTYPE" not in t.text.upper().replace(" ", "")
    ]

    # Check inline regex on each token first (e.g., "FOLLOWUP 2", "FOLLOW-UP (3)", "FU#2")
    inline_patterns = [
        r"FOLLOW[\s\-_]*UP\s*(?:NO\.?|NUM\.?|NUMBER|#|:|-|\()?\s*(\d{1,3})\b",
        r"\bF/?U\s*(?:NO\.?|#|:|-|\()?\s*(\d{1,3})\b",
    ]
    for tok in filtered:
        for pat in inline_patterns:
            m = re.search(pat, tok.text, re.IGNORECASE)
            if m:
                num = _normalize_followup_number(m.group(1))
                if num:
                    return num

    # 2. Check spatial neighbors to the right of or right below the FOLLOWUP token
    if followup_tok is not None:
        h = max(followup_tok.height, 8.0)
        candidates: list[tuple[float, str]] = []
        for tok in filtered:
            if tok is followup_tok:
                continue
            txt = tok.text.strip()
            # Must look like a standalone follow-up number token: "2", "#2", "(2)", "No. 2", "- 2", "[2]"
            m = re.fullmatch(
                r"(?:NO\.?|NUM\.?|NUMBER|#|:|-)?\s*[\(\[]?\s*(\d{1,3})\s*[\)\]]?",
                txt,
                re.IGNORECASE,
            )
            if not m:
                continue
            num = _normalize_followup_number(m.group(1))
            if not num:
                continue
            # Must be to the right on roughly the same line, or directly underneath FOLLOWUP
            same_line_right = (
                tok.x0 >= followup_tok.x1 - 4.0
                and abs(tok.cy - followup_tok.cy) <= h * 1.15
            )
            directly_below = (
                tok.y0 >= followup_tok.y0 + h * 0.4
                and tok.y0 <= followup_tok.y1 + h * 1.8
                and tok.cx >= followup_tok.x0 - 8.0
                and tok.cx <= followup_tok.x1 + 35.0
            )
            if same_line_right:
                dist = abs(tok.x0 - followup_tok.x1) + abs(tok.cy - followup_tok.cy)
                candidates.append((dist, num))
            elif directly_below:
                dist = 30.0 + abs(tok.y0 - followup_tok.y1) + abs(tok.cx - followup_tok.cx)
                candidates.append((dist, num))
        if candidates:
            candidates.sort(key=lambda pair: pair[0])
            return candidates[0][1]

        # 3. Hybrid check: is there ink to the right of FOLLOWUP that wasn't in the text layer?
        if ocr_engine is not None:
            right_x0 = followup_tok.x1 + 1.0
            right_x1 = min(cell_bbox[2] - 1.5, followup_tok.x1 + 48.0)
            right_y0 = max(cell_bbox[1] + 1.0, followup_tok.y0 - h * 0.35)
            right_y1 = min(cell_bbox[3] - 1.0, followup_tok.y1 + h * 0.45)
            if right_x1 - right_x0 >= 8.0 and right_y1 - right_y0 >= 6.0:
                roi_box = (right_x0, right_y0, right_x1, right_y1)
                if OfflineOCREngine.has_ink_in_region(page, roi_box, dpi=250, min_dark_ratio=0.015):
                    roi_tokens = ocr_engine.ocr_page(page, dpi=300, clip=roi_box)
                    for rt in roi_tokens:
                        m = re.search(r"\b(\d{1,3})\b", rt.text)
                        if m:
                            num = _normalize_followup_number(m.group(1))
                            if num:
                                return num

    # 4. Joined text check across the whole cell (excluding 25a header)
    joined = " ".join(t.text.strip() for t in sorted(filtered, key=lambda t: (round(t.y0 / 4), t.x0)))
    for pat in inline_patterns:
        m = re.search(pat, joined, re.IGNORECASE)
        if m:
            num = _normalize_followup_number(m.group(1))
            if num:
                return num
    return None


def _detect_strip_checkbox_pair(
    page: pymupdf.Page,
    init_bbox: BBox,
    fu_bbox: BBox,
    cell_bbox: BBox,
    rotate_deg: int = 0,
    dpi: int = 300,
) -> Optional[tuple[float, float]]:
    """Detect the pair of drawn checkbox squares across the INITIAL / FOLLOWUP strip inside 25a.

    This handles both native PDFs and scanned OCR PDFs where OCR may include the checkbox glyph
    inside the INITIAL / FOLLOWUP word bounding box.
    """
    h = max(init_bbox[3] - init_bbox[1], fu_bbox[3] - fu_bbox[1], 7.0)
    # Inset from cell borders by 3.0pt to avoid table grid lines
    strip_x0 = max(cell_bbox[0] + 3.0, min(init_bbox[0], fu_bbox[0]) - max(h * 2.2, 18.0))
    strip_x1 = min(cell_bbox[2] - 3.0, max(init_bbox[2], fu_bbox[2]) + 6.0)
    strip_y0 = max(cell_bbox[1] + 2.5, min(init_bbox[1], fu_bbox[1]) - h * 0.5)
    strip_y1 = min(cell_bbox[3] - 2.5, max(init_bbox[3], fu_bbox[3]) + h * 0.5)

    if strip_x1 - strip_x0 < 20.0 or strip_y1 - strip_y0 < 6.0:
        return None

    if rotate_deg != 0:
        full_img, sx, sy, ox, oy = OfflineOCREngine.render_page_rgb(
            page, dpi=dpi, clip=None, rotate_deg=rotate_deg
        )
        px0 = max(0, int((strip_x0 - ox) * sx))
        px1 = min(full_img.shape[1], int((strip_x1 - ox) * sx))
        py0 = max(0, int((strip_y0 - oy) * sy))
        py1 = min(full_img.shape[0], int((strip_y1 - oy) * sy))
        if px1 - px0 < 20 or py1 - py0 < 8:
            return None
        img = full_img[py0:py1, px0:px1]
        scale_x = sx
    else:
        img, scale_x, _, _, _ = OfflineOCREngine.render_page_rgb(
            page, dpi=dpi, clip=(strip_x0, strip_y0, strip_x1, strip_y1)
        )

    if img.size == 0 or img.shape[0] < 8 or img.shape[1] < 20:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, bw = cv2.threshold(gray, 190, 255, cv2.THRESH_BINARY_INV)

    # Expected checkbox pixel size: roughly 0.65*h .. 1.6*h in PDF points converted to pixels
    h_px = h * scale_x
    min_side = max(12, int(h_px * 0.55))
    max_side = max(min_side + 8, int(h_px * 1.85))

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    squares: list[tuple[float, float]] = []  # (pdf_cx, interior_fill_ratio)

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if not (min_side <= cw <= max_side and min_side <= ch <= max_side):
            continue
        aspect = cw / float(ch)
        if not (0.72 <= aspect <= 1.38):
            continue
        # Verify the perimeter actually looks like a box (not a narrow letter like 'O' or 'I')
        # Check outer 2px border ink density on top, bottom, left, right edges
        roi = bw[y : y + ch, x : x + cw]
        b = max(2, int(round(min(cw, ch) * 0.16)))
        top_ink = float(np.mean(roi[:b, :] > 0))
        bot_ink = float(np.mean(roi[-b:, :] > 0))
        left_ink = float(np.mean(roi[:, :b] > 0))
        right_ink = float(np.mean(roi[:, -b:] > 0))
        if min(top_ink, bot_ink, left_ink, right_ink) < 0.35:
            continue

        inset_x = max(2, int(round(cw * 0.25)))
        inset_y = max(2, int(round(ch * 0.25)))
        if cw - 2 * inset_x < 3 or ch - 2 * inset_y < 3:
            continue
        interior = roi[inset_y : ch - inset_y, inset_x : cw - inset_x]
        fill_ratio = float(np.mean(interior > 0))
        pdf_cx = strip_x0 + (x + cw / 2.0) / scale_x
        squares.append((pdf_cx, fill_ratio))

    if len(squares) < 2:
        return None

    # Sort squares left-to-right; pick the square closest to the left side of INITIAL and FOLLOWUP
    squares.sort(key=lambda s: s[0])
    # Initial box should be <= init_bbox[0] + h*1.6; followup box should be near fu_bbox[0]
    init_target_x = init_bbox[0]
    fu_target_x = fu_bbox[0]

    init_sq = min(squares, key=lambda s: abs(s[0] - init_target_x))
    fu_candidates = [s for s in squares if s is not init_sq]
    if not fu_candidates:
        return None
    fu_sq = min(fu_candidates, key=lambda s: abs(s[0] - fu_target_x))

    # Sanity check: init checkbox must be to the left of followup checkbox (for horizontal layout)
    if init_bbox[0] < fu_bbox[0] - 10.0 and init_sq[0] >= fu_sq[0]:
        return None

    return init_sq[1], fu_sq[1]


def _measure_visual_checkbox_score(
    page: pymupdf.Page,
    word_bbox: BBox,
    cell_bbox: BBox,
    rotate_deg: int = 0,
    dpi: int = 300,
) -> float:
    """Visually measure ink fill inside the checkbox immediately to the left of a label word.

    Returns a float in [0.0, 1.0] representing interior fill density of the checkbox.
    Unchecked box borders yield ~0.00-0.05; checked boxes (X, checkmark, solid fill) yield ~0.14-1.00.
    """
    wx0, wy0, wx1, wy1 = word_bbox
    h = max(wy1 - wy0, 6.5)

    # Checkbox sits immediately to the left of the word (inset 3pt from cell borders to avoid grid lines)
    search_x0 = max(cell_bbox[0] + 3.0, wx0 - max(h * 2.1, 16.0))
    search_x1 = max(search_x0 + 2.0, wx0 - 0.8)
    search_y0 = max(cell_bbox[1] + 2.5, wy0 - h * 0.45)
    search_y1 = min(cell_bbox[3] - 2.5, wy1 + h * 0.45)

    if search_x1 - search_x0 < 4.0 or search_y1 - search_y0 < 4.0:
        return 0.0

    # For rotated scanned pages, render whole rotated page and crop in rotated space
    if rotate_deg != 0:
        full_img, sx, sy, ox, oy = OfflineOCREngine.render_page_rgb(
            page, dpi=dpi, clip=None, rotate_deg=rotate_deg
        )
        px0 = max(0, int((search_x0 - ox) * sx))
        px1 = min(full_img.shape[1], int((search_x1 - ox) * sx))
        py0 = max(0, int((search_y0 - oy) * sy))
        py1 = min(full_img.shape[0], int((search_y1 - oy) * sy))
        if px1 - px0 < 6 or py1 - py0 < 6:
            return 0.0
        img = full_img[py0:py1, px0:px1]
    else:
        img, _, _, _, _ = OfflineOCREngine.render_page_rgb(
            page, dpi=dpi, clip=(search_x0, search_y0, search_x1, search_y1)
        )

    if img.size == 0 or img.shape[0] < 6 or img.shape[1] < 6:
        return 0.0

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, bw = cv2.threshold(gray, 190, 255, cv2.THRESH_BINARY_INV)

    # Attempt 1: Find square-ish checkbox contour in the search window
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_h, img_w = bw.shape
    best_square = None
    best_area = 0
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw < max(8, img_h * 0.28) or ch < max(8, img_h * 0.28):
            continue
        aspect = cw / float(ch)
        if 0.65 <= aspect <= 1.55:
            area = cw * ch
            score_rank = area + x * 4
            if score_rank > best_area:
                best_area = score_rank
                best_square = (x, y, cw, ch)

    if best_square is not None:
        x, y, cw, ch = best_square
        inset_x = max(2, int(round(cw * 0.24)))
        inset_y = max(2, int(round(ch * 0.24)))
        if cw - 2 * inset_x >= 3 and ch - 2 * inset_y >= 3:
            interior = bw[y + inset_y : y + ch - inset_y, x + inset_x : x + cw - inset_x]
            return float(np.mean(interior > 0))

    # Attempt 2: No clean square border (e.g., open checkmark/X or broken scan border).
    rx0 = int(img_w * 0.15)
    rx1 = max(rx0 + 3, img_w - 2)
    ry0 = int(img_h * 0.18)
    ry1 = max(ry0 + 3, int(img_h * 0.82))
    patch = bw[ry0:ry1, rx0:rx1]
    if patch.size == 0:
        return 0.0
    return float(np.mean(patch > 0))


def _check_acroform_widgets(
    page: pymupdf.Page,
    cell_bbox: BBox,
    initial_tok: Optional[TextToken],
    followup_tok: Optional[TextToken],
) -> Optional[ReportTypeDetection]:
    """Inspect PDF AcroForm widgets (checkboxes, radio buttons, text fields) inside 25a cell."""
    cell_rect = pymupdf.Rect(cell_bbox)
    widgets = list(page.widgets() or [])
    if not widgets:
        return None

    in_cell = []
    for w in widgets:
        if w.rect.intersects(cell_rect):
            in_cell.append(w)
    if not in_cell:
        return None

    init_checked = False
    fu_checked = False
    fu_num_from_widget: Optional[str] = None
    text_val_from_widget: Optional[str] = None

    for w in in_cell:
        val = w.field_value
        name = (w.field_name or "").lower()
        wtype = w.field_type  # pymupdf.PDF_WIDGET_TYPE_CHECKBOX / RADIOBUTTON / TEXT

        if wtype in (pymupdf.PDF_WIDGET_TYPE_CHECKBOX, pymupdf.PDF_WIDGET_TYPE_RADIOBUTTON):
            is_on = bool(val) and str(val).strip().lower() not in ("off", "false", "0", "no", "")
            if not is_on:
                continue
            # Match by field name or proximity to INITIAL / FOLLOWUP labels
            if "init" in name:
                init_checked = True
            elif "follow" in name or "fu" in name:
                fu_checked = True
            elif initial_tok is not None and followup_tok is not None:
                wcx, wcy = (w.rect.x0 + w.rect.x1) / 2.0, (w.rect.y0 + w.rect.y1) / 2.0
                d_init = abs(wcx - initial_tok.x0) + abs(wcy - initial_tok.cy) * 2.0
                d_fu = abs(wcx - followup_tok.x0) + abs(wcy - followup_tok.cy) * 2.0
                if d_init < d_fu:
                    init_checked = True
                else:
                    fu_checked = True
        elif wtype == pymupdf.PDF_WIDGET_TYPE_TEXT and val:
            sval = str(val).strip()
            if not sval:
                continue
            if re.fullmatch(r"#?\d{1,3}", sval):
                fu_num_from_widget = _normalize_followup_number(sval)
            elif re.search(r"init|follow|f/?u", sval, re.IGNORECASE):
                text_val_from_widget = sval

    if init_checked and fu_checked:
        return ReportTypeDetection(
            value="",
            confidence=0.0,
            detail="AcroForm: both Initial and Follow-up checkboxes are checked",
            needs_review=True,
        )
    if init_checked:
        return ReportTypeDetection(value="Initial", confidence=0.99, detail="AcroForm checkbox")
    if fu_checked:
        val_str = f"Follow-up {fu_num_from_widget}" if fu_num_from_widget else "Follow-up"
        return ReportTypeDetection(value=val_str, confidence=0.99, detail="AcroForm checkbox")
    if text_val_from_widget:
        if re.search(r"init", text_val_from_widget, re.IGNORECASE):
            return ReportTypeDetection(value="Initial", confidence=0.95, detail="AcroForm text field")
        if re.search(r"follow|f/?u", text_val_from_widget, re.IGNORECASE):
            num = _normalize_followup_number(text_val_from_widget)
            val_str = f"Follow-up {num}" if num else "Follow-up"
            return ReportTypeDetection(value=val_str, confidence=0.95, detail="AcroForm text field")
    return None


def _find_label_tokens(cell_tokens: list[TextToken]) -> tuple[Optional[TextToken], Optional[TextToken]]:
    """Find the INITIAL and FOLLOWUP label tokens inside the 25a cell."""
    initial_tok: Optional[TextToken] = None
    followup_tok: Optional[TextToken] = None

    for tok in cell_tokens:
        up = tok.text.strip().upper()
        compact = re.sub(r"[^A-Z0-9]", "", up)
        if not compact:
            continue
        # Ignore header itself
        if "REPORTTYPE" in compact or compact == "25A":
            continue
        if "INITIAL" in compact and initial_tok is None:
            initial_tok = tok
        if ("FOLLOWUP" in compact or "FOLLOW" in compact or re.fullmatch(r"FU\d*", compact)) and followup_tok is None:
            followup_tok = tok

    # Handle split "FOLLOW" + "UP" tokens by merging their bounding boxes
    if followup_tok is not None and followup_tok.text.strip().upper() == "FOLLOW":
        for tok in cell_tokens:
            if tok is followup_tok:
                continue
            if tok.text.strip().upper().startswith("UP") and abs(tok.cy - followup_tok.cy) < max(followup_tok.height, 8.0):
                if tok.x0 >= followup_tok.x0:
                    followup_tok = TextToken(
                        text=f"{followup_tok.text} {tok.text}",
                        bbox=(
                            min(followup_tok.x0, tok.x0),
                            min(followup_tok.y0, tok.y0),
                            max(followup_tok.x1, tok.x1),
                            max(followup_tok.y1, tok.y1),
                        ),
                        source=followup_tok.source,
                        font_name=followup_tok.font_name,
                        confidence=min(followup_tok.confidence, tok.confidence),
                    )
                    break

    return initial_tok, followup_tok


def detect_report_type(
    page: pymupdf.Page,
    cell_bbox: BBox,
    cell_tokens: list[TextToken],
    rotate_deg: int = 0,
    ocr_engine: Optional[OfflineOCREngine] = None,
) -> ReportTypeDetection:
    """Detect 25a. REPORT TYPE using AcroForm, text/glyph markers, plain-text value, and visual checkboxes."""
    initial_tok, followup_tok = _find_label_tokens(cell_tokens)

    # Strategy 1: AcroForm interactive widgets
    acro = _check_acroform_widgets(page, cell_bbox, initial_tok, followup_tok)
    if acro is not None:
        if acro.value == "Follow-up":
            num = _extract_followup_number(cell_tokens, followup_tok, page, cell_bbox, ocr_engine)
            if num:
                acro.value = f"Follow-up {num}"
        return acro

    # Strategy 2: Plain-text value only (only INITIAL or only FOLLOWUP appears in the cell, no checkbox pair)
    if initial_tok is not None and followup_tok is None:
        # Ensure it's not an empty unchecked box like "☐ INITIAL"
        has_unchecked_left = any(
            _is_unchecked_token(t)
            and abs(t.cy - initial_tok.cy) <= max(initial_tok.height, 8.0)
            and t.x1 <= initial_tok.x0 + 4.0
            for t in cell_tokens
        )
        if not has_unchecked_left and not any(ch in UNCHECKED_CHARS for ch in initial_tok.text):
            return ReportTypeDetection(value="Initial", confidence=0.92, detail="Single text value")

    if followup_tok is not None and initial_tok is None:
        has_unchecked_left = any(
            _is_unchecked_token(t)
            and abs(t.cy - followup_tok.cy) <= max(followup_tok.height, 8.0)
            and t.x1 <= followup_tok.x0 + 4.0
            for t in cell_tokens
        )
        if not has_unchecked_left and not any(ch in UNCHECKED_CHARS for ch in followup_tok.text):
            num = _extract_followup_number(cell_tokens, followup_tok, page, cell_bbox, ocr_engine)
            val = f"Follow-up {num}" if num else "Follow-up"
            return ReportTypeDetection(value=val, confidence=0.92, detail="Single text value")

    # Strategy 3: Inline or adjacent text/glyph checkbox markers (e.g., "[X] INITIAL", "☑ FOLLOWUP 2", "X FOLLOWUP")
    if initial_tok is not None and followup_tok is not None:
        init_text_checked = False
        fu_text_checked = False

        # Check if the checked marker is embedded inside the token itself (e.g. "[X]INITIAL" or "☑FOLLOWUP")
        if re.search(r"[\[\(]?[xX✓✔☑☒■][\]\)]?\s*INITIAL", initial_tok.text, re.IGNORECASE):
            init_text_checked = True
        if re.search(r"[\[\(]?[xX✓✔☑☒■][\]\)]?\s*FOLLOW", followup_tok.text, re.IGNORECASE):
            fu_text_checked = True

        # Check adjacent marker tokens immediately to the left (or right if no left marker)
        for tok in cell_tokens:
            if tok is initial_tok or tok is followup_tok:
                continue
            if not _is_checked_token(tok):
                continue
            h_init = max(initial_tok.height, 8.0)
            h_fu = max(followup_tok.height, 8.0)
            near_init = (
                abs(tok.cy - initial_tok.cy) <= h_init * 1.1
                and initial_tok.x0 - max(h_init * 2.5, 22.0) <= tok.cx <= initial_tok.x0 + 4.0
            )
            near_fu = (
                abs(tok.cy - followup_tok.cy) <= h_fu * 1.1
                and followup_tok.x0 - max(h_fu * 2.5, 22.0) <= tok.cx <= followup_tok.x0 + 4.0
            )
            if near_init and near_fu:
                # Assign to closer one
                if abs(tok.cx - initial_tok.x0) < abs(tok.cx - followup_tok.x0):
                    init_text_checked = True
                else:
                    fu_text_checked = True
            elif near_init:
                init_text_checked = True
            elif near_fu:
                fu_text_checked = True

        if init_text_checked and fu_text_checked:
            return ReportTypeDetection(
                value="",
                confidence=0.0,
                detail="Text markers indicate both Initial and Follow-up",
                needs_review=True,
            )
        if init_text_checked:
            return ReportTypeDetection(value="Initial", confidence=0.96, detail="Text/glyph marker")
        if fu_text_checked:
            num = _extract_followup_number(cell_tokens, followup_tok, page, cell_bbox, ocr_engine)
            val = f"Follow-up {num}" if num else "Follow-up"
            return ReportTypeDetection(value=val, confidence=0.96, detail="Text/glyph marker")

        # Strategy 4: Visual pixel-level checkbox fill analysis (handles vector X/checkmarks & scanned ticks!)
        # If INITIAL and FOLLOWUP were merged into one OCR token, split approximate bboxes
        init_bbox = initial_tok.bbox
        fu_bbox = followup_tok.bbox
        if initial_tok is followup_tok:
            mid_x = (init_bbox[0] + init_bbox[2]) / 2.0
            init_bbox = (init_bbox[0], init_bbox[1], mid_x, init_bbox[3])
            fu_bbox = (mid_x, fu_bbox[1], fu_bbox[2], fu_bbox[3])

        pair_scores = _detect_strip_checkbox_pair(
            page, init_bbox, fu_bbox, cell_bbox, rotate_deg=rotate_deg
        )
        if pair_scores is not None:
            init_score, fu_score = pair_scores
        else:
            init_score = _measure_visual_checkbox_score(
                page, init_bbox, cell_bbox, rotate_deg=rotate_deg
            )
            fu_score = _measure_visual_checkbox_score(
                page, fu_bbox, cell_bbox, rotate_deg=rotate_deg
            )

        # Thresholds tuned for 300 DPI checkbox interior fill ratios:
        # Empty box interior ~0.00 - 0.05; checked box interior ~0.12 - 1.00
        MIN_CHECKED = 0.11
        MIN_DIFF = 0.065

        if init_score >= MIN_CHECKED and fu_score >= MIN_CHECKED and abs(init_score - fu_score) < MIN_DIFF:
            return ReportTypeDetection(
                value="",
                confidence=0.0,
                detail=f"Both checkboxes appear marked (initial={init_score:.2f}, followup={fu_score:.2f})",
                needs_review=True,
            )

        if init_score >= MIN_CHECKED and (init_score - fu_score) >= MIN_DIFF:
            return ReportTypeDetection(
                value="Initial",
                confidence=min(0.95, 0.70 + (init_score - fu_score)),
                detail=f"Visual checkbox (initial={init_score:.2f}, followup={fu_score:.2f})",
            )

        if fu_score >= MIN_CHECKED and (fu_score - init_score) >= MIN_DIFF:
            num = _extract_followup_number(cell_tokens, followup_tok, page, cell_bbox, ocr_engine)
            val = f"Follow-up {num}" if num else "Follow-up"
            return ReportTypeDetection(
                value=val,
                confidence=min(0.95, 0.70 + (fu_score - init_score)),
                detail=f"Visual checkbox (initial={init_score:.2f}, followup={fu_score:.2f})",
            )

        # Fallback: if neither checkbox looked checked visually, check if an explicit follow-up number
        # was written next to FOLLOWUP (some sponsors only fill the follow-up number without ticking the box)
        num = _extract_followup_number(cell_tokens, followup_tok, page, cell_bbox, ocr_engine)
        if num and init_score < 0.08:
            return ReportTypeDetection(
                value=f"Follow-up {num}",
                confidence=0.75,
                detail="Inferred from Follow-up number (checkbox mark faint/absent)",
                needs_review=False,
            )

        return ReportTypeDetection(
            value="",
            confidence=0.0,
            detail=f"Report Type checkbox unchecked or unclear (initial={init_score:.2f}, followup={fu_score:.2f})",
            needs_review=True,
        )

    # Strategy 5: Last resort regex scan on raw joined text
    joined = " ".join(t.text for t in cell_tokens)
    if re.search(r"\bFOLLOW[\s\-_]*UP\b|\bF/?U\b", joined, re.IGNORECASE) and not re.search(
        r"\bINITIAL\b", joined, re.IGNORECASE
    ):
        num = _extract_followup_number(cell_tokens, followup_tok, page, cell_bbox, ocr_engine)
        return ReportTypeDetection(
            value=f"Follow-up {num}" if num else "Follow-up",
            confidence=0.80,
            detail="Fallback regex",
        )
    if re.search(r"\bINITIAL\b", joined, re.IGNORECASE) and not re.search(
        r"\bFOLLOW", joined, re.IGNORECASE
    ):
        return ReportTypeDetection(value="Initial", confidence=0.80, detail="Fallback regex")

    return ReportTypeDetection(
        value="",
        confidence=0.0,
        detail="Could not identify 25a. Report Type value",
        needs_review=True,
    )
