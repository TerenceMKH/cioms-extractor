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

# Field numbers on CIOMS Form I that must never be mistaken for a follow-up number
CIOMS_FIELD_NUM_RE = re.compile(r"^\s*(?:24\.?[a-d]|25\.?a?|26\.?a?)\s*\.?\s*$", re.IGNORECASE)

# Flexible inline regexes for follow-up numbers attached to FOLLOWUP / FOLLOW-UP / F/U
FOLLOWUP_INLINE_PATTERNS = [
    re.compile(
        r"FOLLOW[\s\-_]*UP(?:[\s\-_:/\.\(\[\{#]|NO\.?|NUM\.?|NUMBER|SEQ\.?|F/?U){0,14}?(\d{1,3})(?:st|nd|rd|th)?(?:\b|[\)\]\},;:])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bF/?U(?:[\s\-_:/\.\(\[\{#]|NO\.?|NUM\.?){0,10}?(\d{1,3})(?:st|nd|rd|th)?(?:\b|[\)\]\},;:])",
        re.IGNORECASE,
    ),
]

# Standalone follow-up number token shape: "2", "02", "#2", "(2)", "[2]", "2)", "(2", "No.2", "2nd", "-2", "/2", "FU2"
STANDALONE_NUM_RE = re.compile(
    r"^\s*(?:NO\.?|NUM\.?|NUMBER|SEQ\.?|F/?U)?[\s#:\-/\(\[\{]*(\d{1,3})(?:st|nd|rd|th)?[\)\]\}\.,;:\s]*$",
    re.IGNORECASE,
)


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
    if not raw_num:
        return None
    # Reject 4-digit years or longer IDs (e.g., 2026)
    if re.search(r"\d{4,}", raw_num):
        return None
    m = re.search(r"\d{1,3}", raw_num)
    if not m:
        return None
    val = int(m.group(0))
    if val <= 0 or val > 999:
        return None
    return str(val)


def _strip_25a_header(text: str) -> str:
    """Remove only the '25a. REPORT TYPE' label prefix without discarding follow-up text on the same line."""
    s = re.sub(r"\b25\.?\s*a\.?\s*", " ", text, flags=re.IGNORECASE)
    s = re.sub(r"\bREPORT\s*TYPE\b\.?\s*:?", " ", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def _parse_standalone_fu_token(tok: TextToken) -> Optional[str]:
    """Extract a 1-3 digit follow-up number from a standalone token, safely ignoring dingbats & field IDs."""
    if _is_dingbat_font(tok.font_name):
        return None
    txt = tok.text.strip()
    if not txt or CIOMS_FIELD_NUM_RE.match(txt):
        return None
    # Reject dates, phone numbers, zip codes (anything with 4+ digits or date separators like 12-Jan)
    if re.search(r"\d{4,}", txt) or re.search(r"\d+\s*[\-\./]\s*[A-Za-z]{3}", txt):
        return None
    # Convert full-width parentheses/digits (common in OCR/CJK fonts) to ASCII
    trans = str.maketrans("０１２３４５６７８９（）［］＃：", "0123456789()[]#:")
    txt_norm = txt.translate(trans)
    m = STANDALONE_NUM_RE.match(txt_norm)
    if not m:
        return None
    return _normalize_followup_number(m.group(1))


def _match_inline_followup_number(text: str) -> Optional[str]:
    if not text:
        return None
    trans = str.maketrans("０１２３４５６７８９（）［］＃：", "0123456789()[]#:")
    cleaned = _strip_25a_header(text.translate(trans))
    for pat in FOLLOWUP_INLINE_PATTERNS:
        m = pat.search(cleaned)
        if m:
            # Make sure the matched number is not the start of a 4-digit year (e.g., 2026)
            end_pos = m.end(1)
            if end_pos < len(cleaned) and cleaned[end_pos].isdigit():
                continue
            num = _normalize_followup_number(m.group(1))
            if num:
                return num
    return None


def _extract_followup_number(
    cell_tokens: list[TextToken],
    followup_tok: Optional[TextToken],
    page: pymupdf.Page,
    cell_bbox: BBox,
    ocr_engine: Optional[OfflineOCREngine] = None,
    all_tokens: Optional[list[TextToken]] = None,
    initial_tok: Optional[TextToken] = None,
    rotate_deg: int = 0,
    right_limit: Optional[float] = None,
) -> Optional[str]:
    """Find a follow-up number near FOLLOWUP across native text, adjacent boxes, annotations, and OCR.

    Handles:
      - 'FOLLOWUP 2', 'FOLLOW-UP # 2', 'FOLLOW-UP (2)', 'FOLLOW-UP [2]', 'FOLLOW-UP No. 2'
      - 'FOLLOW-UP: #03', 'FOLLOW-UP / 2', 'FOLLOW-UP 2nd', 'FOLLOW-UP (F/U 2)'
      - '[2] FOLLOWUP' or '2 FOLLOWUP' (number placed inside/beside the Follow-up checkbox)
      - Numbers sitting in a mini sub-box right next to FOLLOWUP (even slightly outside cell_bbox[2])
      - Numbers printed directly below FOLLOWUP or on the 25a header line
      - Tiny isolated digits missed by full-page OCR (via padded upscaled ROI OCR)
    """
    eff_right_limit = right_limit if right_limit is not None else (cell_bbox[2] + 50.0)

    # Layer 1: Inline match on any single token inside the cell (stripping 25a header instead of dropping token)
    for tok in cell_tokens:
        if _is_dingbat_font(tok.font_name):
            continue
        num = _match_inline_followup_number(tok.text)
        if num:
            return num

    # Layer 2: Joined text of cell tokens (handles multi-token sequences like "FOLLOW-UP", "#", "2" or "(", "2", ")")
    non_dingbat_cell = [t for t in cell_tokens if not _is_dingbat_font(t.font_name)]
    joined_cell = " ".join(
        t.text.strip()
        for t in sorted(non_dingbat_cell, key=lambda t: (round(t.y0 / 4.0), t.x0))
    )
    num = _match_inline_followup_number(joined_cell)
    if num:
        return num

    # Layer 3: Spatial neighbor search around followup_tok across BOTH cell_tokens and expanded all_tokens
    pool: list[TextToken] = list(non_dingbat_cell)
    if all_tokens is not None and followup_tok is not None:
        seen_ids = {id(t) for t in pool}
        h_ref = max(followup_tok.height, 8.0)
        exp_x0 = max(cell_bbox[0] - 4.0, followup_tok.x0 - 28.0)
        exp_x1 = min(eff_right_limit, max(cell_bbox[2] + 45.0, followup_tok.x1 + 85.0))
        exp_y0 = max(cell_bbox[1] - 4.0, followup_tok.y0 - h_ref * 2.2)
        exp_y1 = max(cell_bbox[3] + 10.0, followup_tok.y1 + h_ref * 2.6)
        for t in all_tokens:
            if id(t) in seen_ids or _is_dingbat_font(t.font_name):
                continue
            if exp_x0 <= t.cx <= exp_x1 and exp_y0 <= t.cy <= exp_y1:
                # Skip tokens clearly belonging to 26/Reporter or 24d
                up = re.sub(r"\s+", "", t.text.upper())
                if any(k in up for k in ("REPORTER", "26-26A", "26A", "24D", "24C", "24B", "REPORTSOURCE")):
                    continue
                pool.append(t)
                seen_ids.add(id(t))

        # Also check joined text of the expanded neighborhood right of followup_tok
        # (catches "FOLLOW-UP" inside cell + "#" + "2" in adjacent mini-box!)
        same_band = [
            t
            for t in pool
            if abs(t.cy - followup_tok.cy) <= max(h_ref * 1.6, 14.0)
            and t.x0 >= followup_tok.x0 - 4.0
        ]
        if same_band:
            band_text = " ".join(t.text.strip() for t in sorted(same_band, key=lambda t: t.x0))
            num = _match_inline_followup_number(band_text)
            if num:
                return num

    if followup_tok is not None:
        h = max(followup_tok.height, 8.0)
        candidates: list[tuple[float, str]] = []
        for tok in pool:
            if tok is followup_tok:
                continue
            # Ignore tokens sitting clearly on the "25a. REPORT TYPE" header line if they are "25" or "25a"
            if CIOMS_FIELD_NUM_RE.match(tok.text.strip()):
                continue
            num = _parse_standalone_fu_token(tok)
            if not num:
                continue
            # Extra safety: never accept bare "25" if it sits at the very top-left near the 25a label
            if num == "25" and tok.x0 <= cell_bbox[0] + 22.0 and tok.y0 <= cell_bbox[1] + 14.0:
                continue

            # 3a. Same line to the right of FOLLOWUP (highest priority)
            same_line_right = (
                tok.x0 >= followup_tok.x1 - 5.0
                and tok.x0 <= min(eff_right_limit, max(cell_bbox[2] + 45.0, followup_tok.x1 + 85.0))
                and abs(tok.cy - followup_tok.cy) <= max(h * 1.8, 15.0)
            )
            # 3b. Directly underneath FOLLOWUP
            directly_below = (
                tok.y0 >= followup_tok.y0 + h * 0.35
                and tok.y0 <= followup_tok.y1 + max(h * 2.5, 22.0)
                and tok.cx >= followup_tok.x0 - 16.0
                and tok.cx <= min(eff_right_limit, followup_tok.x1 + 55.0)
            )
            # 3c. Immediately to the left of FOLLOWUP (e.g., "[2] FOLLOWUP" or "2 FOLLOWUP" inside checkbox)
            min_left_x = (initial_tok.x1 + 1.0) if (initial_tok is not None and initial_tok.x1 < followup_tok.x0) else (followup_tok.x0 - max(h * 3.0, 26.0))
            same_line_left = (
                tok.cx >= min_left_x
                and tok.cx <= followup_tok.x0 + 3.0
                and abs(tok.cy - followup_tok.cy) <= max(h * 1.3, 12.0)
            )

            if same_line_right:
                dist = abs(tok.x0 - followup_tok.x1) + abs(tok.cy - followup_tok.cy) * 1.5
                candidates.append((dist, num))
            elif same_line_left:
                dist = 15.0 + abs(followup_tok.x0 - tok.x1) + abs(tok.cy - followup_tok.cy) * 1.5
                candidates.append((dist, num))
            elif directly_below:
                dist = 25.0 + abs(tok.y0 - followup_tok.y1) + abs(tok.cx - followup_tok.cx) * 0.5
                candidates.append((dist, num))

        if candidates:
            candidates.sort(key=lambda pair: pair[0])
            return candidates[0][1]

    # Layer 4: Any remaining standalone 1-3 digit number anywhere inside the 25a cell
    # (25a cell legitimately contains no numbers other than the '25a' label and the follow-up number!)
    cell_fallback: list[tuple[float, str]] = []
    for tok in non_dingbat_cell:
        if tok is followup_tok or tok is initial_tok:
            continue
        if CIOMS_FIELD_NUM_RE.match(tok.text.strip()):
            continue
        # Strip '25a. REPORT TYPE' if merged in same token
        stripped = _strip_25a_header(tok.text)
        if not stripped:
            continue
        temp_tok = TextToken(text=stripped, bbox=tok.bbox, source=tok.source, font_name=tok.font_name)
        num = _parse_standalone_fu_token(temp_tok)
        if not num:
            continue
        if num == "25" and tok.x0 <= cell_bbox[0] + 22.0 and tok.y0 <= cell_bbox[1] + 14.0:
            continue
        dist = abs(tok.cx - followup_tok.cx) + abs(tok.cy - followup_tok.cy) if followup_tok is not None else 0.0
        cell_fallback.append((dist, num))
    if cell_fallback:
        cell_fallback.sort(key=lambda pair: pair[0])
        return cell_fallback[0][1]

    # Layer 5: Padded upscaled ROI OCR right next to / below FOLLOWUP (strictly inside cell borders)
    # Catches: (a) hybrid stamped/image numbers, (b) tiny isolated digits skipped by full-page OCR!
    if ocr_engine is not None and followup_tok is not None:
        h = max(followup_tok.height, 8.0)
        page_w = page.rect.height if rotate_deg in (90, 270) else page.rect.width
        page_h = page.rect.width if rotate_deg in (90, 270) else page.rect.height

        roi_boxes: list[BBox] = []
        # 5a. Immediately right of FOLLOWUP, inset 2.5pt inside cell_bbox[2] to never touch the right border
        rx0 = followup_tok.x1 + 1.5
        rx1 = min(page_w - 6.0, eff_right_limit - 2.0, cell_bbox[2] - 2.5, followup_tok.x1 + 55.0)
        ry0 = max(cell_bbox[1] + 2.5, followup_tok.y0 - h * 0.45)
        ry1 = min(page_h - 4.0, cell_bbox[3] - 2.5, followup_tok.y1 + h * 0.55)
        if rx1 - rx0 >= 8.0 and ry1 - ry0 >= 6.0:
            roi_boxes.append((rx0, ry0, rx1, ry1))

        # 5b. Directly below FOLLOWUP inside 25a cell
        bx0 = max(cell_bbox[0] + 2.5, followup_tok.x0 - 6.0)
        bx1 = min(page_w - 6.0, eff_right_limit - 2.0, cell_bbox[2] - 2.5, followup_tok.x1 + 25.0)
        by0 = followup_tok.y1 + 1.5
        by1 = min(page_h - 4.0, cell_bbox[3] - 2.5, followup_tok.y1 + h * 1.9)
        if bx1 - bx0 >= 10.0 and by1 - by0 >= 7.0:
            roi_boxes.append((bx0, by0, bx1, by1))

        for roi_box in roi_boxes:
            roi_texts = ocr_engine.ocr_small_roi(page, roi_box, dpi=300, rotate_deg=rotate_deg)
            for rt in roi_texts:
                # Guard against picking up right-column text like "26a" or "Phone: 555-0199"
                if CIOMS_FIELD_NUM_RE.match(rt.strip()):
                    continue
                if re.search(r"[A-Za-z]{4,}", rt):
                    # Only accept if it explicitly contains FOLLOW/FU/NO
                    num = _match_inline_followup_number(rt)
                    if num:
                        return num
                    continue
                temp_tok = TextToken(text=rt, bbox=roi_box, source="ocr")
                num = _parse_standalone_fu_token(temp_tok)
                if num:
                    return num
                # Fallback single-number search inside short non-word OCR string (e.g., "#2", "(1)", "1.")
                m = re.search(r"(?<!\d)(\d{1,3})(?!\d)", rt)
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

    squares.sort(key=lambda s: s[0])
    init_target_x = init_bbox[0]
    fu_target_x = fu_bbox[0]

    init_sq = min(squares, key=lambda s: abs(s[0] - init_target_x))
    fu_candidates = [s for s in squares if s is not init_sq]
    if not fu_candidates:
        return None
    fu_sq = min(fu_candidates, key=lambda s: abs(s[0] - fu_target_x))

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
    """Visually measure ink fill inside the checkbox immediately to the left of a label word."""
    wx0, wy0, wx1, wy1 = word_bbox
    h = max(wy1 - wy0, 6.5)

    search_x0 = max(cell_bbox[0] + 3.0, wx0 - max(h * 2.1, 16.0))
    search_x1 = max(search_x0 + 2.0, wx0 - 0.8)
    search_y0 = max(cell_bbox[1] + 2.5, wy0 - h * 0.45)
    search_y1 = min(cell_bbox[3] - 2.5, wy1 + h * 0.45)

    if search_x1 - search_x0 < 4.0 or search_y1 - search_y0 < 4.0:
        return 0.0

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
    right_limit: Optional[float] = None,
) -> Optional[ReportTypeDetection]:
    """Inspect PDF AcroForm widgets (checkboxes, radio buttons, text fields) inside/near 25a cell."""
    exp_right = min(right_limit, cell_bbox[2] + 45.0) if right_limit is not None else (cell_bbox[2] + 45.0)
    cell_rect = pymupdf.Rect(cell_bbox[0], cell_bbox[1], exp_right, cell_bbox[3] + 6.0)
    widgets = list(page.widgets() or [])
    if not widgets:
        return None

    in_cell = [w for w in widgets if w.rect.intersects(cell_rect)]
    if not in_cell:
        return None

    init_checked = False
    fu_checked = False
    fu_num_from_widget: Optional[str] = None
    text_val_from_widget: Optional[str] = None

    for w in in_cell:
        val = w.field_value
        name = (w.field_name or "").lower()
        wtype = w.field_type

        if wtype in (pymupdf.PDF_WIDGET_TYPE_CHECKBOX, pymupdf.PDF_WIDGET_TYPE_RADIOBUTTON):
            is_on = bool(val) and str(val).strip().lower() not in ("off", "false", "0", "no", "")
            if not is_on:
                continue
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
            temp_tok = TextToken(text=sval, bbox=(w.rect.x0, w.rect.y0, w.rect.x1, w.rect.y1), source="widget")
            parsed_num = _parse_standalone_fu_token(temp_tok)
            if parsed_num:
                fu_num_from_widget = parsed_num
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
            num = _match_inline_followup_number(text_val_from_widget) or fu_num_from_widget or _normalize_followup_number(text_val_from_widget)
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
        # Only skip pure header tokens, NOT tokens that also contain INITIAL / FOLLOWUP
        if compact in ("25A", "25", "REPORT", "TYPE", "REPORTTYPE", "25AREPORTTYPE"):
            continue
        if "INITIAL" in compact and initial_tok is None:
            initial_tok = tok
        if ("FOLLOWUP" in compact or "FOLLOW" in compact or re.fullmatch(r"FU\d*", compact)) and followup_tok is None:
            followup_tok = tok

    # Handle split "FOLLOW" / "FOLLOW-" + "UP" (same line or wrapped next line)
    if followup_tok is not None and re.fullmatch(r"FOLLOW[\-_]?", followup_tok.text.strip(), re.IGNORECASE):
        h = max(followup_tok.height, 8.0)
        for tok in cell_tokens:
            if tok is followup_tok:
                continue
            up = tok.text.strip().upper()
            if not up.startswith("UP"):
                continue
            same_line = abs(tok.cy - followup_tok.cy) <= h * 1.1 and tok.x0 >= followup_tok.x0
            next_line = (
                followup_tok.y1 - 2.0 <= tok.y0 <= followup_tok.y1 + h * 1.5
                and abs(tok.x0 - followup_tok.x0) <= 25.0
            )
            if same_line or next_line:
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
    all_tokens: Optional[list[TextToken]] = None,
    right_limit: Optional[float] = None,
) -> ReportTypeDetection:
    """Detect 25a. REPORT TYPE using AcroForm, text/glyph markers, plain-text value, and visual checkboxes."""
    initial_tok, followup_tok = _find_label_tokens(cell_tokens)

    def _get_fu_num() -> Optional[str]:
        return _extract_followup_number(
            cell_tokens=cell_tokens,
            followup_tok=followup_tok,
            page=page,
            cell_bbox=cell_bbox,
            ocr_engine=ocr_engine,
            all_tokens=all_tokens,
            initial_tok=initial_tok,
            rotate_deg=rotate_deg,
            right_limit=right_limit,
        )

    # Strategy 1: AcroForm interactive widgets
    acro = _check_acroform_widgets(page, cell_bbox, initial_tok, followup_tok, right_limit=right_limit)
    if acro is not None:
        if acro.value == "Follow-up":
            num = _get_fu_num()
            if num:
                acro.value = f"Follow-up {num}"
        return acro

    # Strategy 2: Plain-text value only (only INITIAL or only FOLLOWUP appears in the cell, no checkbox pair)
    if initial_tok is not None and followup_tok is None:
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
            num = _get_fu_num()
            val = f"Follow-up {num}" if num else "Follow-up"
            return ReportTypeDetection(value=val, confidence=0.92, detail="Single text value")

    # Strategy 3: Inline or adjacent text/glyph checkbox markers (e.g., "[X] INITIAL", "☑ FOLLOWUP 2", "[2] FOLLOWUP")
    if initial_tok is not None and followup_tok is not None:
        init_text_checked = False
        fu_text_checked = False
        fu_num_in_checkbox: Optional[str] = None

        if re.search(r"[\[\(]?[xX✓✔☑☒■][\]\)]?\s*INITIAL", initial_tok.text, re.IGNORECASE):
            init_text_checked = True
        if re.search(r"[\[\(]?[xX✓✔☑☒■][\]\)]?\s*FOLLOW", followup_tok.text, re.IGNORECASE):
            fu_text_checked = True
        # Also catch "[2]FOLLOWUP" or "(2)FOLLOW-UP" merged into followup_tok itself
        m_pre = re.search(r"[\[\(]?\s*(\d{1,3})\s*[\]\)]?\s*FOLLOW", followup_tok.text, re.IGNORECASE)
        if m_pre and not _is_dingbat_font(followup_tok.font_name):
            cand_num = _normalize_followup_number(m_pre.group(1))
            if cand_num:
                fu_text_checked = True
                fu_num_in_checkbox = cand_num

        for tok in cell_tokens:
            if tok is initial_tok or tok is followup_tok:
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

            if _is_checked_token(tok):
                if near_init and near_fu:
                    if abs(tok.cx - initial_tok.x0) < abs(tok.cx - followup_tok.x0):
                        init_text_checked = True
                    else:
                        fu_text_checked = True
                elif near_init:
                    init_text_checked = True
                elif near_fu:
                    fu_text_checked = True
            elif near_fu and not near_init and not _is_dingbat_font(tok.font_name):
                # Some forms put the follow-up number itself inside the checkbox (e.g., "[2] FOLLOWUP")
                cand_num = _parse_standalone_fu_token(tok)
                if cand_num and (initial_tok.x1 <= tok.x0 + 2.0):
                    fu_text_checked = True
                    fu_num_in_checkbox = cand_num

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
            num = _get_fu_num() or fu_num_in_checkbox
            val = f"Follow-up {num}" if num else "Follow-up"
            return ReportTypeDetection(value=val, confidence=0.96, detail="Text/glyph marker")

        # Strategy 4: Visual pixel-level checkbox fill analysis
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
            num = _get_fu_num()
            val = f"Follow-up {num}" if num else "Follow-up"
            return ReportTypeDetection(
                value=val,
                confidence=min(0.95, 0.70 + (fu_score - init_score)),
                detail=f"Visual checkbox (initial={init_score:.2f}, followup={fu_score:.2f})",
            )

        # Fallback: explicit follow-up number next to FOLLOWUP when checkbox mark is faint/absent
        num = _get_fu_num()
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
        num = _get_fu_num()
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
