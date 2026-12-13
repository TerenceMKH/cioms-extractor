"""Spatial, vector-grid, AcroForm, and OCR-aware field extractor for CIOMS Form I Section IV."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import pymupdf

from .checkbox import detect_report_type
from .models import BBox, ExtractionResult, ExtractionStatus, PageDetection, TextToken
from .ocr_engine import OfflineOCREngine


@dataclass
class SectionIVAnchors:
    a_24a: Optional[BBox] = None
    a_24b: Optional[BBox] = None
    a_24c: Optional[BBox] = None
    a_24d: Optional[BBox] = None
    a_date_report: Optional[BBox] = None
    a_25a: Optional[BBox] = None
    a_right_col: Optional[BBox] = None  # e.g., 26 / 26a / REPORTER / REMARKS


def _compact_upper(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").upper())


def _union_bbox(boxes: list[BBox]) -> BBox:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _extract_native_tokens(page: pymupdf.Page) -> tuple[list[TextToken], bool]:
    """Extract word/span tokens with font names from the PDF text layer + AcroForm widgets."""
    tokens: list[TextToken] = []
    has_widgets = False

    # Use rawdict / dict spans so we preserve font_name (critical for Wingdings/ZapfDingbats checkboxes!)
    # and split multi-word spans into word tokens when convenient while keeping exact bboxes.
    text_dict = page.get_text("dict", flags=pymupdf.TEXTFLAGS_WORDS)
    word_entries = page.get_text("words")  # (x0, y0, x1, y1, word, block_no, line_no, word_no)

    # Map (block_no, line_no) -> list of (span_bbox, font_name)
    span_fonts: list[tuple[BBox, str]] = []
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                sb = tuple(span.get("bbox", (0, 0, 0, 0)))
                fn = span.get("font", "") or ""
                if fn:
                    span_fonts.append((sb, fn))

    def _lookup_font(wb: BBox) -> str:
        cx = (wb[0] + wb[2]) / 2.0
        cy = (wb[1] + wb[3]) / 2.0
        for sb, fn in span_fonts:
            if sb[0] - 1.5 <= cx <= sb[2] + 1.5 and sb[1] - 1.5 <= cy <= sb[3] + 1.5:
                return fn
        return ""

    for w in word_entries:
        x0, y0, x1, y1, word = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4])
        if not word.strip():
            continue
        wb = (x0, y0, x1, y1)
        tokens.append(
            TextToken(
                text=word.strip(),
                bbox=wb,
                source="text",
                font_name=_lookup_font(wb),
            )
        )

    # Add non-empty AcroForm text widgets as tokens too
    try:
        for widget in page.widgets() or []:
            if widget.field_type == pymupdf.PDF_WIDGET_TYPE_TEXT and widget.field_value:
                val = str(widget.field_value).strip()
                if val:
                    has_widgets = True
                    r = widget.rect
                    tokens.append(
                        TextToken(
                            text=val,
                            bbox=(float(r.x0), float(r.y0), float(r.x1), float(r.y1)),
                            source="widget",
                        )
                    )
            elif widget.field_type in (
                pymupdf.PDF_WIDGET_TYPE_CHECKBOX,
                pymupdf.PDF_WIDGET_TYPE_RADIOBUTTON,
            ):
                if widget.field_value and str(widget.field_value).strip().lower() not in ("off", "false", "0", ""):
                    has_widgets = True
    except Exception:
        pass

    # Add non-empty FreeText / Stamp annotations (e.g., numbers stamped in Adobe Acrobat)
    try:
        for annot in page.annots() or []:
            info = annot.info or {}
            content = (info.get("content") or "").strip()
            if content:
                r = annot.rect
                tokens.append(
                    TextToken(
                        text=content,
                        bbox=(float(r.x0), float(r.y0), float(r.x1), float(r.y1)),
                        source="text",
                    )
                )
    except Exception:
        pass

    return tokens, has_widgets


def _group_tokens_into_lines(tokens: list[TextToken], y_tol: float = 5.0) -> list[list[TextToken]]:
    """Group tokens into visual horizontal lines sorted top-to-bottom, left-to-right."""
    if not tokens:
        return []
    sorted_toks = sorted(tokens, key=lambda t: (t.cy, t.x0))
    lines: list[list[TextToken]] = []
    for tok in sorted_toks:
        placed = False
        for line in reversed(lines):
            avg_cy = sum(t.cy for t in line) / len(line)
            tol = max(y_tol, min(t.height for t in line) * 0.55)
            if abs(tok.cy - avg_cy) <= tol:
                line.append(tok)
                placed = True
                break
        if not placed:
            lines.append([tok])
    for line in lines:
        line.sort(key=lambda t: t.x0)
    lines.sort(key=lambda ln: min(t.y0 for t in ln))
    return lines


def _cluster_line_segments(line: list[TextToken], max_gap: float = 18.0) -> list[list[TextToken]]:
    """Split a horizontal line into column segments separated by large horizontal gaps."""
    if not line:
        return []
    segments: list[list[TextToken]] = [[line[0]]]
    for tok in line[1:]:
        prev = segments[-1][-1]
        gap = tok.x0 - prev.x1
        # Use dynamic threshold based on character height so separate table columns stay distinct
        thresh = max(max_gap, prev.height * 2.1)
        if gap > thresh:
            segments.append([tok])
        else:
            segments[-1].append(tok)
    return segments


def _find_section_iv_anchors(tokens: list[TextToken], page_height: float) -> SectionIVAnchors:
    """Locate bounding boxes of Section IV label headers (24a, 24b, 24c, 24d, Date of Report, 25a)."""
    anchors = SectionIVAnchors()
    lines = _group_tokens_into_lines(tokens, y_tol=4.5)

    # First locate IV. MANUFACTURER INFORMATION y-coordinate if present, so we prefer anchors below it
    sec_iv_y: Optional[float] = None
    for line in lines:
        txt = _compact_upper("".join(t.text for t in line))
        if "MANUFACTURERINFORMATION" in txt:
            sec_iv_y = min(t.y0 for t in line)
            break

    def _pick_better(existing: Optional[BBox], candidate: BBox) -> BBox:
        if existing is None:
            return candidate
        # Prefer anchors located in the lower half / below Section IV header
        if sec_iv_y is not None:
            ex_below = existing[1] >= sec_iv_y - 10
            ca_below = candidate[1] >= sec_iv_y - 10
            if ca_below and not ex_below:
                return candidate
            if ex_below and not ca_below:
                return existing
        return candidate if candidate[1] > existing[1] else existing

    for line in lines:
        for seg in _cluster_line_segments(line):
            seg_text = " ".join(t.text for t in seg)
            compact = _compact_upper(seg_text)
            seg_bbox = _union_bbox([t.bbox for t in seg])

            # Check if a single OCR/text segment merged two adjacent column labels
            # (e.g., "24c. DATE RECEIVED  24d. REPORT SOURCE" or "DATE OF THIS REPORT  25a. REPORT TYPE")
            # We check sub-token boundaries when that happens!
            def _sub_bbox(pattern_words: tuple[str, ...]) -> BBox:
                matched = [
                    t.bbox
                    for t in seg
                    if any(pw in _compact_upper(t.text) for pw in pattern_words)
                ]
                return _union_bbox(matched) if matched else seg_bbox

            if re.search(r"24\.?A\.?NAME|NAMEANDADDRESSOFMANUFACTURER", compact):
                anchors.a_24a = _pick_better(anchors.a_24a, _sub_bbox(("24A", "NAME", "ADDRESS", "MANUFACTURER")))

            if re.search(r"24\.?B\.?|MFR\.?CONTROL|MANUFACTURERCONTROL", compact):
                # Avoid matching stray "24b" in narrative if it's in top 40% without MFR/CONTROL
                if re.search(r"MFR|CONTROL", compact) or (sec_iv_y is not None and seg_bbox[1] >= sec_iv_y - 5) or seg_bbox[1] > page_height * 0.45:
                    anchors.a_24b = _pick_better(anchors.a_24b, _sub_bbox(("24B", "MFR", "CONTROL", "NO")))

            if re.search(r"24\.?C\.?DATE|DATERECEIVEDBYMANUFACTURER|DATERECEIVEDBYMFR|^24\.?C\.?$", compact):
                anchors.a_24c = _pick_better(anchors.a_24c, _sub_bbox(("24C", "DATE", "RECEIVED")))

            if re.search(r"24\.?D\.?REPORT|REPORTSOURCE", compact):
                anchors.a_24d = _pick_better(anchors.a_24d, _sub_bbox(("24D", "REPORT", "SOURCE")))

            if re.search(r"DATEOFTHISREPORT|DATEOFREPORT", compact):
                anchors.a_date_report = _pick_better(
                    anchors.a_date_report, _sub_bbox(("DATE", "THIS", "REPORT"))
                )

            if re.search(r"25\.?A\.?REPORT|REPORTTYPE", compact):
                anchors.a_25a = _pick_better(anchors.a_25a, _sub_bbox(("25A", "REPORT", "TYPE")))

            if re.search(r"26\.?A?|NAMEANDADDRESSOFREPORTER|REPORTER|REMARKS", compact):
                if sec_iv_y is None or seg_bbox[1] >= sec_iv_y - 10:
                    if seg_bbox[0] > 250:  # Right-hand column
                        anchors.a_right_col = _pick_better(anchors.a_right_col, seg_bbox)

    # Extend 24c anchor downward if "BY MANUFACTURER" sits on the immediate next line
    if anchors.a_24c is not None:
        for line in lines:
            for seg in _cluster_line_segments(line):
                compact = _compact_upper("".join(t.text for t in seg))
                sb = _union_bbox([t.bbox for t in seg])
                if "BYMANUFACTURER" in compact or "BYMFR" in compact:
                    if 0 <= sb[1] - anchors.a_24c[3] <= 18.0 and abs(sb[0] - anchors.a_24c[0]) <= 60.0:
                        anchors.a_24c = _union_bbox([anchors.a_24c, sb])

    return anchors


def _extract_grid_lines(page: pymupdf.Page, min_y: float) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Extract horizontal and vertical vector border segments in Section IV.

    Returns:
        h_lines: list of (y, x0, x1)
        v_lines: list of (x, y0, y1)
    """
    h_lines: list[tuple[float, float, float]] = []
    v_lines: list[tuple[float, float, float]] = []

    try:
        drawings = page.get_drawings()
    except Exception:
        return h_lines, v_lines

    for d in drawings:
        rect = d.get("rect")
        if rect is not None and rect.y1 < min_y - 25:
            continue
        for item in d.get("items", []):
            op = item[0]
            if op == "l":  # line (p1, p2)
                p1, p2 = item[1], item[2]
                if abs(p1.y - p2.y) <= 1.5 and abs(p2.x - p1.x) >= 35.0:
                    h_lines.append(((p1.y + p2.y) / 2.0, min(p1.x, p2.x), max(p1.x, p2.x)))
                elif abs(p1.x - p2.x) <= 1.5 and abs(p2.y - p1.y) >= 18.0:
                    v_lines.append(((p1.x + p2.x) / 2.0, min(p1.y, p2.y), max(p1.y, p2.y)))
            elif op == "re":  # rectangle
                r = item[1]
                if r.width >= 35.0 and r.height >= 16.0:
                    h_lines.append((r.y0, r.x0, r.x1))
                    h_lines.append((r.y1, r.x0, r.x1))
                    v_lines.append((r.x0, r.y0, r.y1))
                    v_lines.append((r.x1, r.y0, r.y1))

    return h_lines, v_lines


def _snap_cell_to_vector_grid(
    anchor: BBox,
    h_lines: list[tuple[float, float, float]],
    v_lines: list[tuple[float, float, float]],
    fallback_box: BBox,
) -> BBox:
    """If vector table borders cleanly enclose the anchor label, snap the cell bbox to them."""
    if not h_lines or not v_lines:
        return fallback_box

    ax0, ay0, ax1, ay1 = anchor
    acx, acy = (ax0 + ax1) / 2.0, (ay0 + ay1) / 2.0

    # Find nearest horizontal line above anchor that spans across anchor's x center
    tops = [y for (y, lx0, lx1) in h_lines if y <= ay0 + 2.0 and lx0 - 5 <= acx <= lx1 + 5]
    # Find nearest horizontal line below anchor (must be at least 14pt below anchor top to leave room for value)
    bottoms = [y for (y, lx0, lx1) in h_lines if y >= ay1 + 4.0 and lx0 - 5 <= acx <= lx1 + 5]

    if not tops or not bottoms:
        return fallback_box

    top_y = max(tops)
    bot_y = min(bottoms)
    cell_h = bot_y - top_y
    if cell_h < 16.0 or cell_h > 140.0:
        return fallback_box

    mid_y = (top_y + bot_y) / 2.0
    lefts = [x for (x, ly0, ly1) in v_lines if x <= ax0 + 3.0 and ly0 - 5 <= mid_y <= ly1 + 5]
    rights = [x for (x, ly0, ly1) in v_lines if x >= ax1 - 3.0 and ly0 - 5 <= mid_y <= ly1 + 5]

    if not lefts or not rights:
        return fallback_box

    left_x = max(lefts)
    right_x = min(rights)
    cell_w = right_x - left_x
    if cell_w < 45.0 or cell_w > 460.0:
        return fallback_box

    return (left_x, top_y, right_x, bot_y)


def _build_cell_boxes(
    anchors: SectionIVAnchors,
    page: pymupdf.Page,
    page_w: float,
    page_h: float,
    use_vector_snap: bool = True,
) -> dict[str, Optional[BBox]]:
    """Construct spatial bounding boxes for 24b, 24c, Date of This Report, and 25a."""
    # Determine overall Section IV horizontal bounds
    left_edge_candidates = [
        b[0] for b in (anchors.a_24a, anchors.a_24c, anchors.a_date_report) if b is not None
    ]
    sec_left = max(0.0, (min(left_edge_candidates) - 8.0)) if left_edge_candidates else page_w * 0.10

    # Determine the divider between the left half (24a-25a) and right half (Reporter/Remarks)
    # In standard CIOMS, 24a-25a occupies roughly x in [14%, 55%] of page width.
    mid_col_candidates = [b[0] for b in (anchors.a_24b, anchors.a_24d, anchors.a_25a) if b is not None]
    mid_col_x = min(mid_col_candidates) - 6.0 if mid_col_candidates else (sec_left + page_w * 0.22)

    # Check if layout is actually single-column / linear (all labels aligned on same left x)
    is_linear_layout = False
    if anchors.a_24c and anchors.a_25a and abs(anchors.a_24c[0] - anchors.a_25a[0]) < 25.0:
        is_linear_layout = True
    elif anchors.a_date_report and anchors.a_25a and abs(anchors.a_date_report[0] - anchors.a_25a[0]) < 25.0:
        is_linear_layout = True

    if anchors.a_right_col is not None and anchors.a_right_col[0] > mid_col_x + 40.0:
        sec_right = anchors.a_right_col[0] - 6.0
    elif is_linear_layout:
        sec_right = page_w * 0.94
    else:
        # Estimate right border of 24b/24d/25a column based on standard symmetry:
        # width of col 2 is roughly 1.0x to 1.25x width of col 1, or at least 115pt
        col1_w = max(95.0, mid_col_x - sec_left)
        right_label_max = max(
            (b[2] for b in (anchors.a_24b, anchors.a_24d, anchors.a_25a) if b is not None),
            default=mid_col_x + col1_w,
        )
        sec_right = min(page_w * 0.96, max(mid_col_x + col1_w * 1.15, right_label_max + 28.0))

    # Estimate typical row height in Section IV
    row_gaps = []
    if anchors.a_24b and anchors.a_24d and anchors.a_24d[1] > anchors.a_24b[1] + 15:
        row_gaps.append(anchors.a_24d[1] - anchors.a_24b[1])
    if anchors.a_24c and anchors.a_date_report and anchors.a_date_report[1] > anchors.a_24c[1] + 15:
        row_gaps.append(anchors.a_date_report[1] - anchors.a_24c[1])
    if anchors.a_24d and anchors.a_25a and anchors.a_25a[1] > anchors.a_24d[1] + 15:
        row_gaps.append(anchors.a_25a[1] - anchors.a_24d[1])
    est_row_h = (sum(row_gaps) / len(row_gaps)) if row_gaps else 42.0
    est_row_h = max(24.0, min(est_row_h, 85.0))

    # Build fallback boxes from anchor geometry
    boxes: dict[str, Optional[BBox]] = {
        "24b": None,
        "24c": None,
        "date_of_report": None,
        "25a": None,
    }

    if is_linear_layout:
        # Vertical key-value list layout (each field spans full width, bounded below by next anchor)
        ordered = sorted(
            [
                (k, b)
                for k, b in (
                    ("24a", anchors.a_24a),
                    ("24b", anchors.a_24b),
                    ("24c", anchors.a_24c),
                    ("24d", anchors.a_24d),
                    ("date_of_report", anchors.a_date_report),
                    ("25a", anchors.a_25a),
                )
                if b is not None
            ],
            key=lambda item: item[1][1],
        )
        for i, (key, ab) in enumerate(ordered):
            if key not in boxes:
                continue
            next_y = ordered[i + 1][1][1] - 3.0 if i + 1 < len(ordered) else min(page_h - 10.0, ab[3] + est_row_h)
            boxes[key] = (max(0.0, ab[0] - 6.0), max(0.0, ab[1] - 4.0), sec_right, max(ab[3] + 14.0, next_y))
    else:
        # Standard 2-column Section IV grid layout
        if anchors.a_24b is not None:
            ab = anchors.a_24b
            below_ys = [b[1] for b in (anchors.a_24c, anchors.a_24d) if b is not None and b[1] > ab[1] + 10]
            y1 = (min(below_ys) - 3.0) if below_ys else min(page_h - 10.0, ab[1] + est_row_h)
            x0 = max(0.0, ab[0] - 6.0)
            # If 24b is positioned in left column, bound it on the right by mid_col_x if 24d/25a is right of it
            x1 = sec_right
            boxes["24b"] = (x0, max(0.0, ab[1] - 4.0), x1, max(ab[3] + 16.0, y1))

        if anchors.a_24c is not None:
            ab = anchors.a_24c
            y1 = (
                anchors.a_date_report[1] - 3.0
                if anchors.a_date_report is not None and anchors.a_date_report[1] > ab[1] + 10
                else min(page_h - 10.0, ab[1] + est_row_h * 1.15)
            )
            x0 = max(0.0, ab[0] - 6.0)
            right_neighbors = [
                b[0] - 4.0
                for b in (anchors.a_24d, anchors.a_25a)
                if b is not None and b[0] > ab[0] + 45.0
            ]
            x1 = min(right_neighbors) if right_neighbors else sec_right
            boxes["24c"] = (x0, max(0.0, ab[1] - 4.0), x1, max(ab[3] + 16.0, y1))

        if anchors.a_date_report is not None:
            ab = anchors.a_date_report
            y1 = min(page_h - 8.0, ab[1] + max(est_row_h * 1.15, 42.0))
            x0 = max(0.0, ab[0] - 6.0)
            right_neighbors = [
                b[0] - 4.0
                for b in (anchors.a_25a, anchors.a_24d)
                if b is not None and b[0] > ab[0] + 45.0
            ]
            x1 = min(right_neighbors) if right_neighbors else sec_right
            boxes["date_of_report"] = (x0, max(0.0, ab[1] - 4.0), x1, max(ab[3] + 16.0, y1))

        if anchors.a_25a is not None:
            ab = anchors.a_25a
            y1 = min(page_h - 8.0, ab[1] + max(est_row_h * 1.15, 42.0))
            x0 = max(0.0, ab[0] - 6.0)
            x1 = sec_right
            boxes["25a"] = (x0, max(0.0, ab[1] - 4.0), x1, max(ab[3] + 18.0, y1))

    # Refine boxes with actual PDF vector table grid lines when available (and not rotated)
    if use_vector_snap:
        min_y = min(
            (b[1] for b in (anchors.a_24a, anchors.a_24b, anchors.a_24c, anchors.a_date_report, anchors.a_25a) if b is not None),
            default=page_h * 0.5,
        )
        h_lines, v_lines = _extract_grid_lines(page, min_y=min_y)
        anchor_map = {
            "24b": anchors.a_24b,
            "24c": anchors.a_24c,
            "date_of_report": anchors.a_date_report,
            "25a": anchors.a_25a,
        }
        for key, ab in anchor_map.items():
            if ab is not None and boxes[key] is not None:
                boxes[key] = _snap_cell_to_vector_grid(ab, h_lines, v_lines, boxes[key])

    return boxes


def _tokens_in_box(tokens: list[TextToken], box: BBox, margin: float = 2.0) -> list[TextToken]:
    x0, y0, x1, y1 = box
    return [
        t
        for t in tokens
        if (x0 - margin) <= t.cx <= (x1 + margin) and (y0 - margin) <= t.cy <= (y1 + margin)
    ]


def _extract_value_from_cell(
    cell_tokens: list[TextToken],
    label_patterns: list[str],
    anchor_bbox: Optional[BBox],
) -> str:
    """Extract the non-label value text inside a cell (supports both below-label and inline 'Label: Value')."""
    if not cell_tokens:
        return ""

    # Separate AcroForm widget values first (highest trust if non-empty)
    widget_toks = [t for t in cell_tokens if t.source == "widget" and t.text.strip()]
    if widget_toks:
        widget_toks.sort(key=lambda t: (round(t.y0 / 4), t.x0))
        return " ".join(t.text.strip() for t in widget_toks).strip()

    lines = _group_tokens_into_lines(cell_tokens, y_tol=4.5)
    cleaned_lines: list[str] = []

    for line in lines:
        raw_line = " ".join(t.text for t in line).strip()
        if not raw_line:
            continue
        remainder = raw_line
        for pat in label_patterns:
            remainder = re.sub(pat, "", remainder, flags=re.IGNORECASE).strip()
        # Strip leading punctuation like ":", "-", "." left after removing label
        remainder = re.sub(r"^[\s:\-\.]+", "", remainder).strip()
        # Strip pure format hints like "(DD-MMM-YYYY)" or "(MMM-DD-YYYY)"
        remainder = re.sub(
            r"^\(?\s*(?:DD|MM|MMM|YYYY)[\s/\-\.](?:DD|MM|MMM)[\s/\-\.](?:YY|YYYY)\s*\)?$",
            "",
            remainder,
            flags=re.IGNORECASE,
        ).strip()
        if remainder:
            cleaned_lines.append(remainder)

    return " ".join(cleaned_lines).strip()


# Date validation and OCR-typo cleanup
MONTH_NAMES = r"(?:JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUN(?:E)?|JUL(?:Y)?|AUG(?:UST)?|SEP(?:T|TEMBER)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?)"

DATE_PATTERNS = [
    # 15-Jan-2026 / 15 JAN 2026 / 15/Jan/2026
    re.compile(rf"\b\d{{1,2}}[\s\-\./]+{MONTH_NAMES}[\s\-\./]+\d{{2,4}}\b", re.IGNORECASE),
    # Jan-15-2026 / Jan 15, 2026
    re.compile(rf"\b{MONTH_NAMES}[\s\-\./]+\d{{1,2}},?[\s\-\./]+\d{{2,4}}\b", re.IGNORECASE),
    # 2026-01-15 / 2026/01/15 / 2026.01.15
    re.compile(r"\b(?:19|20)\d{2}[\-\./]\d{1,2}[\-\./]\d{1,2}\b"),
    # 15/01/2026 / 01-15-2026 / 15.01.26
    re.compile(r"\b\d{1,2}[\-\./]\d{1,2}[\-\./]\d{2,4}\b"),
    # 2026-Jan-15
    re.compile(rf"\b(?:19|20)\d{{2}}[\s\-\./]+{MONTH_NAMES}[\s\-\./]+\d{{1,2}}\b", re.IGNORECASE),
    # Partial dates occasionally allowed in PV: Jan-2026 / 01/2026 / 2026
    re.compile(rf"\b{MONTH_NAMES}[\s\-\./]+(?:19|20)\d{{2}}\b", re.IGNORECASE),
    re.compile(r"\b(?:19|20)\d{2}[\-\./]\d{1,2}\b"),
]


def _clean_date_value(raw: str, is_ocr: bool = False) -> tuple[str, bool]:
    """Clean and validate a date string. Returns (cleaned_value, looks_valid)."""
    if not raw:
        return "", False
    s = re.sub(r"\s+", " ", raw).strip()
    if is_ocr:
        # Fix common OCR letter/digit confusions inside numeric parts of dates (e.g. 2O26 -> 2026)
        s = re.sub(r"(?<=\d)[Oo](?=\d)", "0", s)
        s = re.sub(r"(?<=\b)[Oo](?=\d[\-\./])", "0", s)
        s = re.sub(r"(?<=[\-\./])[Oo](?=\d)", "0", s)
        s = re.sub(r"(?<=\d)[lI](?=\d)", "1", s)

    for pat in DATE_PATTERNS:
        m = pat.search(s)
        if m:
            return m.group(0).strip(), True

    # Allow explicit unknown/NA markers in PV reports
    if re.fullmatch(r"(?:UNK|UNKNOWN|N/?A|NOT\s*AVAILABLE|NOT\s*REPORTED)", s, re.IGNORECASE):
        return s, True

    return s, False


def _clean_mfr_control_no(raw: str) -> tuple[str, bool]:
    """Clean and validate 24b. MFR CONTROL NO."""
    if not raw:
        return "", False
    s = re.sub(r"\s+", " ", raw).strip()
    # Guard against accidentally picking up adjacent labels
    compact = _compact_upper(s)
    if any(bad in compact for bad in ("DATERECEIVED", "REPORTSOURCE", "REPORTTYPE", "DATEOFTHISREPORT")):
        return "", False
    # Strip trailing/leading stray punctuation
    s = s.strip(" :;|-")
    if not s:
        return "", False
    return s, True


LABEL_PATTERNS_24B = [
    r"^\s*24\.?\s*b\.?\s*(?:(?:MFR\.?|MANUFACTURER)\s*CONTROL\s*(?:NO\.?|NUMBER|#)?\.?)?",
    r"\b(?:MFR\.?|MANUFACTURER)\s*CONTROL\s*(?:NO\.?|NUMBER|#)?\.?",
    r"^\s*CASE\s*(?:NO\.?|NUMBER|ID)\.?\s*:?",
]

LABEL_PATTERNS_24C = [
    r"^\s*24\.?\s*c\.?\s*(?:DATE\s*RECEIVED\s*(?:BY\s*(?:MANUFACTURER|MFR\.?))?)?",
    r"\bDATE\s*RECEIVED\s*(?:BY\s*(?:MANUFACTURER|MFR\.?))?",
    r"\bBY\s*(?:MANUFACTURER|MFR\.?)\b",
    r"\(\s*(?:DD|MM|MMM|YYYY)[^)]{0,15}\)",
]

LABEL_PATTERNS_DATE_REPORT = [
    r"^\s*25\.?\s*(?=DATE\b)",
    r"\bDATE\s*OF\s*THIS\s*REPORT\b",
    r"\bDATE\s*OF\s*REPORT\b",
    r"\(\s*(?:DD|MM|MMM|YYYY)[^)]{0,15}\)",
]


def _maybe_roi_ocr_field(
    page: pymupdf.Page,
    cell_box: BBox,
    anchor_bbox: Optional[BBox],
    label_patterns: list[str],
    ocr_engine: Optional[OfflineOCREngine],
) -> str:
    """For hybrid PDFs (text labels + stamped/image values), OCR just the value region if ink exists."""
    if ocr_engine is None:
        return ""
    x0, y0, x1, y1 = cell_box
    val_y0 = (anchor_bbox[3] + 1.0) if anchor_bbox is not None else (y0 + (y1 - y0) * 0.35)
    if y1 - val_y0 < 8.0:
        val_y0 = y0
    val_box = (x0 + 1.5, val_y0, x1 - 1.5, y1 - 1.5)
    if not OfflineOCREngine.has_ink_in_region(page, val_box, dpi=200, min_dark_ratio=0.01):
        return ""
    roi_tokens = ocr_engine.ocr_page(page, dpi=280, clip=val_box)
    if not roi_tokens:
        return ""
    return _extract_value_from_cell(roi_tokens, label_patterns, anchor_bbox=None)


def extract_cioms_fields(
    page: pymupdf.Page,
    detection: PageDetection,
    file_name: str,
    file_path: str,
    ocr_engine: Optional[OfflineOCREngine] = None,
) -> ExtractionResult:
    """Extract 24b, 24c, Date of This Report, and 25a Report Type from the detected CIOMS page."""
    result = ExtractionResult(
        file_name=file_name,
        file_path=file_path,
        cioms_page=(detection.page_index + 1) if detection.page_index is not None else None,
    )

    used_ocr = detection.used_ocr
    used_hybrid_ocr = False
    has_widgets = False
    rotate_deg = detection.rotation_applied

    if used_ocr:
        if ocr_engine is None:
            result.status = ExtractionStatus.UNHANDLED
            result.reasons.append("Scanned PDF requires OCR, but OCR engine is unavailable")
            return result
        # High-DPI OCR on the detected CIOMS page for crisp accuracy
        tokens = ocr_engine.ocr_page(page, dpi=240, rotate_deg=rotate_deg)
        result.method = "OCR"
    else:
        tokens, has_widgets = _extract_native_tokens(page)
        result.method = "AcroForm" if has_widgets else "Text"

    page_w = page.rect.height if rotate_deg in (90, 270) else page.rect.width
    page_h = page.rect.width if rotate_deg in (90, 270) else page.rect.height

    anchors = _find_section_iv_anchors(tokens, page_height=page_h)

    # If text layer surprisingly failed to find >=2 anchors, retry full page with OCR
    found_anchor_count = sum(
        1 for a in (anchors.a_24b, anchors.a_24c, anchors.a_date_report, anchors.a_25a) if a is not None
    )
    if not used_ocr and found_anchor_count < 2 and ocr_engine is not None:
        ocr_tokens = ocr_engine.ocr_page(page, dpi=240, rotate_deg=0)
        ocr_anchors = _find_section_iv_anchors(ocr_tokens, page_height=page_h)
        ocr_count = sum(
            1
            for a in (ocr_anchors.a_24b, ocr_anchors.a_24c, ocr_anchors.a_date_report, ocr_anchors.a_25a)
            if a is not None
        )
        if ocr_count > found_anchor_count:
            tokens = ocr_tokens
            anchors = ocr_anchors
            used_ocr = True
            found_anchor_count = ocr_count
            result.method = "OCR"

    if found_anchor_count == 0:
        result.status = ExtractionStatus.UNHANDLED
        result.reasons.append("Could not locate Section IV fields (24b, 24c, Date of Report, 25a)")
        return result

    boxes = _build_cell_boxes(
        anchors=anchors,
        page=page,
        page_w=page_w,
        page_h=page_h,
        use_vector_snap=(not used_ocr and rotate_deg == 0),
    )

    # --- 1. Field 24b: MFR CONTROL NO. ---
    if boxes["24b"] is not None:
        t_24b = _tokens_in_box(tokens, boxes["24b"])
        raw_24b = _extract_value_from_cell(t_24b, LABEL_PATTERNS_24B, anchors.a_24b)
        if not raw_24b and not used_ocr:
            raw_24b = _maybe_roi_ocr_field(page, boxes["24b"], anchors.a_24b, LABEL_PATTERNS_24B, ocr_engine)
            if raw_24b:
                used_hybrid_ocr = True
        val_24b, ok_24b = _clean_mfr_control_no(raw_24b)
        if ok_24b:
            result.mfr_control_no = val_24b
        else:
            result.reasons.append("Missing or invalid 24b MFR Control No.")
    else:
        result.reasons.append("Label 24b MFR Control No. not found")

    # --- 2. Field 24c: DATE RECEIVED BY MANUFACTURER ---
    if boxes["24c"] is not None:
        t_24c = _tokens_in_box(tokens, boxes["24c"])
        raw_24c = _extract_value_from_cell(t_24c, LABEL_PATTERNS_24C, anchors.a_24c)
        roi_used = False
        if not raw_24c and not used_ocr:
            raw_24c = _maybe_roi_ocr_field(page, boxes["24c"], anchors.a_24c, LABEL_PATTERNS_24C, ocr_engine)
            if raw_24c:
                used_hybrid_ocr = True
                roi_used = True
        val_24c, ok_24c = _clean_date_value(raw_24c, is_ocr=(used_ocr or roi_used))
        if val_24c:
            result.date_received = val_24c
        if not val_24c:
            result.reasons.append("Missing 24c Date Received by Manufacturer")
        elif not ok_24c:
            result.reasons.append(f"Unusual date format in 24c: '{val_24c}'")
    else:
        result.reasons.append("Label 24c Date Received not found")

    # --- 3. Field: DATE OF THIS REPORT ---
    if boxes["date_of_report"] is not None:
        t_dor = _tokens_in_box(tokens, boxes["date_of_report"])
        raw_dor = _extract_value_from_cell(t_dor, LABEL_PATTERNS_DATE_REPORT, anchors.a_date_report)
        roi_used = False
        if not raw_dor and not used_ocr:
            raw_dor = _maybe_roi_ocr_field(
                page, boxes["date_of_report"], anchors.a_date_report, LABEL_PATTERNS_DATE_REPORT, ocr_engine
            )
            if raw_dor:
                used_hybrid_ocr = True
                roi_used = True
        val_dor, ok_dor = _clean_date_value(raw_dor, is_ocr=(used_ocr or roi_used))
        if val_dor:
            result.date_of_report = val_dor
        if not val_dor:
            result.reasons.append("Missing Date of This Report")
        elif not ok_dor:
            result.reasons.append(f"Unusual date format in Date of This Report: '{val_dor}'")
    else:
        result.reasons.append("Label Date of This Report not found")

    # --- 4. Field 25a: REPORT TYPE ---
    if boxes["25a"] is not None:
        t_25a = _tokens_in_box(tokens, boxes["25a"])
        right_limit = (
            anchors.a_right_col[0] - 4.0
            if (anchors.a_right_col is not None and anchors.a_right_col[0] > boxes["25a"][0] + 45.0)
            else min(page_w - 6.0, boxes["25a"][2] + 55.0)
        )
        rt = detect_report_type(
            page=page,
            cell_bbox=boxes["25a"],
            cell_tokens=t_25a,
            rotate_deg=rotate_deg,
            ocr_engine=ocr_engine,
            all_tokens=tokens,
            right_limit=right_limit,
        )
        result.report_type = rt.value
        if rt.needs_review or not rt.value:
            result.reasons.append(rt.detail or "Missing or unclear 25a Report Type")
    else:
        result.reasons.append("Label 25a Report Type not found")

    if used_hybrid_ocr and result.method in ("Text", "AcroForm"):
        result.method = f"{result.method} + OCR"

    # Determine final status
    extracted_count = sum(
        1
        for v in (result.mfr_control_no, result.date_received, result.date_of_report, result.report_type)
        if v
    )
    if extracted_count == 0:
        result.status = ExtractionStatus.UNHANDLED
        if not result.reasons:
            result.reasons.append("No target fields could be extracted")
    elif result.reasons or extracted_count < 4:
        result.status = ExtractionStatus.NEEDS_REVIEW
    else:
        result.status = ExtractionStatus.OK

    return result
