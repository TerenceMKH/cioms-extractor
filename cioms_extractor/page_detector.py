"""Identify which page in a multi-page PDF contains the CIOMS Form I (Section IV)."""

from __future__ import annotations

import re
from typing import Optional

import pymupdf

from .models import PageDetection
from .ocr_engine import OfflineOCREngine

# Weighted marker definitions: (name, weight, regex_on_compact_uppercase)
# We match against a whitespace-stripped uppercase version of the page text so that
# both native PDFs and RapidOCR outputs (which sometimes omit spaces between words) match reliably.
SECTION_IV_MARKERS: list[tuple[str, float, str]] = [
    ("24b_mfr_ctrl", 6.0, r"24\.?B\.?MFR|MFR\.?CONTROLNO|MANUFACTURERCONTROLNO"),
    ("24c_date_recv", 6.0, r"24\.?C\.?DATERECEIVED|DATERECEIVEDBYMANUFACTURER|DATERECEIVEDBYMFR"),
    ("date_of_report", 6.0, r"DATEOFTHISREPORT|DATEOFREPORT"),
    ("25a_report_type", 6.0, r"25\.?A\.?REPORTTYPE|REPORTTYPE(?:INITIAL|FOLLOW)"),
    ("sec_iv_header", 4.0, r"IV\.?MANUFACTURERINFORMATION|MANUFACTURERINFORMATION"),
    ("24a_mfr_name", 3.0, r"24\.?A\.?NAMEANDADDRESSOFMANUFACTURER|NAMEANDADDRESSOFMANUFACTURER"),
    ("24d_report_src", 3.0, r"24\.?D\.?REPORTSOURCE|REPORTSOURCE"),
]

GENERAL_CIOMS_MARKERS: list[tuple[str, float, str]] = [
    ("cioms_title", 4.0, r"CIOMSFORM|CIOMSI\b|CIOMS-I"),
    ("suspect_adr", 4.0, r"SUSPECTADVERSEREACTIONREPORT|SUSPECTEDADVERSEREACTIONREPORT"),
    ("sec_i_reaction", 2.0, r"I\.?REACTIONINFORMATION|PATIENTINITIALS"),
    ("sec_ii_drug", 2.0, r"II\.?SUSPECTDRUG|SUSPECTDRUG\(S\)"),
    ("sec_iii_concom", 2.0, r"III\.?CONCOMITANTDRUG|CONCOMITANTDRUG\(S\)"),
]

CONTINUATION_PENALTY_RE = re.compile(
    r"ADDITIONALINFORMATION|CONTINUED|NARRATIVECONTINUES|PAGE\d+OF\d+.*CONTINUED"
)


def _compact_upper(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").upper())


def score_cioms_text(text: str) -> tuple[float, list[str], int]:
    """Score extracted page text for likelihood of being the CIOMS Form I main/Section IV page.

    Returns:
        (total_score, matched_marker_names, section_iv_hits)
    """
    compact = _compact_upper(text)
    if not compact:
        return 0.0, [], 0

    score = 0.0
    matched: list[str] = []
    sec_iv_hits = 0

    for name, weight, pattern in SECTION_IV_MARKERS:
        if re.search(pattern, compact):
            score += weight
            matched.append(name)
            sec_iv_hits += 1

    for name, weight, pattern in GENERAL_CIOMS_MARKERS:
        if re.search(pattern, compact):
            score += weight
            matched.append(name)

    # Penalize narrative continuation pages that lack Section IV fields
    if sec_iv_hits == 0 and CONTINUATION_PENALTY_RE.search(compact):
        score = max(0.0, score - 5.0)

    return score, matched, sec_iv_hits


def _page_text_with_widgets(page: pymupdf.Page) -> str:
    parts = [page.get_text("text") or ""]
    try:
        for w in page.widgets() or []:
            if w.field_value:
                parts.append(str(w.field_value))
            if w.field_name:
                parts.append(str(w.field_name))
    except Exception:
        pass
    return "\n".join(parts)


def _is_garbled_text(text: str) -> bool:
    stripped = re.sub(r"\s+", "", text or "")
    if not stripped:
        return True
    bad = sum(1 for ch in stripped if ch == "\ufffd" or ord(ch) < 32)
    return (bad / len(stripped)) > 0.20


def _page_has_large_image(page: pymupdf.Page) -> bool:
    page_area = max(1.0, page.rect.width * page.rect.height)
    try:
        for info in page.get_image_info(xrefs=False):
            bbox = info.get("bbox")
            if not bbox:
                continue
            area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            if area / page_area >= 0.25:
                return True
    except Exception:
        pass
    return len(page.get_images()) > 0


def _page_needs_ocr_candidate(page: pymupdf.Page, text: str) -> bool:
    compact_len = len(_compact_upper(text))
    if compact_len < 120:
        return True
    if _is_garbled_text(text):
        return True
    if _page_has_large_image(page):
        return True
    return False


def _infer_required_rotation(tokens: list) -> int:
    """Detect if OCR tokens are sideways (90/270) or upside-down (180) on a scanned CIOMS page.

    Returns 0 if upright, 90 or 270 if vertical text, or 180 if Section IV sits above Section I.
    """
    long_toks = [t for t in tokens if len(t.text.strip()) >= 5]
    if not long_toks:
        return 0

    vertical_count = sum(1 for t in long_toks if t.height > t.width * 1.35)
    is_vertical = (vertical_count / len(long_toks)) >= 0.45

    sec1_xs: list[float] = []
    sec4_xs: list[float] = []
    sec1_ys: list[float] = []
    sec4_ys: list[float] = []

    for t in tokens:
        c = _compact_upper(t.text)
        if any(k in c for k in ("CIOMSFORM", "SUSPECTADVERSE", "REACTIONINFORMATION", "PATIENTINITIALS")):
            sec1_xs.append(t.cx)
            sec1_ys.append(t.cy)
        if any(k in c for k in ("MANUFACTURERINFORMATION", "MFRCONTROL", "DATERECEIVED", "DATEOFTHISREPORT", "25AREPORTTYPE")):
            sec4_xs.append(t.cx)
            sec4_ys.append(t.cy)

    if is_vertical:
        # If Section IV is to the right of Section I (larger x), rotating 90 deg CW puts Section IV at bottom?
        # Wait: rotating 90 deg CW maps (x, y) -> (H - y, x), so larger x becomes larger y (bottom)!
        # Rotating 270 deg CW (90 CCW) maps (x, y) -> (y, W - x), so smaller x becomes larger y (bottom)!
        if sec1_xs and sec4_xs:
            avg1 = sum(sec1_xs) / len(sec1_xs)
            avg4 = sum(sec4_xs) / len(sec4_xs)
            return 90 if avg4 > avg1 else 270
        return 90

    # Upright text orientation check: on normal CIOMS Form I, Section IV is near the bottom (larger y than Section I)
    if sec1_ys and sec4_ys:
        if (sum(sec4_ys) / len(sec4_ys)) < (sum(sec1_ys) / len(sec1_ys)) - 50.0:
            return 180

    return 0


def detect_cioms_page(
    doc: pymupdf.Document,
    ocr_engine: Optional[OfflineOCREngine] = None,
    allow_ocr: bool = True,
    max_ocr_pages: int = 25,
) -> PageDetection:
    """Locate the CIOMS Form I page containing Section IV in a PDF document.

    Fast text-layer pass runs first. Only falls back to offline OCR if no page
    has sufficient Section IV markers in the PDF text layer.
    """
    num_pages = len(doc)
    if num_pages == 0:
        return PageDetection(page_index=None, score=0.0, reason="PDF has 0 pages")

    # Pass 1: Fast native text layer scan across all pages
    best_idx: Optional[int] = None
    best_score = 0.0
    best_markers: list[str] = []
    best_sec_iv = 0
    page_texts: list[str] = []

    for idx in range(num_pages):
        page = doc[idx]
        txt = _page_text_with_widgets(page)
        page_texts.append(txt)
        score, markers, sec_iv_hits = score_cioms_text(txt)
        # Prefer pages with more Section IV hits, breaking ties by total score
        if (sec_iv_hits, score) > (best_sec_iv, best_score):
            best_idx = idx
            best_score = score
            best_markers = markers
            best_sec_iv = sec_iv_hits

    # Strong text-layer match: at least 2 Section IV markers and score >= 12
    if best_idx is not None and best_sec_iv >= 2 and best_score >= 12.0:
        return PageDetection(
            page_index=best_idx,
            score=best_score,
            used_ocr=False,
            matched_markers=best_markers,
        )

    # Pass 2: Offline OCR fallback for scanned / image-only / garbled-font pages
    if allow_ocr and ocr_engine is not None:
        candidate_indices = [
            i for i in range(num_pages) if _page_needs_ocr_candidate(doc[i], page_texts[i])
        ]
        # Cap OCR page count to protect against scanning 200-page non-CIOMS books
        candidate_indices = candidate_indices[:max_ocr_pages]

        ocr_best_idx: Optional[int] = None
        ocr_best_score = 0.0
        ocr_best_markers: list[str] = []
        ocr_best_sec_iv = 0
        ocr_best_rot = 0

        for idx in candidate_indices:
            page = doc[idx]
            tokens = ocr_engine.ocr_page(page, dpi=160, rotate_deg=0)
            ocr_text = " ".join(t.text for t in tokens)
            score, markers, sec_iv_hits = score_cioms_text(ocr_text)
            rot = _infer_required_rotation(tokens) if sec_iv_hits >= 1 else 0
            if (sec_iv_hits, score) > (ocr_best_sec_iv, ocr_best_score):
                ocr_best_idx = idx
                ocr_best_score = score
                ocr_best_markers = markers
                ocr_best_sec_iv = sec_iv_hits
                ocr_best_rot = rot
            # Early stop on unambiguous match
            if ocr_best_sec_iv >= 3 and ocr_best_score >= 20.0:
                break

        # If 0-degree OCR failed to find CIOMS on scanned pages, try rotations (90, 270, 180)
        if ocr_best_sec_iv < 2 and candidate_indices:
            for idx in candidate_indices[:5]:
                page = doc[idx]
                for rot in (90, 270, 180):
                    tokens = ocr_engine.ocr_page(page, dpi=150, rotate_deg=rot)
                    ocr_text = " ".join(t.text for t in tokens)
                    score, markers, sec_iv_hits = score_cioms_text(ocr_text)
                    if (sec_iv_hits, score) > (ocr_best_sec_iv, ocr_best_score):
                        ocr_best_idx = idx
                        ocr_best_score = score
                        ocr_best_markers = markers
                        ocr_best_sec_iv = sec_iv_hits
                        ocr_best_rot = rot
                    if ocr_best_sec_iv >= 3 and ocr_best_score >= 18.0:
                        break
                if ocr_best_sec_iv >= 3 and ocr_best_score >= 18.0:
                    break

        if ocr_best_idx is not None and ocr_best_sec_iv >= 2 and ocr_best_score >= 10.0:
            return PageDetection(
                page_index=ocr_best_idx,
                score=ocr_best_score,
                used_ocr=True,
                rotation_applied=ocr_best_rot,
                matched_markers=ocr_best_markers,
            )

        if ocr_best_idx is not None and ocr_best_score >= 12.0 and ocr_best_score > best_score:
            return PageDetection(
                page_index=ocr_best_idx,
                score=ocr_best_score,
                used_ocr=True,
                rotation_applied=ocr_best_rot,
                matched_markers=ocr_best_markers,
            )

    # Weak text-layer fallback (e.g., non-standard CIOMS with only 1 Section IV anchor + CIOMS title)
    if best_idx is not None and best_score >= 10.0 and best_sec_iv >= 1:
        return PageDetection(
            page_index=best_idx,
            score=best_score,
            used_ocr=False,
            matched_markers=best_markers,
        )

    return PageDetection(
        page_index=None,
        score=max(best_score, 0.0),
        used_ocr=False,
        reason="CIOMS Form I page not found",
    )
