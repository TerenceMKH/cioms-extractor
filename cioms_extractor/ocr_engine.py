"""Offline OCR engine backed by RapidOCR (ONNX Runtime) and PyMuPDF rendering."""

from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np
import pymupdf

from .models import BBox, TextToken


class OfflineOCREngine:
    """Lazy-initialized, thread-safe, 100% offline OCR wrapper around RapidOCR."""

    def __init__(self) -> None:
        self._engine = None
        self._lock = threading.Lock()
        self._init_error: Optional[str] = None

    def _ensure_loaded(self):
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is not None:
                return self._engine
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
            except Exception as exc:  # pragma: no cover
                self._init_error = f"Offline OCR engine failed to initialize: {exc}"
                raise RuntimeError(self._init_error) from exc
            return self._engine

    @staticmethod
    def render_page_rgb(
        page: pymupdf.Page,
        dpi: int = 220,
        clip: Optional[BBox] = None,
        rotate_deg: int = 0,
    ) -> tuple[np.ndarray, float, float, float, float]:
        """Render a PDF page (or clipped region) into an RGB numpy array.

        Returns:
            (rgb_image, scale_x, scale_y, origin_x, origin_y)
            where pdf_x = origin_x + pixel_x / scale_x
                  pdf_y = origin_y + pixel_y / scale_y
        """
        clip_rect = pymupdf.Rect(clip) if clip is not None else page.rect
        # Clamp clip_rect inside page.rect
        clip_rect = clip_rect & page.rect
        if clip_rect.is_empty or clip_rect.width < 1 or clip_rect.height < 1:
            return np.zeros((1, 1, 3), dtype=np.uint8), 1.0, 1.0, clip_rect.x0, clip_rect.y0

        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, clip=clip_rect, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif pix.n == 4:
            img = img[:, :, :3].copy()
        else:
            img = img.copy()

        if rotate_deg == 90:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif rotate_deg == 180:
            img = cv2.rotate(img, cv2.ROTATE_180)
        elif rotate_deg == 270:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

        scale_x = img.shape[1] / clip_rect.width if rotate_deg in (0, 180) else img.shape[1] / clip_rect.height
        scale_y = img.shape[0] / clip_rect.height if rotate_deg in (0, 180) else img.shape[0] / clip_rect.width
        return img, scale_x, scale_y, clip_rect.x0, clip_rect.y0

    def ocr_image(self, rgb_img: np.ndarray) -> list[tuple[list[list[float]], str, float]]:
        """Run RapidOCR on an RGB numpy image."""
        if rgb_img.size == 0 or rgb_img.shape[0] < 4 or rgb_img.shape[1] < 4:
            return []
        engine = self._ensure_loaded()
        # RapidOCR expects BGR or RGB (OpenCV convention is BGR; for monochrome/docs both work well,
        # convert RGB -> BGR for consistency with cv2).
        bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        results, _ = engine(bgr)
        if not results:
            return []
        parsed = []
        for item in results:
            box, text, score = item[0], item[1], float(item[2])
            if text and text.strip():
                parsed.append((box, text.strip(), score))
        return parsed

    def ocr_page(
        self,
        page: pymupdf.Page,
        dpi: int = 220,
        clip: Optional[BBox] = None,
        rotate_deg: int = 0,
    ) -> list[TextToken]:
        """Run offline OCR on a page or clip region and map boxes back to PDF point coordinates."""
        img, scale_x, scale_y, ox, oy = self.render_page_rgb(
            page, dpi=dpi, clip=clip, rotate_deg=rotate_deg
        )
        raw = self.ocr_image(img)
        tokens: list[TextToken] = []
        for box, text, score in raw:
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            x0 = ox + min(xs) / scale_x
            y0 = oy + min(ys) / scale_y
            x1 = ox + max(xs) / scale_x
            y1 = oy + max(ys) / scale_y
            tokens.append(
                TextToken(
                    text=text,
                    bbox=(x0, y0, x1, y1),
                    source="ocr",
                    confidence=score,
                )
            )
        return tokens

    @staticmethod
    def has_ink_in_region(
        page: pymupdf.Page,
        bbox: BBox,
        dpi: int = 180,
        dark_threshold: int = 195,
        min_dark_ratio: float = 0.008,
    ) -> bool:
        """Check whether a PDF region contains visible dark ink (useful for hybrid/stamped PDFs).

        Insets the region slightly to ignore surrounding table border lines.
        """
        x0, y0, x1, y1 = bbox
        w, h = x1 - x0, y1 - y0
        if w < 6 or h < 6:
            return False
        pad_x = min(3.0, w * 0.08)
        pad_y = min(2.5, h * 0.12)
        inner = (x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y)
        img, _, _, _, _ = OfflineOCREngine.render_page_rgb(page, dpi=dpi, clip=inner)
        if img.size == 0:
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        dark_ratio = float(np.mean(gray < dark_threshold))
        return dark_ratio >= min_dark_ratio

    def ocr_small_roi(
        self,
        page: pymupdf.Page,
        bbox: BBox,
        dpi: int = 300,
        rotate_deg: int = 0,
    ) -> list[str]:
        """Run high-accuracy OCR on a small ROI (e.g., an isolated 1-3 digit follow-up number).

        Upscales and adds generous white padding so PP-OCRv4 detects isolated single characters,
        falling back to recognition-only mode on the tight ink crop if detection skips a tiny digit.
        """
        x0, y0, x1, y1 = bbox
        if x1 - x0 < 4.0 or y1 - y0 < 4.0:
            return []

        if rotate_deg != 0:
            full_img, sx, sy, ox, oy = self.render_page_rgb(
                page, dpi=dpi, clip=None, rotate_deg=rotate_deg
            )
            px0 = max(0, int((x0 - ox) * sx))
            px1 = min(full_img.shape[1], int((x1 - ox) * sx))
            py0 = max(0, int((y0 - oy) * sy))
            py1 = min(full_img.shape[0], int((y1 - oy) * sy))
            if px1 - px0 < 6 or py1 - py0 < 6:
                return []
            img = full_img[py0:py1, px0:px1].copy()
        else:
            img, _, _, _, _ = self.render_page_rgb(page, dpi=dpi, clip=bbox)

        if img.size == 0 or img.shape[0] < 6 or img.shape[1] < 6:
            return []

        # Trim 3px on each side to drop any touching cell border, then verify dark ink exists
        if img.shape[0] > 12 and img.shape[1] > 12:
            img = img[3:-3, 3:-3]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        dark_mask = gray < 195
        if float(np.mean(dark_mask)) < 0.008:
            return []

        # Remove thin horizontal/vertical table border lines or underlines inside the crop
        clean_img = img.copy()
        row_ratios = np.mean(dark_mask, axis=1)
        col_ratios = np.mean(dark_mask, axis=0)
        for r_idx in np.where(row_ratios > 0.60)[0]:
            clean_img[max(0, r_idx - 1) : r_idx + 2, :] = 255
        for c_idx in np.where(col_ratios > 0.60)[0]:
            clean_img[:, max(0, c_idx - 1) : c_idx + 2] = 255

        # Re-check remaining dark ink after removing border lines
        clean_gray = cv2.cvtColor(clean_img, cv2.COLOR_RGB2GRAY)
        ys, xs = np.where(clean_gray < 195)
        if len(xs) < 10:
            return []

        ink_w = int(xs.max() - xs.min() + 1)
        ink_h = int(ys.max() - ys.min() + 1)
        # Reject pure thin vertical/horizontal border remnants
        if ink_w < 3 or ink_h < 6 or (ink_h / float(ink_w) > 6.5 and ink_w <= 4):
            return []

        # Upscale 2x + add generous white padding for crisp PP-OCR detection
        upscaled = cv2.resize(clean_img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(
            upscaled, 28, 28, 28, 28, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        raw = self.ocr_image(padded)
        texts = [t for (_, t, score) in raw if score >= 0.55]
        if texts:
            return texts

        # Fallback: tight crop around dark ink pixels + recognition-only mode (use_det=False)
        iy0, iy1 = max(0, int(ys.min()) - 3), min(clean_img.shape[0], int(ys.max()) + 4)
        ix0, ix1 = max(0, int(xs.min()) - 3), min(clean_img.shape[1], int(xs.max()) + 4)
        tight = clean_img[iy0:iy1, ix0:ix1]
        if tight.size == 0 or tight.shape[0] < 6 or tight.shape[1] < 4:
            return []
        tight_up = cv2.resize(tight, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        tight_pad = cv2.copyMakeBorder(
            tight_up, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        engine = self._ensure_loaded()
        bgr = cv2.cvtColor(tight_pad, cv2.COLOR_RGB2BGR)
        rec_res, _ = engine(bgr, use_det=False, use_cls=False, use_rec=True)
        if rec_res:
            out_texts: list[str] = []
            for item in rec_res:
                if len(item) >= 2 and float(item[1]) >= 0.72 and str(item[0]).strip():
                    out_texts.append(str(item[0]).strip())
            return out_texts
        return []


_SHARED_OCR: Optional[OfflineOCREngine] = None


def get_ocr_engine() -> OfflineOCREngine:
    """Return process-wide shared offline OCR engine instance."""
    global _SHARED_OCR
    if _SHARED_OCR is None:
        _SHARED_OCR = OfflineOCREngine()
    return _SHARED_OCR
