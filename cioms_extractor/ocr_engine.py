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


_SHARED_OCR: Optional[OfflineOCREngine] = None


def get_ocr_engine() -> OfflineOCREngine:
    """Return process-wide shared offline OCR engine instance."""
    global _SHARED_OCR
    if _SHARED_OCR is None:
        _SHARED_OCR = OfflineOCREngine()
    return _SHARED_OCR
