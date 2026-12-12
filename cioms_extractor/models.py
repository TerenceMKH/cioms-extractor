"""Data models for CIOMS Form I extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

BBox = Tuple[float, float, float, float]  # (x0, y0, x1, y1) in PDF page points


class ExtractionStatus(str, Enum):
    OK = "OK"
    NEEDS_REVIEW = "Needs Review"
    UNHANDLED = "Unhandled"


@dataclass
class TextToken:
    """Unified text token in PDF page coordinate space (works for text layer, AcroForm, and OCR)."""

    text: str
    bbox: BBox
    source: str = "text"  # "text", "widget", "ocr"
    font_name: str = ""
    confidence: float = 1.0

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])


@dataclass
class PageDetection:
    """Result of identifying which page in a PDF is the CIOMS Form I page."""

    page_index: Optional[int]  # 0-based index, None if not found
    score: float
    used_ocr: bool = False
    rotation_applied: int = 0  # Extra degrees (0, 90, 180, 270) if image was rotated
    matched_markers: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class ExtractionResult:
    """Full extraction result for a single PDF file."""

    file_name: str
    file_path: str
    mfr_control_no: str = ""  # 24b. MFR CONTROL NO.
    date_received: str = ""  # 24c. DATE RECEIVED BY MANUFACTURER
    date_of_report: str = ""  # DATE OF THIS REPORT
    report_type: str = ""  # 25a. REPORT TYPE (e.g., "Initial", "Follow-up", "Follow-up 2")
    cioms_page: Optional[int] = None  # 1-based page number for user display
    method: str = ""  # "Text", "AcroForm", "OCR", "Text + OCR"
    status: ExtractionStatus = ExtractionStatus.UNHANDLED
    reasons: list[str] = field(default_factory=list)

    @property
    def reason_text(self) -> str:
        return "; ".join(self.reasons)

    def missing_fields(self) -> list[str]:
        missing = []
        if not self.mfr_control_no:
            missing.append("24b MFR Control No.")
        if not self.date_received:
            missing.append("24c Date Received")
        if not self.date_of_report:
            missing.append("Date of This Report")
        if not self.report_type:
            missing.append("25a Report Type")
        return missing
