"""Session-local face assignments for pages containing many panels.

Page state keeps detections and a pixel fingerprint, never a second full-size
image. Selection helpers are model-independent and return new assignment maps
so edits to one page or an earlier UI state cannot leak into another.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:
    from .engine import FaceRecord


SLOTS = ("A", "B", "C", "D")
# RGB colors shared by the page overlay and the assignment controls.
SLOT_COLORS = {"A": (24, 181, 131), "B": (55, 129, 246),
               "C": (224, 108, 32), "D": (173, 86, 222)}
KEEP_COLOR = (155, 163, 177)


def _check_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError("The page must be a non-empty uint8 BGR image.")


def image_fingerprint(image: np.ndarray) -> str:
    """Hash decoded pixels, including dimensions, without retaining an image."""
    _check_image(image)
    digest = hashlib.sha256(str(image.shape).encode("ascii"))
    digest.update(memoryview(np.ascontiguousarray(image)).cast("B"))
    return digest.hexdigest()


@dataclass
class PageSelection:
    path: str
    fingerprint: str
    image_shape: tuple[int, int, int]
    records: list[FaceRecord]
    assignments: dict[int, str] = field(default_factory=dict)
    face_options: dict[int, dict] = field(default_factory=dict)

    def validate_image(self, image: np.ndarray) -> None:
        """Reject a changed page before using its previously selected faces."""
        _check_image(image)
        if tuple(image.shape) != tuple(self.image_shape) or image_fingerprint(image) != self.fingerprint:
            raise ValueError("This page changed after its faces were selected. Scan the page again before swapping.")


def make_page_selection(path, image: np.ndarray, records) -> PageSelection:
    _check_image(image)
    return PageSelection(str(path), image_fingerprint(image), tuple(image.shape), list(records))


def _slot(slot) -> str | None:
    value = str(slot or "Keep").strip()
    if value in ("", "Keep"):
        return None
    if value.startswith("Person "):
        value = value.removeprefix("Person ")
    if value not in SLOTS:
        raise ValueError("Choose Keep or a reference person A–D.")
    return value


def _face_index(page: PageSelection, index) -> int:
    if isinstance(index, bool):
        raise ValueError("Choose a detected face index.")
    try:
        number = int(index)
        if float(index) != number:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Choose a detected face index.") from exc
    if not 0 <= number < len(page.records):
        raise ValueError(f"Face {number} is outside this page's {len(page.records)} detected faces.")
    return number


def face_at(page: PageSelection, x, y, tolerance=6) -> int | None:
    """Choose the smallest face containing a point in original page pixels.

    Exact box hits take precedence over the small boundary tolerance, so an
    adjacent face cannot steal a click that is already inside its neighbor.
    """
    try:
        x, y = float(x), float(y)
        tolerance = max(0.0, float(tolerance))
    except (TypeError, ValueError, OverflowError):
        return None
    h, w = page.image_shape[:2]
    if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x < w or not 0 <= y < h:
        return None
    for padding in (0, tolerance):
        hits = []
        for index, record in enumerate(page.records):
            x1, y1, x2, y2 = record.bbox
            if x2 <= x1 or y2 <= y1:
                continue
            if x1 - padding <= x <= x2 + padding and y1 - padding <= y <= y2 + padding:
                hits.append(((x2 - x1) * (y2 - y1), index))
        if hits:
            return min(hits)[1]
    return None


def _validated_options(options) -> dict:
    options = dict(options or {})
    unknown = set(options) - {"strength", "mouth_mode", "eye_mode"}
    if unknown:
        raise ValueError("Unsupported per-face controls: " + ", ".join(sorted(unknown)))
    if "strength" in options:
        try:
            strength = float(options["strength"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Swap strength must be between 0 and 1.") from exc
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Swap strength must be between 0 and 1.")
        options["strength"] = strength
    if "mouth_mode" in options and options["mouth_mode"] not in ("swap_lips_keep_teeth", "keep_target_mouth", "swap_mouth"):
        raise ValueError("Choose a supported per-face mouth mode or use the global setting.")
    if "eye_mode" in options and options["eye_mode"] not in ("swap", "keep_target_eyes"):
        raise ValueError("Choose a supported per-face eye mode or use the global setting.")
    return options


def assign_faces(page: PageSelection, indices, slot, options=None) -> PageSelection:
    """Assign an arbitrary subset to one person, or Keep to remove them."""
    person = _slot(slot)
    options = _validated_options(options) if person is not None else {}
    checked = [_face_index(page, index) for index in indices]
    assignments = dict(page.assignments)
    face_options = {index: dict(value) for index, value in page.face_options.items()}
    for index in checked:
        if person is None:
            assignments.pop(index, None)
            face_options.pop(index, None)
        else:
            assignments[index] = person
            face_options[index] = dict(options)
    return replace(page, assignments=assignments, face_options=face_options)


def click_face(page: PageSelection, x, y, slot, options=None) -> tuple[PageSelection, int | None]:
    """Click to assign; clicking the same person again returns that face to Keep."""
    person = _slot(slot)
    index = face_at(page, x, y)
    if index is None:
        return page, None
    if person is None or page.assignments.get(index) == person:
        return assign_faces(page, [index], "Keep"), index
    return assign_faces(page, [index], person, options), index


def clear_assignments(page: PageSelection) -> PageSelection:
    return replace(page, assignments={}, face_options={})


def selection_summary(page: PageSelection) -> str:
    counts = Counter(page.assignments.values())
    details = [f"Person {slot}: {counts[slot]}" for slot in SLOTS if counts[slot]]
    kept = len(page.records) - len(page.assignments)
    prefix = f"{len(page.assignments)} of {len(page.records)} faces selected"
    return " · ".join([prefix] + details + [f"{kept} kept"])


def assignment_rows(page: PageSelection) -> list[list[int | str]]:
    return [[index, f"Person {page.assignments[index]}" if index in page.assignments else "Keep"]
            for index in range(len(page.records))]


def preview_dimensions(page: PageSelection, max_side=1600) -> tuple[int, int]:
    h, w = page.image_shape[:2]
    if max_side is None:
        return w, h
    if not isinstance(max_side, (int, float)) or not math.isfinite(max_side) or max_side < 1:
        raise ValueError("Preview size must be a positive number or None.")
    scale = min(1.0, float(max_side) / max(h, w))
    return max(1, round(w * scale)), max(1, round(h * scale))


def preview_scale(page: PageSelection, max_side=1600) -> tuple[float, float]:
    width, height = preview_dimensions(page, max_side)
    return width / page.image_shape[1], height / page.image_shape[0]


def render_page(image: np.ndarray, page: PageSelection, max_side=1600) -> Image.Image:
    """Render a bounded RGB preview; no header or border shifts click positions."""
    _check_image(image)
    if tuple(image.shape) != tuple(page.image_shape):
        raise ValueError("The preview image dimensions do not match the scanned page.")
    width, height = preview_dimensions(page, max_side)
    sx, sy = width / image.shape[1], height / image.shape[0]
    preview = image if (width, height) == (image.shape[1], image.shape[0]) else cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    canvas = Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    font_size = max(12, min(20, round(max(width, height) / 85)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    stroke = max(2, round(max(width, height) / 650))
    for index, record in enumerate(page.records):
        x1, y1, x2, y2 = record.bbox
        x1, y1 = max(0, min(width - 1, round(x1 * sx))), max(0, min(height - 1, round(y1 * sy)))
        x2, y2 = max(0, min(width - 1, round(x2 * sx))), max(0, min(height - 1, round(y2 * sy)))
        if x2 <= x1 or y2 <= y1:
            continue
        slot = page.assignments.get(index)
        color = SLOT_COLORS.get(slot, KEEP_COLOR)
        label = f"{index} · {slot or 'Keep'}"
        bounds = draw.textbbox((0, 0), label, font=font)
        label_w, label_h = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
        label_x = min(x1, max(0, width - label_w))
        label_y = max(0, y1 - label_h)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
        draw.rectangle((label_x, label_y, min(width, label_x + label_w), min(height, label_y + label_h)), fill=color)
        draw.text((label_x + 4, label_y + 3 - bounds[1]), label, fill=(8, 16, 28), font=font)
    return canvas


def face_thumbnails(image: np.ndarray, page: PageSelection, size=128) -> list[tuple[Image.Image, str]]:
    """Small crops for an alternate face-strip picker; indices stay unchanged."""
    _check_image(image)
    if tuple(image.shape) != tuple(page.image_shape):
        raise ValueError("The thumbnail image dimensions do not match the scanned page.")
    if not isinstance(size, int) or size < 1:
        raise ValueError("Thumbnail size must be a positive integer.")
    h, w = image.shape[:2]
    thumbnails = []
    for index, record in enumerate(page.records):
        x1, y1, x2, y2 = record.bbox
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
        crop = image[y1:y2, x1:x2]
        if not crop.size:
            # A placeholder retains the source index even for malformed boxes.
            crop = np.zeros((size, size, 3), np.uint8)
        scale = min(1.0, size / max(crop.shape[:2]))
        if scale < 1:
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        slot = page.assignments.get(index)
        caption = f"Face {index} · Person {slot}" if slot else f"Face {index} · Keep"
        thumbnails.append((Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), caption))
    return thumbnails
