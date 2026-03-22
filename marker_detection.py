"""Color sticker detection helpers for pose-assisted joint refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


Point = tuple[float, float]

MARKER_COLOR_PRESETS = {
    "neon_green": [
        ((35, 70, 70), (95, 255, 255)),
    ],
    "neon_orange": [
        ((5, 90, 90), (25, 255, 255)),
    ],
    "yellow": [
        ((18, 70, 70), (38, 255, 255)),
    ],
    "pink": [
        ((140, 70, 70), (179, 255, 255)),
    ],
    "red": [
        ((0, 70, 70), (10, 255, 255)),
        ((170, 70, 70), (179, 255, 255)),
    ],
}


@dataclass(frozen=True)
class MarkerDetectionConfig:
    enabled: bool = False
    color_preset: str = "neon_green"
    search_radius_px: int = 60
    knee_search_radius_px: int = 45
    foot_search_radius_px: int = 90
    marker_memory_weight: float = 0.65
    marker_carry_distance_px: float = 35.0
    min_blob_area_px: int = 20
    max_blob_area_px: int = 4000


def detect_marker_near_point(
    frame_bgr: np.ndarray,
    target_point: Optional[Point],
    config: MarkerDetectionConfig,
    search_radius_px: Optional[int] = None,
) -> Optional[Point]:
    if not config.enabled or target_point is None:
        return None

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = _color_mask(hsv, config.color_preset)
    if mask is None:
        return None

    mask = cv2.medianBlur(mask, 5)
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    x, y = int(round(target_point[0])), int(round(target_point[1]))
    r = max(8, int(search_radius_px if search_radius_px is not None else config.search_radius_px))
    x0 = max(0, x - r)
    y0 = max(0, y - r)
    x1 = min(frame_bgr.shape[1], x + r + 1)
    y1 = min(frame_bgr.shape[0], y + r + 1)
    if x1 <= x0 or y1 <= y0:
        return None

    roi = mask[y0:y1, x0:x1]
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_point: Optional[Point] = None
    best_score = float("inf")
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < config.min_blob_area_px or area > config.max_blob_area_px:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = x0 + (moments["m10"] / moments["m00"])
        cy = y0 + (moments["m01"] / moments["m00"])
        score = float(np.hypot(cx - target_point[0], cy - target_point[1]))
        if score < best_score:
            best_score = score
            best_point = (float(cx), float(cy))
    return best_point


def detect_marker_along_direction(
    frame_bgr: np.ndarray,
    anchor_point: Optional[Point],
    direction_point: Optional[Point],
    config: MarkerDetectionConfig,
    extension: float = 1.35,
) -> Optional[Point]:
    if not config.enabled or anchor_point is None or direction_point is None:
        return None

    vx = anchor_point[0] - direction_point[0]
    vy = anchor_point[1] - direction_point[1]
    norm = float(np.hypot(vx, vy))
    if norm <= 1e-6:
        return None

    target_point = (
        anchor_point[0] + extension * vx,
        anchor_point[1] + extension * vy,
    )
    return detect_marker_near_point(
        frame_bgr,
        target_point=target_point,
        config=config,
        search_radius_px=config.foot_search_radius_px,
    )


def _color_mask(hsv: np.ndarray, color_preset: str) -> Optional[np.ndarray]:
    ranges = MARKER_COLOR_PRESETS.get(color_preset)
    if not ranges:
        return None

    mask = None
    for lower, upper in ranges:
        current = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
        mask = current if mask is None else cv2.bitwise_or(mask, current)
    return mask
