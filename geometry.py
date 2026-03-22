"""Geometry utilities used for bike fitting metrics."""

from __future__ import annotations

from typing import Optional

import numpy as np


Point = tuple[float, float]


def _is_valid_point(point: Optional[Point]) -> bool:
    if point is None:
        return False
    x, y = point
    return np.isfinite(x) and np.isfinite(y)


def angle_abc_deg(a: Optional[Point], b: Optional[Point], c: Optional[Point]) -> float:
    """Returns angle ABC in degrees, or NaN when invalid."""
    if not (_is_valid_point(a) and _is_valid_point(b) and _is_valid_point(c)):
        return float("nan")

    va = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
    vc = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)

    norm_va = np.linalg.norm(va)
    norm_vc = np.linalg.norm(vc)
    if norm_va <= 1e-9 or norm_vc <= 1e-9:
        return float("nan")

    cos_theta = np.dot(va, vc) / (norm_va * norm_vc)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def line_angle_to_horizontal_deg(p1: Optional[Point], p2: Optional[Point]) -> float:
    """Returns absolute line angle w.r.t. horizontal axis in degrees, or NaN."""
    if not (_is_valid_point(p1) and _is_valid_point(p2)):
        return float("nan")

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    if abs(dx) <= 1e-9 and abs(dy) <= 1e-9:
        return float("nan")
    return float(abs(np.degrees(np.arctan2(dy, dx))))


def distance_px(p1: Optional[Point], p2: Optional[Point]) -> float:
    """Returns Euclidean distance in pixels, or NaN."""
    if not (_is_valid_point(p1) and _is_valid_point(p2)):
        return float("nan")
    return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))


def horizontal_offset_px(p1: Optional[Point], p2: Optional[Point]) -> float:
    """Returns signed horizontal offset p1.x - p2.x in pixels, or NaN."""
    if not (_is_valid_point(p1) and _is_valid_point(p2)):
        return float("nan")
    return float(p1[0] - p2[0])


def px_to_mm(px_value: float, mm_per_px: float) -> float:
    """Converts a scalar pixel measurement to millimeters, or NaN."""
    if not np.isfinite(px_value) or not np.isfinite(mm_per_px) or mm_per_px <= 0:
        return float("nan")
    return float(px_value * mm_per_px)


def distance_mm(
    p1: Optional[Point],
    p2: Optional[Point],
    mm_per_px_x: float,
    mm_per_px_y: float,
) -> float:
    """Returns Euclidean distance in millimeters using anisotropic pixel scales, or NaN."""
    if not (_is_valid_point(p1) and _is_valid_point(p2)):
        return float("nan")
    if not np.isfinite(mm_per_px_x) or not np.isfinite(mm_per_px_y) or mm_per_px_x <= 0 or mm_per_px_y <= 0:
        return float("nan")
    dx_mm = (p2[0] - p1[0]) * mm_per_px_x
    dy_mm = (p2[1] - p1[1]) * mm_per_px_y
    return float(np.hypot(dx_mm, dy_mm))


def estimate_mm_per_px_from_camera(
    frame_width_px: int,
    frame_height_px: int,
    camera_distance_mm: float,
    focal_length_equiv_mm: float,
    reference_sensor_width_mm: float = 36.0,
    reference_sensor_height_mm: float = 24.0,
) -> tuple[float, float]:
    """Estimates x/y millimeters-per-pixel at the bike plane from distance and 35mm-equivalent focal length."""
    if (
        frame_width_px <= 0
        or frame_height_px <= 0
        or not np.isfinite(camera_distance_mm)
        or camera_distance_mm <= 0
        or not np.isfinite(focal_length_equiv_mm)
        or focal_length_equiv_mm <= 0
    ):
        return float("nan"), float("nan")

    scene_width_mm = camera_distance_mm * reference_sensor_width_mm / focal_length_equiv_mm
    scene_height_mm = camera_distance_mm * reference_sensor_height_mm / focal_length_equiv_mm
    return float(scene_width_mm / frame_width_px), float(scene_height_mm / frame_height_px)
