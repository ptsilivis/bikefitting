"""Drawing helpers for overlays in annotated bike-fit output video."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from config import DrawConfig
from mediapipe_compat import try_get_mediapipe_solutions

mp_solutions = try_get_mediapipe_solutions()
mp_drawing = mp_solutions.drawing_utils if mp_solutions else None
mp_pose = mp_solutions.pose if mp_solutions else None


def draw_pose_skeleton(frame_bgr: np.ndarray, raw_landmarks: Optional[object], cfg: DrawConfig) -> None:
    if raw_landmarks is None or mp_drawing is None or mp_pose is None:
        return
    mp_drawing.draw_landmarks(
        frame_bgr,
        raw_landmarks,
        mp_pose.POSE_CONNECTIONS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(
            color=cfg.skeleton_color_bgr,
            thickness=cfg.skeleton_thickness,
            circle_radius=cfg.skeleton_circle_radius,
        ),
        connection_drawing_spec=mp_drawing.DrawingSpec(
            color=cfg.skeleton_color_bgr,
            thickness=cfg.skeleton_thickness,
        ),
    )


def draw_joint_chain(
    frame_bgr: np.ndarray,
    joints: dict[str, tuple[float, float]],
    chain: tuple[str, ...],
    color: tuple[int, int, int],
    cfg: DrawConfig,
) -> None:
    chain_points = [joints.get(name) for name in chain]
    if any(point is None for point in chain_points):
        return

    for i in range(len(chain_points) - 1):
        p1 = _to_int_xy(chain_points[i])
        p2 = _to_int_xy(chain_points[i + 1])
        cv2.line(frame_bgr, p1, p2, color, cfg.line_thickness)

    for p in chain_points:
        cv2.circle(frame_bgr, _to_int_xy(p), cfg.point_radius, color, -1)


def draw_text(
    frame_bgr: np.ndarray,
    text: str,
    origin_xy: tuple[int, int],
    color: tuple[int, int, int],
    cfg: DrawConfig,
) -> None:
    cv2.putText(
        frame_bgr,
        text,
        origin_xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        cfg.font_scale,
        color,
        cfg.font_thickness,
        cv2.LINE_AA,
    )


def draw_metric_near_joint(
    frame_bgr: np.ndarray,
    label: str,
    value: float,
    joint_pt: Optional[tuple[float, float]],
    color: tuple[int, int, int],
    cfg: DrawConfig,
) -> None:
    if joint_pt is None or np.isnan(value):
        return
    text = f"{label}: {value:.1f}"
    x, y = _to_int_xy(joint_pt)
    draw_text(frame_bgr, text, (x + 10, y - 10), color, cfg)


def draw_angle_arc(
    frame_bgr: np.ndarray,
    a: Optional[tuple[float, float]],
    b: Optional[tuple[float, float]],
    c: Optional[tuple[float, float]],
    color: tuple[int, int, int],
    cfg: DrawConfig,
) -> None:
    if a is None or b is None or c is None:
        return

    va = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
    vc = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)
    if np.linalg.norm(va) <= 1e-6 or np.linalg.norm(vc) <= 1e-6:
        return

    ang1 = float(np.arctan2(va[1], va[0]))
    ang2 = float(np.arctan2(vc[1], vc[0]))
    diff = (ang2 - ang1 + np.pi) % (2 * np.pi) - np.pi

    radius = max(8, int(round(20 * cfg.font_scale)))
    steps = 24
    angles = np.linspace(ang1, ang1 + diff, steps)
    pts = []
    for ang in angles:
        x = b[0] + radius * np.cos(ang)
        y = b[1] + radius * np.sin(ang)
        pts.append(_to_int_xy((x, y)))
    if len(pts) >= 2:
        cv2.polylines(frame_bgr, [np.array(pts, dtype=np.int32)], False, color, max(1, cfg.line_thickness))


def draw_metrics_panel(
    frame_bgr: np.ndarray,
    lines: list[str] | list[tuple[str, tuple[int, int, int]]],
    origin_xy: tuple[int, int],
    cfg: DrawConfig,
    text_color: Optional[tuple[int, int, int]] = None,
) -> None:
    if not lines:
        return
    x0, y0 = origin_xy
    text_color = text_color or cfg.text_color_bgr
    pad = max(6, int(round(8 * cfg.font_scale)))
    line_gap = max(16, int(round(24 * cfg.font_scale)))

    max_w = 0
    normalized_lines: list[tuple[str, tuple[int, int, int]]] = []
    for line in lines:
        if isinstance(line, tuple):
            normalized_lines.append(line)
        else:
            normalized_lines.append((line, text_color))

    for line, _ in normalized_lines:
        (w, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, cfg.font_scale, cfg.font_thickness)
        max_w = max(max_w, w)

    panel_w = max_w + 2 * pad
    panel_h = line_gap * len(lines) + 2 * pad
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.5, frame_bgr, 0.5, 0, frame_bgr)

    y = y0 + pad + line_gap - 6
    for line, line_color in normalized_lines:
        draw_text(frame_bgr, line, (x0 + pad, y), line_color, cfg)
        y += line_gap


def draw_vertical_plumb_line(
    frame_bgr: np.ndarray,
    point: Optional[tuple[float, float]],
    color: tuple[int, int, int],
    cfg: DrawConfig,
) -> None:
    if point is None:
        return
    x, _ = _to_int_xy(point)
    h = frame_bgr.shape[0]
    cv2.line(frame_bgr, (x, 0), (x, h - 1), color, max(1, cfg.line_thickness))


def draw_reference_point(
    frame_bgr: np.ndarray,
    point: tuple[float, float],
    label: str,
    color: tuple[int, int, int],
    cfg: DrawConfig,
) -> None:
    x, y = _to_int_xy(point)
    cv2.circle(frame_bgr, (x, y), max(4, cfg.point_radius), color, -1)
    draw_text(frame_bgr, label, (x + 8, y - 8), color, cfg)


def draw_marker_highlight(
    frame_bgr: np.ndarray,
    point: Optional[tuple[float, float]],
    label: str,
    color: tuple[int, int, int],
    cfg: DrawConfig,
) -> None:
    if point is None:
        return
    x, y = _to_int_xy(point)
    radius = max(cfg.point_radius + 5, int(round(cfg.point_radius * 1.8)))
    cv2.circle(frame_bgr, (x, y), radius, color, max(1, cfg.line_thickness))
    cv2.circle(frame_bgr, (x, y), max(2, cfg.point_radius - 1), color, -1)
    draw_text(frame_bgr, f"M:{label}", (x + radius + 4, y + radius + 4), color, cfg)


def _to_int_xy(point_xy: tuple[float, float]) -> tuple[int, int]:
    return int(round(point_xy[0])), int(round(point_xy[1]))
