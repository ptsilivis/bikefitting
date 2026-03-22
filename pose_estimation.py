"""Pose detection and landmark extraction for side-view bike fitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import PoseConfig
from marker_detection import MarkerDetectionConfig, detect_marker_along_direction, detect_marker_near_point
from mediapipe_compat import get_mediapipe_module, require_pose_backend_hint, try_get_mediapipe_solutions

SIDE_JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")

# BlazePose landmark indexes used by both classic solutions and tasks outputs.
LEFT_LM = {
    "shoulder": 11,
    "elbow": 13,
    "wrist": 15,
    "hip": 23,
    "knee": 25,
    "ankle": 27,
    "heel": 29,
    "foot_index": 31,
}
RIGHT_LM = {
    "shoulder": 12,
    "elbow": 14,
    "wrist": 16,
    "hip": 24,
    "knee": 26,
    "ankle": 28,
    "heel": 30,
    "foot_index": 32,
}

mp_solutions = try_get_mediapipe_solutions()
mp_pose = mp_solutions.pose if mp_solutions else None

if mp_pose is not None:
    LEFT_LM = {
        "shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER.value,
        "elbow": mp_pose.PoseLandmark.LEFT_ELBOW.value,
        "wrist": mp_pose.PoseLandmark.LEFT_WRIST.value,
        "hip": mp_pose.PoseLandmark.LEFT_HIP.value,
        "knee": mp_pose.PoseLandmark.LEFT_KNEE.value,
        "ankle": mp_pose.PoseLandmark.LEFT_ANKLE.value,
        "heel": mp_pose.PoseLandmark.LEFT_HEEL.value,
        "foot_index": mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value,
    }
    RIGHT_LM = {
        "shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
        "elbow": mp_pose.PoseLandmark.RIGHT_ELBOW.value,
        "wrist": mp_pose.PoseLandmark.RIGHT_WRIST.value,
        "hip": mp_pose.PoseLandmark.RIGHT_HIP.value,
        "knee": mp_pose.PoseLandmark.RIGHT_KNEE.value,
        "ankle": mp_pose.PoseLandmark.RIGHT_ANKLE.value,
        "heel": mp_pose.PoseLandmark.RIGHT_HEEL.value,
        "foot_index": mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value,
    }


@dataclass
class FramePose:
    frame_index: int
    selected_side: Optional[str]
    landmarks_px: dict[str, tuple[float, float]]
    visibilities: dict[str, float]
    success: bool
    raw_landmarks: Optional[object]
    forefoot_source: str
    landmark_sources: dict[str, str]


class PoseEstimator:
    def __init__(
        self,
        pose_config: PoseConfig,
        pose_model_path: Optional[str] = None,
        marker_config: Optional[MarkerDetectionConfig] = None,
    ):
        self.pose_config = pose_config
        self.marker_config = marker_config or MarkerDetectionConfig()
        self.mp = get_mediapipe_module()
        self._dominant_side: Optional[str] = None
        self._marker_landmarks: dict[str, tuple[float, float]] = {}

        if mp_pose is not None:
            self.backend = "solutions"
            self.pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=pose_config.model_complexity,
                smooth_landmarks=True,
                enable_segmentation=False,
                min_detection_confidence=pose_config.min_detection_confidence,
                min_tracking_confidence=pose_config.min_tracking_confidence,
            )
        else:
            self.backend = "tasks"
            model_path = self._resolve_pose_model_path(pose_model_path)
            BaseOptions = self.mp.tasks.BaseOptions
            PoseLandmarker = self.mp.tasks.vision.PoseLandmarker
            PoseLandmarkerOptions = self.mp.tasks.vision.PoseLandmarkerOptions
            RunningMode = self.mp.tasks.vision.RunningMode
            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=pose_config.min_detection_confidence,
                min_pose_presence_confidence=pose_config.min_detection_confidence,
                min_tracking_confidence=pose_config.min_tracking_confidence,
                output_segmentation_masks=False,
            )
            self.pose = PoseLandmarker.create_from_options(options)
        self._smoothed_landmarks: dict[str, tuple[float, float]] = {}

    def close(self) -> None:
        self.pose.close()

    def detect(self, frame_bgr: np.ndarray, frame_index: int, timestamp_ms: Optional[int] = None) -> FramePose:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        all_lms, raw_landmarks = self._run_pose(frame_rgb, frame_index, timestamp_ms)
        if not all_lms:
            return FramePose(
                frame_index=frame_index,
                selected_side=None,
                landmarks_px={},
                visibilities={},
                success=False,
                raw_landmarks=raw_landmarks,
                forefoot_source="missing",
                landmark_sources={},
            )

        h, w = frame_bgr.shape[:2]
        left_score = self._side_visibility_score(all_lms, LEFT_LM)
        right_score = self._side_visibility_score(all_lms, RIGHT_LM)
        selected_side = self._select_side(left_score, right_score)
        if selected_side is None:
            return FramePose(
                frame_index=frame_index,
                selected_side=None,
                landmarks_px={},
                visibilities={},
                success=False,
                raw_landmarks=raw_landmarks,
                forefoot_source="missing",
                landmark_sources={},
            )

        side_lm_map = LEFT_LM if selected_side == "left" else RIGHT_LM
        landmarks_px, visibilities = self._extract_side_landmarks(all_lms, side_lm_map, w, h)
        landmark_sources = {joint: "pose" for joint in landmarks_px}
        landmarks_px, landmark_sources = self._refine_with_markers(frame_bgr, landmarks_px, landmark_sources)
        landmarks_px, forefoot_source = self._resolve_forefoot(landmarks_px)
        landmarks_px = self._smooth_landmarks(landmarks_px)
        enough_visible = all(
            visibilities.get(joint, 0.0) >= self.pose_config.visibility_threshold for joint in SIDE_JOINTS
        )
        return FramePose(
            frame_index=frame_index,
            selected_side=selected_side,
            landmarks_px=landmarks_px,
            visibilities=visibilities,
            success=enough_visible,
            raw_landmarks=raw_landmarks,
            forefoot_source=forefoot_source,
            landmark_sources=landmark_sources,
        )

    def _side_visibility_score(self, landmarks, side_lm_map: dict[str, int]) -> float:
        return float(sum(max(0.0, self._lm_visibility(landmarks[idx])) for idx in side_lm_map.values()))

    def _select_side(self, left_score: float, right_score: float) -> Optional[str]:
        if left_score <= 0.0 and right_score <= 0.0:
            return None

        if self.pose_config.side_selection_mode == "dominant_video_side":
            if self._dominant_side is None:
                self._dominant_side = "left" if left_score >= right_score else "right"
            return self._dominant_side

        return "left" if left_score >= right_score else "right"

    def _extract_side_landmarks(
        self, all_landmarks, side_lm_map: dict[str, int], frame_w: int, frame_h: int
    ) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
        coords: dict[str, tuple[float, float]] = {}
        vis: dict[str, float] = {}
        for joint_name, lm_idx in side_lm_map.items():
            lm = all_landmarks[lm_idx]
            visibility = self._lm_visibility(lm)
            vis[joint_name] = visibility
            threshold = (
                self.pose_config.foot_visibility_threshold
                if joint_name in {"foot_index", "heel"}
                else self.pose_config.visibility_threshold
            )
            if visibility < threshold:
                continue
            coords[joint_name] = (float(lm.x * frame_w), float(lm.y * frame_h))
        return coords, vis

    def _run_pose(self, frame_rgb: np.ndarray, frame_index: int, timestamp_ms: Optional[int]):
        if self.backend == "solutions":
            result = self.pose.process(frame_rgb)
            if not result.pose_landmarks:
                return None, None
            return result.pose_landmarks.landmark, result.pose_landmarks

        ts_ms = int(timestamp_ms if timestamp_ms is not None else frame_index * 33)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.pose.detect_for_video(image, ts_ms)
        if not result.pose_landmarks:
            return None, None
        return result.pose_landmarks[0], None

    @staticmethod
    def _lm_visibility(lm) -> float:
        if hasattr(lm, "visibility"):
            return float(lm.visibility)
        if hasattr(lm, "presence"):
            return float(lm.presence)
        return 0.0

    def _resolve_pose_model_path(self, pose_model_path: Optional[str]) -> str:
        if pose_model_path:
            resolved = Path(pose_model_path).expanduser().resolve()
            if not resolved.exists():
                raise ValueError(f"Pose model file not found: {resolved}")
            return str(resolved)

        default_candidates = [
            Path("pose_landmarker_full.task"),
            Path("models/pose_landmarker_full.task"),
            Path("pose_landmarker_lite.task"),
            Path("models/pose_landmarker_lite.task"),
        ]
        for candidate in default_candidates:
            resolved = candidate.resolve()
            if resolved.exists():
                return str(resolved)

        hint = require_pose_backend_hint()
        raise ValueError(
            f"{hint} Provide a model with --pose-model /path/to/pose_landmarker_full.task"
        )

    def _smooth_landmarks(self, coords: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        """EMA smoothing for more stable landmarks frame-to-frame."""
        alpha = float(self.pose_config.landmark_smoothing_alpha)
        if alpha <= 0.0 or alpha >= 1.0:
            self._smoothed_landmarks = dict(coords)
            return coords

        out: dict[str, tuple[float, float]] = {}
        for joint, current in coords.items():
            prev = self._smoothed_landmarks.get(joint)
            if prev is None:
                smoothed = current
            else:
                smoothed = (
                    alpha * current[0] + (1.0 - alpha) * prev[0],
                    alpha * current[1] + (1.0 - alpha) * prev[1],
                )
            out[joint] = smoothed
        self._smoothed_landmarks = out
        return out

    def _refine_with_markers(
        self,
        frame_bgr: np.ndarray,
        coords: dict[str, tuple[float, float]],
        landmark_sources: dict[str, str],
    ) -> tuple[dict[str, tuple[float, float]], dict[str, str]]:
        if not self.marker_config.enabled:
            return coords, landmark_sources

        out = dict(coords)
        out_sources = dict(landmark_sources)
        for joint_name in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel"):
            target_point = self._marker_target_point(joint_name, out.get(joint_name))
            search_radius_px = (
                self.marker_config.knee_search_radius_px
                if joint_name == "knee"
                else self.marker_config.search_radius_px
            )
            marker_point = detect_marker_near_point(
                frame_bgr,
                target_point,
                self.marker_config,
                search_radius_px=search_radius_px,
            )
            if marker_point is None:
                marker_point = self._carry_previous_marker_if_valid(joint_name, out.get(joint_name))
            if marker_point is None:
                continue
            out[joint_name] = marker_point
            out_sources[joint_name] = "marker"
            self._marker_landmarks[joint_name] = marker_point

        foot_marker = detect_marker_near_point(
            frame_bgr,
            self._marker_target_point("foot_index", out.get("foot_index")),
            self.marker_config,
            search_radius_px=self.marker_config.foot_search_radius_px,
        )
        if foot_marker is None:
            foot_marker = detect_marker_along_direction(
                frame_bgr,
                anchor_point=out.get("ankle"),
                direction_point=out.get("heel"),
                config=self.marker_config,
            )
        if foot_marker is None:
            foot_marker = self._carry_previous_marker_if_valid("foot_index", out.get("foot_index"))
        if foot_marker is not None:
            out["foot_index"] = foot_marker
            out_sources["foot_index"] = "marker"
            self._marker_landmarks["foot_index"] = foot_marker
        return out, out_sources

    def _marker_target_point(
        self,
        joint_name: str,
        pose_point: Optional[tuple[float, float]],
    ) -> Optional[tuple[float, float]]:
        previous_marker = self._marker_landmarks.get(joint_name)
        if pose_point is None:
            return previous_marker
        if previous_marker is None:
            return pose_point
        memory_weight = float(self.marker_config.marker_memory_weight)
        return (
            memory_weight * previous_marker[0] + (1.0 - memory_weight) * pose_point[0],
            memory_weight * previous_marker[1] + (1.0 - memory_weight) * pose_point[1],
        )

    def _carry_previous_marker_if_valid(
        self,
        joint_name: str,
        pose_point: Optional[tuple[float, float]],
    ) -> Optional[tuple[float, float]]:
        previous_marker = self._marker_landmarks.get(joint_name)
        if previous_marker is None:
            return None
        if pose_point is None:
            return previous_marker
        distance = float(np.hypot(previous_marker[0] - pose_point[0], previous_marker[1] - pose_point[1]))
        if distance <= float(self.marker_config.marker_carry_distance_px):
            return previous_marker
        return None

    def _resolve_forefoot(self, coords: dict[str, tuple[float, float]]) -> tuple[dict[str, tuple[float, float]], str]:
        """Returns a robust forefoot point and its source."""
        out = dict(coords)
        foot_index = out.get("foot_index")
        ankle = out.get("ankle")
        heel = out.get("heel")
        if foot_index is not None:
            out["forefoot"] = foot_index
            return out, "landmark"
        if ankle is not None and heel is not None:
            # Extrapolate toe direction from heel->ankle when toe landmark is unstable.
            vx = ankle[0] - heel[0]
            vy = ankle[1] - heel[1]
            out["forefoot"] = (ankle[0] + 1.25 * vx, ankle[1] + 1.25 * vy)
            return out, "estimated_from_heel"
        if "forefoot" in self._smoothed_landmarks:
            out["forefoot"] = self._smoothed_landmarks["forefoot"]
            return out, "carried_previous"
        return out, "missing"
