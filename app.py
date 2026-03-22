"""CLI entry point for side-view bike fitting prototype."""

from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import dataclass, field

import cv2
import numpy as np

from bike_profiles import get_bike_profile
from config import (
    ANGLE_COLOR_ABOVE_RANGE,
    ANGLE_COLOR_BELOW_RANGE,
    ANGLE_COLOR_IN_RANGE,
    ANGLE_TARGET_RANGES_DEG,
    DEFAULT_HAND_POSITION,
    DRAW_CONFIG,
    ENABLE_FOREFOOT_OFFSET,
    get_torso_target_range,
    PEDAL_CENTER_NORM_X,
    PEDAL_CENTER_NORM_Y,
    POSE_CONFIG,
)
from drawing import (
    draw_angle_arc,
    draw_joint_chain,
    draw_marker_highlight,
    draw_metric_near_joint,
    draw_metrics_panel,
    draw_pose_skeleton,
    draw_reference_point,
    draw_text,
    draw_vertical_plumb_line,
)
from fit_guide import generate_fit_guide
from geometry import (
    angle_abc_deg,
    distance_mm,
    distance_px,
    estimate_mm_per_px_from_camera,
    horizontal_offset_px,
    line_angle_to_horizontal_deg,
    px_to_mm,
)
from io_utils import open_video_capture, open_video_writer, save_metrics_csv
from marker_detection import MARKER_COLOR_PRESETS, MarkerDetectionConfig
from pose_estimation import PoseEstimator


CAMERA_PROFILES_EQUIV_MM = {
    "iphone15pro-main-1x": 24.0,
    "iphone15pro-ultrawide-0.5x": 13.0,
    "iphone15pro-tele-3x": 77.0,
}


@dataclass
class CycleTracker:
    last_value: float = np.nan
    last_trend: int = 0
    current_cycle_id: int = 0
    cycle_start_frame_index: int | None = None
    current_cycle_knee_min: float = np.nan
    current_cycle_knee_max: float = np.nan
    current_cycle_ankle_min: float = np.nan
    current_cycle_ankle_max: float = np.nan
    completed_cycles: list[dict[str, float | int]] = field(default_factory=list)

    def update(self, frame_index: int, knee_angle: float, ankle_angle: float) -> dict[str, float | int]:
        turning_point = ""
        previous_knee = self.last_value
        current_trend = _trend_direction(previous_knee, knee_angle)

        if self.cycle_start_frame_index is None and np.isfinite(knee_angle):
            self.cycle_start_frame_index = frame_index

        if np.isfinite(knee_angle):
            self.current_cycle_knee_min = _finite_min(self.current_cycle_knee_min, knee_angle)
            self.current_cycle_knee_max = _finite_max(self.current_cycle_knee_max, knee_angle)
        if np.isfinite(ankle_angle):
            self.current_cycle_ankle_min = _finite_min(self.current_cycle_ankle_min, ankle_angle)
            self.current_cycle_ankle_max = _finite_max(self.current_cycle_ankle_max, ankle_angle)

        if self.last_trend > 0 and current_trend < 0 and np.isfinite(previous_knee):
            turning_point = "bdc"
        elif self.last_trend < 0 and current_trend > 0 and np.isfinite(previous_knee):
            turning_point = "tdc"
            self._close_cycle(frame_index - 1)

        if current_trend != 0:
            self.last_trend = current_trend
        if np.isfinite(knee_angle):
            self.last_value = knee_angle

        latest_cycle = self.completed_cycles[-1] if self.completed_cycles else None
        current_ankle_range = (
            self.current_cycle_ankle_max - self.current_cycle_ankle_min
            if np.isfinite(self.current_cycle_ankle_min) and np.isfinite(self.current_cycle_ankle_max)
            else np.nan
        )
        return {
            "cycle_id": self.current_cycle_id,
            "cycle_start_frame_index": self.cycle_start_frame_index if self.cycle_start_frame_index is not None else -1,
            "turning_point": turning_point,
            "current_cycle_knee_min_deg": self.current_cycle_knee_min,
            "current_cycle_knee_max_deg": self.current_cycle_knee_max,
            "current_cycle_ankle_articulation_deg": current_ankle_range,
            "latest_completed_cycle_id": latest_cycle["cycle_id"] if latest_cycle else -1,
            "latest_completed_knee_min_deg": latest_cycle["knee_min_deg"] if latest_cycle else np.nan,
            "latest_completed_knee_max_deg": latest_cycle["knee_max_deg"] if latest_cycle else np.nan,
            "latest_completed_ankle_articulation_deg": latest_cycle["ankle_articulation_deg"] if latest_cycle else np.nan,
            "completed_cycle_count": len(self.completed_cycles),
        }

    def _close_cycle(self, end_frame_index: int) -> None:
        ankle_range = (
            self.current_cycle_ankle_max - self.current_cycle_ankle_min
            if np.isfinite(self.current_cycle_ankle_min) and np.isfinite(self.current_cycle_ankle_max)
            else np.nan
        )
        self.completed_cycles.append(
            {
                "cycle_id": self.current_cycle_id,
                "start_frame_index": self.cycle_start_frame_index if self.cycle_start_frame_index is not None else -1,
                "end_frame_index": end_frame_index,
                "knee_min_deg": self.current_cycle_knee_min,
                "knee_max_deg": self.current_cycle_knee_max,
                "ankle_articulation_deg": ankle_range,
            }
        )
        if len(self.completed_cycles) > 12:
            self.completed_cycles = self.completed_cycles[-12:]
        self.current_cycle_id += 1
        self.cycle_start_frame_index = end_frame_index + 1
        self.current_cycle_knee_min = np.nan
        self.current_cycle_knee_max = np.nan
        self.current_cycle_ankle_min = np.nan
        self.current_cycle_ankle_max = np.nan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bike fitting pose analysis prototype (side view).")
    parser.add_argument("--input", required=True, help="Input video path (.mp4/.mov)")
    parser.add_argument("--output", required=True, help="Output annotated video path (.mp4)")
    parser.add_argument("--csv", required=False, default="metrics.csv", help="CSV output path")
    parser.add_argument(
        "--side-selection",
        choices=["per_frame", "dominant_video_side"],
        default=POSE_CONFIG.side_selection_mode,
        help="How to choose visible body side for metrics.",
    )
    parser.add_argument(
        "--debug-frames-dir",
        default=None,
        help="Optional directory to save sampled debug frames.",
    )
    parser.add_argument(
        "--debug-every-n-frames",
        type=int,
        default=60,
        help="Save one debug frame every N processed frames (if debug dir provided).",
    )
    parser.add_argument(
        "--pose-model",
        default=None,
        help="Path to MediaPipe Pose Landmarker .task file (required when solutions API is unavailable).",
    )
    parser.add_argument(
        "--slowmo-factor",
        type=float,
        default=1.0,
        help="Slow motion factor for output video. Example: 2.0 means 2x slower playback.",
    )
    parser.add_argument(
        "--annotation-scale",
        type=float,
        default=1.0,
        help="Scale factor for annotation size. Example: 1.8 makes text/lines/points larger.",
    )
    parser.add_argument(
        "--guide-output",
        default="fit_guide.md",
        help="Output path for a markdown pose-improvement guide with deltas to target ranges.",
    )
    parser.add_argument(
        "--bike-model",
        default=None,
        help="Bike model profile key, e.g. canyon_endurace_cf_7",
    )
    parser.add_argument(
        "--rider-height-cm",
        type=float,
        default=None,
        help="Rider height in centimeters for guide contextualization.",
    )
    parser.add_argument(
        "--rider-inseam-cm",
        type=float,
        default=None,
        help="Rider inseam in centimeters for guide contextualization.",
    )
    parser.add_argument(
        "--crank-length-mm",
        type=float,
        default=None,
        help="Optional crank length override in mm for guide computations.",
    )
    parser.add_argument(
        "--stem-length-mm",
        type=float,
        default=None,
        help="Optional stem length override in mm for guide computations.",
    )
    parser.add_argument(
        "--hand-position",
        choices=["hoods", "drops"],
        default=DEFAULT_HAND_POSITION,
        help="Primary road-bike hand position used for torso target ranges.",
    )
    parser.add_argument(
        "--camera-distance-mm",
        type=float,
        default=None,
        help="Camera-to-bike-plane distance in millimeters for estimated px-to-mm calibration.",
    )
    parser.add_argument(
        "--camera-profile",
        choices=sorted(CAMERA_PROFILES_EQUIV_MM.keys()),
        default="iphone15pro-main-1x",
        help="Built-in camera/lens profile used for estimated px-to-mm calibration.",
    )
    parser.add_argument(
        "--camera-focal-length-equiv-mm",
        type=float,
        default=None,
        help="Optional 35mm-equivalent focal length override for calibration.",
    )
    parser.add_argument(
        "--camera-target-offset-forward-mm",
        type=float,
        default=None,
        help="Optional metadata note for the point targeted in front of the seatpost.",
    )
    parser.add_argument(
        "--marker-detection",
        choices=["off", "assisted"],
        default="off",
        help="Enable pose-assisted colored sticker detection for marked recordings.",
    )
    parser.add_argument(
        "--marker-color-preset",
        choices=sorted(MARKER_COLOR_PRESETS.keys()),
        default="neon_green",
        help="Sticker color preset used when marker detection is enabled.",
    )
    parser.add_argument(
        "--marker-search-radius-px",
        type=int,
        default=60,
        help="Search radius around each pose joint for sticker refinement.",
    )
    parser.add_argument(
        "--marker-knee-search-radius-px",
        type=int,
        default=45,
        help="Tighter search radius used specifically for knee sticker refinement.",
    )
    parser.add_argument(
        "--marker-foot-search-radius-px",
        type=int,
        default=90,
        help="Larger search radius used specifically for foot/toe sticker refinement.",
    )
    parser.add_argument(
        "--marker-memory-weight",
        type=float,
        default=0.65,
        help="How strongly sticker detection should bias toward the previous marker position.",
    )
    parser.add_argument(
        "--marker-carry-distance-px",
        type=float,
        default=35.0,
        help="Maximum distance from the pose point to re-use the previous marker when no blob is found.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pose_cfg = POSE_CONFIG.__class__(**{**POSE_CONFIG.__dict__, "side_selection_mode": args.side_selection})

    if args.slowmo_factor <= 0:
        raise SystemExit("--slowmo-factor must be > 0.")
    if args.annotation_scale <= 0:
        raise SystemExit("--annotation-scale must be > 0.")

    cap = open_video_capture(args.input)
    input_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    output_fps = max(1.0, input_fps / args.slowmo_factor)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = open_video_writer(args.output, output_fps, width, height)
    draw_cfg = DRAW_CONFIG.scaled(args.annotation_scale)
    pedal_center_pt = (width * PEDAL_CENTER_NORM_X, height * PEDAL_CENTER_NORM_Y)
    focal_length_equiv_mm = (
        args.camera_focal_length_equiv_mm
        if args.camera_focal_length_equiv_mm is not None
        else CAMERA_PROFILES_EQUIV_MM[args.camera_profile]
    )
    mm_per_px_x, mm_per_px_y = estimate_mm_per_px_from_camera(
        frame_width_px=width,
        frame_height_px=height,
        camera_distance_mm=args.camera_distance_mm if args.camera_distance_mm is not None else np.nan,
        focal_length_equiv_mm=focal_length_equiv_mm,
    )
    mm_per_px_avg = float(np.mean([mm_per_px_x, mm_per_px_y])) if np.isfinite(mm_per_px_x) and np.isfinite(mm_per_px_y) else np.nan
    marker_config = MarkerDetectionConfig(
        enabled=args.marker_detection == "assisted",
        color_preset=args.marker_color_preset,
        search_radius_px=args.marker_search_radius_px,
        knee_search_radius_px=args.marker_knee_search_radius_px,
        foot_search_radius_px=args.marker_foot_search_radius_px,
        marker_memory_weight=args.marker_memory_weight,
        marker_carry_distance_px=args.marker_carry_distance_px,
    )
    try:
        estimator = PoseEstimator(pose_cfg, pose_model_path=args.pose_model, marker_config=marker_config)
    except ValueError as exc:
        cap.release()
        writer.release()
        raise SystemExit(f"Pose estimator setup error: {exc}") from exc

    debug_dir = Path(args.debug_frames_dir) if args.debug_frames_dir else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    frame_index = 0
    cycle_tracker = CycleTracker()
    torso_target_range = get_torso_target_range(args.hand_position)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_ms = int(round((frame_index / input_fps) * 1000.0)) if input_fps > 0 else frame_index * 33
            frame_pose = estimator.detect(frame, frame_index, timestamp_ms=timestamp_ms)
            joints = frame_pose.landmarks_px

            knee_angle = angle_abc_deg(joints.get("hip"), joints.get("knee"), joints.get("ankle"))
            hip_angle = angle_abc_deg(joints.get("shoulder"), joints.get("hip"), joints.get("knee"))
            torso_angle = line_angle_to_horizontal_deg(joints.get("shoulder"), joints.get("hip"))
            elbow_angle = angle_abc_deg(joints.get("shoulder"), joints.get("elbow"), joints.get("wrist"))
            upper_arm_torso_angle = angle_abc_deg(joints.get("elbow"), joints.get("shoulder"), joints.get("hip"))
            ankle_angle = angle_abc_deg(joints.get("knee"), joints.get("ankle"), joints.get("forefoot"))
            torso_angle_acute = _to_acute_angle(torso_angle)
            hip_closure_angle = 180.0 - hip_angle if not np.isnan(hip_angle) else np.nan

            torso_color, torso_status = _range_color_and_status(
                torso_angle_acute, torso_target_range
            )
            elbow_color, elbow_status = _range_color_and_status(
                elbow_angle, ANGLE_TARGET_RANGES_DEG["elbow_angle_deg"]
            )
            hip_color, hip_status = _range_color_and_status(
                hip_closure_angle, ANGLE_TARGET_RANGES_DEG["hip_closure_deg"]
            )
            upper_arm_color, upper_arm_status = _range_color_and_status(
                upper_arm_torso_angle, ANGLE_TARGET_RANGES_DEG["upper_arm_torso_angle_deg"]
            )

            cycle_state = cycle_tracker.update(frame_index, knee_angle, ankle_angle)
            knee_bdc_proxy = float(cycle_state["latest_completed_knee_max_deg"])
            knee_tdc_proxy = float(cycle_state["latest_completed_knee_min_deg"])
            ankle_articulation_range = float(cycle_state["latest_completed_ankle_articulation_deg"])
            current_cycle_ankle_articulation = float(cycle_state["current_cycle_ankle_articulation_deg"])
            cycle_id = int(cycle_state["cycle_id"])
            cycle_start_frame_index = int(cycle_state["cycle_start_frame_index"])
            turning_point = str(cycle_state["turning_point"])
            completed_cycle_count = int(cycle_state["completed_cycle_count"])

            knee_bdc_color, knee_bdc_status = _range_color_and_status(
                knee_bdc_proxy, ANGLE_TARGET_RANGES_DEG["knee_angle_bottom_dead_center_deg"]
            )
            knee_tdc_color, knee_tdc_status = _range_color_and_status(
                knee_tdc_proxy, ANGLE_TARGET_RANGES_DEG["minimum_knee_angle_deg"]
            )
            ankle_range_color, ankle_range_status = _range_color_and_status(
                ankle_articulation_range, ANGLE_TARGET_RANGES_DEG["ankle_articulation_range_deg"]
            )

            shoulder_hip_d = distance_px(joints.get("shoulder"), joints.get("hip"))
            hip_knee_d = distance_px(joints.get("hip"), joints.get("knee"))
            knee_ankle_d = distance_px(joints.get("knee"), joints.get("ankle"))
            shoulder_hip_d_mm = distance_mm(joints.get("shoulder"), joints.get("hip"), mm_per_px_x, mm_per_px_y)
            hip_knee_d_mm = distance_mm(joints.get("hip"), joints.get("knee"), mm_per_px_x, mm_per_px_y)
            knee_ankle_d_mm = distance_mm(joints.get("knee"), joints.get("ankle"), mm_per_px_x, mm_per_px_y)
            knee_pedal_offset_px = horizontal_offset_px(joints.get("knee"), pedal_center_pt)
            knee_pedal_offset_mm = px_to_mm(knee_pedal_offset_px, mm_per_px_x)
            knee_forefoot_offset_px = (
                horizontal_offset_px(joints.get("knee"), joints.get("forefoot"))
                if ENABLE_FOREFOOT_OFFSET
                else np.nan
            )
            knee_forefoot_offset_mm = px_to_mm(knee_forefoot_offset_px, mm_per_px_x)

            draw_pose_skeleton(frame, frame_pose.raw_landmarks, draw_cfg)
            side_color = (
                draw_cfg.side_left_color_bgr
                if frame_pose.selected_side == "left"
                else draw_cfg.side_right_color_bgr
            )
            draw_joint_chain(frame, joints, ("hip", "knee", "ankle"), side_color, draw_cfg)
            draw_joint_chain(frame, joints, ("shoulder", "hip", "knee"), side_color, draw_cfg)
            draw_joint_chain(frame, joints, ("shoulder", "hip"), side_color, draw_cfg)
            draw_joint_chain(frame, joints, ("shoulder", "elbow", "wrist"), side_color, draw_cfg)
            draw_joint_chain(frame, joints, ("ankle", "forefoot"), (255, 180, 80), draw_cfg)
            if marker_config.enabled:
                for joint_name in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index"):
                    if frame_pose.landmark_sources.get(joint_name) != "marker":
                        continue
                    draw_marker_highlight(frame, joints.get(joint_name), joint_name, (80, 255, 80), draw_cfg)
            draw_vertical_plumb_line(frame, joints.get("knee"), (255, 255, 0), draw_cfg)
            draw_reference_point(frame, pedal_center_pt, "Pedal", (0, 200, 255), draw_cfg)
            if ENABLE_FOREFOOT_OFFSET and joints.get("forefoot") is not None:
                draw_reference_point(
                    frame,
                    joints["forefoot"],
                    f"Forefoot ({frame_pose.forefoot_source})",
                    (255, 180, 80),
                    draw_cfg,
                )

            draw_metric_near_joint(
                frame,
                "Knee",
                knee_angle,
                joints.get("knee"),
                draw_cfg.text_color_bgr,
                draw_cfg,
            )
            draw_metric_near_joint(
                frame,
                f"Hip Closure ({hip_status})",
                hip_closure_angle,
                joints.get("hip"),
                hip_color,
                draw_cfg,
            )
            draw_metric_near_joint(
                frame,
                f"Torso ({torso_status})",
                torso_angle_acute,
                joints.get("shoulder"),
                torso_color,
                draw_cfg,
            )
            draw_metric_near_joint(
                frame,
                f"Elbow ({elbow_status})",
                elbow_angle,
                joints.get("elbow"),
                elbow_color,
                draw_cfg,
            )
            draw_metric_near_joint(
                frame,
                "Ankle",
                ankle_angle,
                joints.get("ankle"),
                draw_cfg.text_color_bgr,
                draw_cfg,
            )
            draw_angle_arc(
                frame,
                joints.get("hip"),
                joints.get("knee"),
                joints.get("ankle"),
                draw_cfg.angle_color_bgr,
                draw_cfg,
            )
            draw_angle_arc(
                frame,
                joints.get("shoulder"),
                joints.get("hip"),
                joints.get("knee"),
                draw_cfg.angle_color_bgr,
                draw_cfg,
            )
            draw_angle_arc(
                frame,
                joints.get("shoulder"),
                joints.get("elbow"),
                joints.get("wrist"),
                draw_cfg.angle_color_bgr,
                draw_cfg,
            )
            draw_angle_arc(
                frame,
                joints.get("elbow"),
                joints.get("shoulder"),
                joints.get("hip"),
                draw_cfg.angle_color_bgr,
                draw_cfg,
            )
            draw_angle_arc(
                frame,
                joints.get("knee"),
                joints.get("ankle"),
                joints.get("forefoot"),
                draw_cfg.angle_color_bgr,
                draw_cfg,
            )

            dist_text = (
                f"S-H: {_fmt(shoulder_hip_d)} px  H-K: {_fmt(hip_knee_d)} px  K-A: {_fmt(knee_ankle_d)} px"
            )
            draw_text(frame, dist_text, (10, 25), draw_cfg.distance_color_bgr, draw_cfg)
            if np.isfinite(mm_per_px_avg):
                draw_text(
                    frame,
                    f"Scale: {_fmt(mm_per_px_avg)} mm/px  Camera: {_fmt(args.camera_distance_mm if args.camera_distance_mm is not None else np.nan)} mm  Lens eq: {_fmt(focal_length_equiv_mm)} mm",
                    (10, 50),
                    draw_cfg.distance_color_bgr,
                    draw_cfg,
                )
            draw_text(
                frame,
                f"Frame: {frame_index}  Side: {frame_pose.selected_side or 'none'}",
                (10, 75 if np.isfinite(mm_per_px_avg) else 50),
                draw_cfg.frame_counter_color_bgr,
                draw_cfg,
            )
            if marker_config.enabled:
                marker_count = sum(source == "marker" for source in frame_pose.landmark_sources.values())
                draw_text(
                    frame,
                    f"Markers: {marker_count}  Color: {marker_config.color_preset}  Rings=marker override",
                    (10, 100 if np.isfinite(mm_per_px_avg) else 75),
                    (120, 255, 120),
                    draw_cfg,
                )
            draw_text(
                frame,
                f"Knee-Pedal X offset: {_fmt(knee_pedal_offset_px)} px / {_fmt(knee_pedal_offset_mm)} mm",
                (10, 125 if np.isfinite(mm_per_px_avg) or marker_config.enabled else 75),
                (0, 220, 255),
                draw_cfg,
            )
            if ENABLE_FOREFOOT_OFFSET:
                draw_text(
                    frame,
                    f"Knee-Forefoot X offset: {_fmt(knee_forefoot_offset_px)} px / {_fmt(knee_forefoot_offset_mm)} mm",
                    (10, 150 if np.isfinite(mm_per_px_avg) or marker_config.enabled else 100),
                    (255, 200, 120),
                    draw_cfg,
                )
            draw_metrics_panel(
                frame,
                [
                    ("Live posture", draw_cfg.frame_counter_color_bgr),
                    (f"Knee: {_fmt(knee_angle)} deg", draw_cfg.text_color_bgr),
                    (f"Hip closure: {_fmt(hip_closure_angle)} deg [{_fmt_range(ANGLE_TARGET_RANGES_DEG['hip_closure_deg'])}] ({hip_status})", hip_color),
                    (f"Torso ({args.hand_position}): {_fmt(torso_angle_acute)} deg [{_fmt_range(torso_target_range)}] ({torso_status})", torso_color),
                    (f"Upper arm/torso: {_fmt(upper_arm_torso_angle)} deg [{_fmt_range(ANGLE_TARGET_RANGES_DEG['upper_arm_torso_angle_deg'])}] ({upper_arm_status})", upper_arm_color),
                    (f"Elbow: {_fmt(elbow_angle)} ({elbow_status})", elbow_color),
                    (f"Ankle: {_fmt(ankle_angle)} deg", draw_cfg.text_color_bgr),
                    (f"S-H/H-K/K-A: {_fmt(shoulder_hip_d_mm)} / {_fmt(hip_knee_d_mm)} / {_fmt(knee_ankle_d_mm)} mm", draw_cfg.text_color_bgr),
                    (f"Cycle {cycle_id}: start {cycle_start_frame_index}  marker {turning_point or '-'}", draw_cfg.text_color_bgr),
                    ("Cycle-aware fit checks", draw_cfg.frame_counter_color_bgr),
                    (f"Completed cycles: {completed_cycle_count}", draw_cfg.text_color_bgr),
                    (f"Knee BDC proxy: {_fmt(knee_bdc_proxy)} deg [{_fmt_range(ANGLE_TARGET_RANGES_DEG['knee_angle_bottom_dead_center_deg'])}] ({knee_bdc_status})", knee_bdc_color),
                    (f"Knee TDC proxy: {_fmt(knee_tdc_proxy)} deg [>= {ANGLE_TARGET_RANGES_DEG['minimum_knee_angle_deg'][0]:.0f}] ({knee_tdc_status})", knee_tdc_color),
                    (f"Ankle articulation: {_fmt(ankle_articulation_range)} deg [{_fmt_range(ANGLE_TARGET_RANGES_DEG['ankle_articulation_range_deg'])}] ({ankle_range_status})", ankle_range_color),
                    (f"Current cycle ankle range: {_fmt(current_cycle_ankle_articulation)} deg", draw_cfg.text_color_bgr),
                ],
                origin_xy=(10, 180 if np.isfinite(mm_per_px_avg) or marker_config.enabled else 130),
                cfg=draw_cfg,
                text_color=draw_cfg.text_color_bgr,
            )

            writer.write(frame)

            if debug_dir and args.debug_every_n_frames > 0 and frame_index % args.debug_every_n_frames == 0:
                cv2.imwrite(str(debug_dir / f"frame_{frame_index:06d}.jpg"), frame)

            timestamp_sec = frame_index / input_fps if input_fps > 0 else np.nan
            records.append(
                {
                    "frame_index": frame_index,
                    "timestamp_sec": timestamp_sec,
                    "selected_side": frame_pose.selected_side,
                    "knee_angle_deg": knee_angle,
                    "hip_angle_deg": hip_angle,
                    "torso_angle_deg": torso_angle,
                    "elbow_angle_deg": elbow_angle,
                    "upper_arm_torso_angle_deg": upper_arm_torso_angle,
                    "ankle_angle_deg": ankle_angle,
                    "knee_bottom_dead_center_proxy_deg": knee_bdc_proxy,
                    "knee_min_angle_proxy_deg": knee_tdc_proxy,
                    "ankle_articulation_range_deg": ankle_articulation_range,
                    "current_cycle_ankle_articulation_deg": current_cycle_ankle_articulation,
                    "hip_closure_deg": hip_closure_angle,
                    "hand_position": args.hand_position,
                    "pedal_cycle_id": cycle_id,
                    "pedal_cycle_start_frame_index": cycle_start_frame_index,
                    "pedal_cycle_turning_point": turning_point,
                    "pedal_cycle_completed_count": completed_cycle_count,
                    "shoulder_hip_distance_px": shoulder_hip_d,
                    "hip_knee_distance_px": hip_knee_d,
                    "knee_ankle_distance_px": knee_ankle_d,
                    "shoulder_hip_distance_mm": shoulder_hip_d_mm,
                    "hip_knee_distance_mm": hip_knee_d_mm,
                    "knee_ankle_distance_mm": knee_ankle_d_mm,
                    "knee_pedal_horizontal_offset_px": knee_pedal_offset_px,
                    "knee_pedal_horizontal_offset_mm": knee_pedal_offset_mm,
                    "knee_forefoot_horizontal_offset_px": knee_forefoot_offset_px,
                    "knee_forefoot_horizontal_offset_mm": knee_forefoot_offset_mm,
                    "camera_distance_mm": args.camera_distance_mm if args.camera_distance_mm is not None else np.nan,
                    "camera_profile": args.camera_profile,
                    "camera_focal_length_equiv_mm": focal_length_equiv_mm,
                    "camera_target_offset_forward_mm": (
                        args.camera_target_offset_forward_mm if args.camera_target_offset_forward_mm is not None else np.nan
                    ),
                    "marker_detection_mode": args.marker_detection,
                    "marker_color_preset": args.marker_color_preset,
                    "marker_search_radius_px": args.marker_search_radius_px,
                    "marker_knee_search_radius_px": args.marker_knee_search_radius_px,
                    "marker_foot_search_radius_px": args.marker_foot_search_radius_px,
                    "marker_memory_weight": args.marker_memory_weight,
                    "marker_carry_distance_px": args.marker_carry_distance_px,
                    "marker_joint_count": sum(source == "marker" for source in frame_pose.landmark_sources.values()),
                    "shoulder_source": frame_pose.landmark_sources.get("shoulder", "missing"),
                    "elbow_source": frame_pose.landmark_sources.get("elbow", "missing"),
                    "wrist_source": frame_pose.landmark_sources.get("wrist", "missing"),
                    "hip_source": frame_pose.landmark_sources.get("hip", "missing"),
                    "knee_source": frame_pose.landmark_sources.get("knee", "missing"),
                    "ankle_source": frame_pose.landmark_sources.get("ankle", "missing"),
                    "heel_source": frame_pose.landmark_sources.get("heel", "missing"),
                    "foot_index_source": frame_pose.landmark_sources.get("foot_index", "missing"),
                    "estimated_mm_per_px_x": mm_per_px_x,
                    "estimated_mm_per_px_y": mm_per_px_y,
                    "forefoot_source": frame_pose.forefoot_source,
                    "shoulder_visibility": frame_pose.visibilities.get("shoulder", np.nan),
                    "hip_visibility": frame_pose.visibilities.get("hip", np.nan),
                    "knee_visibility": frame_pose.visibilities.get("knee", np.nan),
                    "ankle_visibility": frame_pose.visibilities.get("ankle", np.nan),
                    "heel_visibility": frame_pose.visibilities.get("heel", np.nan),
                    "foot_index_visibility": frame_pose.visibilities.get("foot_index", np.nan),
                    "elbow_visibility": frame_pose.visibilities.get("elbow", np.nan),
                    "wrist_visibility": frame_pose.visibilities.get("wrist", np.nan),
                    "pose_success": frame_pose.success,
                }
            )
            frame_index += 1
    finally:
        cap.release()
        writer.release()
        estimator.close()

    bike_context = get_bike_profile(args.bike_model) or {}
    if args.crank_length_mm is not None:
        bike_context["crank_length_mm"] = args.crank_length_mm
    if args.stem_length_mm is not None:
        bike_context["stem_length_mm"] = args.stem_length_mm
    bike_context["hand_position"] = args.hand_position
    bike_context["camera_distance_mm"] = args.camera_distance_mm if args.camera_distance_mm is not None else np.nan
    bike_context["camera_profile"] = args.camera_profile
    bike_context["camera_focal_length_equiv_mm"] = focal_length_equiv_mm
    bike_context["camera_target_offset_forward_mm"] = (
        args.camera_target_offset_forward_mm if args.camera_target_offset_forward_mm is not None else np.nan
    )
    bike_context["estimated_mm_per_px_x"] = mm_per_px_x
    bike_context["estimated_mm_per_px_y"] = mm_per_px_y
    rider_context = {
        "height_cm": args.rider_height_cm if args.rider_height_cm is not None else np.nan,
        "inseam_cm": args.rider_inseam_cm if args.rider_inseam_cm is not None else np.nan,
    }

    if args.csv:
        save_metrics_csv(records, args.csv)
    if args.guide_output:
        generate_fit_guide(
            records,
            args.guide_output,
            rider_context=rider_context,
            bike_context=bike_context,
        )

    print(f"Processed {frame_index} frames.")
    print(f"Annotated video saved to: {args.output}")
    if args.csv:
        print(f"Metrics CSV saved to: {args.csv}")
    if args.guide_output:
        print(f"Fit guide saved to: {args.guide_output}")
    if debug_dir:
        print(f"Debug frames saved in: {debug_dir}")


def _fmt(value: float) -> str:
    if np.isnan(value):
        return "NaN"
    return f"{value:.1f}"


def _fmt_range(target_range: tuple[float, float]) -> str:
    return f"{target_range[0]:.0f}-{target_range[1]:.0f}"


def _to_acute_angle(angle: float) -> float:
    if np.isnan(angle):
        return np.nan
    wrapped = angle % 180.0
    return float(min(wrapped, 180.0 - wrapped))


def _range_color_and_status(
    value: float,
    target_range: tuple[float, float],
) -> tuple[tuple[int, int, int], str]:
    low, high = target_range
    if np.isnan(value):
        return (200, 200, 200), "NA"
    if value < low:
        return ANGLE_COLOR_BELOW_RANGE, "LOW"
    if value > high:
        return ANGLE_COLOR_ABOVE_RANGE, "HIGH"
    return ANGLE_COLOR_IN_RANGE, "OK"


def _trend_direction(previous_value: float, current_value: float, epsilon: float = 0.15) -> int:
    if not np.isfinite(previous_value) or not np.isfinite(current_value):
        return 0
    delta = current_value - previous_value
    if abs(delta) <= epsilon:
        return 0
    return 1 if delta > 0 else -1


def _finite_min(current_value: float, candidate: float) -> float:
    if not np.isfinite(candidate):
        return current_value
    if not np.isfinite(current_value):
        return candidate
    return float(min(current_value, candidate))


def _finite_max(current_value: float, candidate: float) -> float:
    if not np.isfinite(candidate):
        return current_value
    if not np.isfinite(current_value):
        return candidate
    return float(max(current_value, candidate))


def _running_min(values: list[float]) -> float:
    if not values:
        return np.nan
    return float(np.min(values))


def _running_max(values: list[float]) -> float:
    if not values:
        return np.nan
    return float(np.max(values))


def _running_range(values: list[float]) -> float:
    if not values:
        return np.nan
    return float(np.max(values) - np.min(values))


if __name__ == "__main__":
    main()
