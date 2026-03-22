"""Configuration values for the bike fit pose prototype."""

from dataclasses import asdict
from dataclasses import dataclass


@dataclass(frozen=True)
class PoseConfig:
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_complexity: int = 1
    visibility_threshold: float = 0.5
    foot_visibility_threshold: float = 0.35
    side_selection_mode: str = "per_frame"  # "per_frame" or "dominant_video_side"
    landmark_smoothing_alpha: float = 0.35  # Higher = more responsive, lower = smoother.


@dataclass(frozen=True)
class DrawConfig:
    font_scale: float = 0.6
    font_thickness: int = 2
    point_radius: int = 5
    line_thickness: int = 2
    skeleton_thickness: int = 1
    skeleton_circle_radius: int = 1
    text_color_bgr: tuple[int, int, int] = (255, 255, 255)
    angle_color_bgr: tuple[int, int, int] = (70, 220, 70)
    distance_color_bgr: tuple[int, int, int] = (70, 180, 255)
    frame_counter_color_bgr: tuple[int, int, int] = (255, 220, 70)
    skeleton_color_bgr: tuple[int, int, int] = (0, 255, 255)
    side_left_color_bgr: tuple[int, int, int] = (255, 100, 100)
    side_right_color_bgr: tuple[int, int, int] = (100, 180, 255)

    def scaled(self, factor: float) -> "DrawConfig":
        scale = max(0.5, float(factor))
        data = asdict(self)
        data["font_scale"] = self.font_scale * scale
        data["font_thickness"] = max(1, int(round(self.font_thickness * scale)))
        data["point_radius"] = max(1, int(round(self.point_radius * scale)))
        data["line_thickness"] = max(1, int(round(self.line_thickness * scale)))
        data["skeleton_thickness"] = max(1, int(round(self.skeleton_thickness * scale)))
        data["skeleton_circle_radius"] = max(1, int(round(self.skeleton_circle_radius * scale)))
        return DrawConfig(**data)


POSE_CONFIG = PoseConfig()
DRAW_CONFIG = DrawConfig()
DEFAULT_HAND_POSITION = "hoods"

# Minimal static reference for side-view KOPS-style debug metric.
# Coordinates are normalized to frame width/height and should be adjusted per setup.
PEDAL_CENTER_NORM_X = 0.62
PEDAL_CENTER_NORM_Y = 0.80
ENABLE_FOREFOOT_OFFSET = True

# BikeDynamics-oriented targets in degrees.
# Sources:
# - Saddle height: https://bikedynamics.co.uk/fit02.htm
# - Handlebar reach: https://bikedynamics.co.uk/fit03.htm
ANGLE_TARGET_RANGES_DEG = {
    "knee_angle_bottom_dead_center_deg": (140.0, 143.0),
    "minimum_knee_angle_deg": (70.0, 180.0),
    "ankle_articulation_range_deg": (15.0, 20.0),
    "hip_closure_deg": (45.0, 50.0),
    "torso_angle_deg_acute_hoods": (40.0, 50.0),
    "torso_angle_deg_acute_drops": (30.0, 40.0),
    "upper_arm_torso_angle_deg": (85.0, 90.0),
    "elbow_angle_deg": (130.0, 160.0),
}

ANGLE_COLOR_IN_RANGE = (70, 220, 70)  # green
ANGLE_COLOR_BELOW_RANGE = (0, 170, 255)  # orange
ANGLE_COLOR_ABOVE_RANGE = (40, 40, 255)  # red


def get_torso_target_range(hand_position: str) -> tuple[float, float]:
    if hand_position == "drops":
        return ANGLE_TARGET_RANGES_DEG["torso_angle_deg_acute_drops"]
    return ANGLE_TARGET_RANGES_DEG["torso_angle_deg_acute_hoods"]
