"""Generate a bike-fit guidance report from per-frame metrics."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import median


def generate_fit_guide(
    records: list[dict],
    output_path: str,
    rider_context: dict | None = None,
    bike_context: dict | None = None,
) -> None:
    """Writes a markdown guide with measured deltas and improvement tips."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = [r for r in records if bool(r.get("pose_success", True))]
    knee_angles = _finite(rows, "knee_angle_deg")
    elbow_angles = _finite(rows, "elbow_angle_deg")
    torso_angles = _finite(rows, "torso_angle_deg")
    hip_closure_angles = _finite(rows, "hip_closure_deg")
    upper_arm_torso_angles = _finite(rows, "upper_arm_torso_angle_deg")
    cycle_knee_bottoms = _finite(rows, "knee_bottom_dead_center_proxy_deg")
    cycle_knee_tops = _finite(rows, "knee_min_angle_proxy_deg")
    cycle_ankle_ranges = _finite(rows, "ankle_articulation_range_deg")

    knee_bottom = _safe_median(_dedupe_consecutive(cycle_knee_bottoms))
    knee_top = _safe_median(_dedupe_consecutive(cycle_knee_tops))
    torso_acute_median = _to_acute_deg(_safe_median(torso_angles))
    elbow_median = _safe_median(elbow_angles)
    hip_closure_median = _safe_median(hip_closure_angles)
    upper_arm_torso_median = _safe_median(upper_arm_torso_angles)
    ankle_articulation_range = _safe_median(_dedupe_consecutive(cycle_ankle_ranges))
    completed_cycle_count = _max_int(rows, "pedal_cycle_completed_count")

    rider_height_cm = _get_num(rider_context, "height_cm")
    rider_inseam_cm = _get_num(rider_context, "inseam_cm")
    crank_length_mm = _get_num(bike_context, "crank_length_mm")
    stem_length_mm = _get_num(bike_context, "stem_length_mm")
    camera_distance_mm = _get_num(bike_context, "camera_distance_mm")
    camera_focal_length_equiv_mm = _get_num(bike_context, "camera_focal_length_equiv_mm")
    camera_target_offset_forward_mm = _get_num(bike_context, "camera_target_offset_forward_mm")
    estimated_mm_per_px_x = _get_num(bike_context, "estimated_mm_per_px_x")
    estimated_mm_per_px_y = _get_num(bike_context, "estimated_mm_per_px_y")
    bike_category = str(bike_context.get("category", "")).lower() if bike_context else ""
    hand_position = str(bike_context.get("hand_position", "hoods")).lower() if bike_context else "hoods"
    camera_profile = str(bike_context.get("camera_profile", "N/A")) if bike_context else "N/A"
    knee_target_low = 140.0
    knee_target_high = 143.0
    knee_min_target = 70.0
    elbow_target_low = 130.0
    elbow_target_high = 160.0
    upper_arm_target_low = 85.0
    upper_arm_target_high = 90.0
    hip_closure_target_low = 45.0
    hip_closure_target_high = 50.0
    ankle_range_target_low = 15.0
    ankle_range_target_high = 20.0
    torso_target_low, torso_target_high = (30.0, 40.0) if hand_position == "drops" else (40.0, 50.0)

    knee_delta = _delta_to_range(knee_bottom, knee_target_low, knee_target_high)
    knee_min_delta = _delta_to_minimum(knee_top, knee_min_target)
    elbow_delta = _delta_to_range(elbow_median, elbow_target_low, elbow_target_high)
    upper_arm_delta = _delta_to_range(upper_arm_torso_median, upper_arm_target_low, upper_arm_target_high)
    hip_closure_delta = _delta_to_range(hip_closure_median, hip_closure_target_low, hip_closure_target_high)
    ankle_range_delta = _delta_to_range(ankle_articulation_range, ankle_range_target_low, ankle_range_target_high)
    torso_delta = _delta_to_range(torso_acute_median, torso_target_low, torso_target_high)
    deg_per_mm = 0.35 * (170.0 / crank_length_mm) if math.isfinite(crank_length_mm) and crank_length_mm > 0 else 0.35
    saddle_adjust_mm = _estimate_saddle_adjustment_mm(knee_bottom, knee_target_low, knee_target_high, deg_per_mm)
    lemond_saddle_height_mm = (
        0.883 * rider_inseam_cm * 10.0 if math.isfinite(rider_inseam_cm) and rider_inseam_cm > 0 else float("nan")
    )
    inseam_height_ratio = (
        rider_inseam_cm / rider_height_cm
        if math.isfinite(rider_inseam_cm) and rider_inseam_cm > 0 and math.isfinite(rider_height_cm) and rider_height_cm > 0
        else float("nan")
    )

    lines = [
        "# Bike Fit Improvement Guide",
        "",
        "## Rider & Bike Context",
        f"- Rider height: {_fmt(rider_height_cm)} cm",
        f"- Rider inseam: {_fmt(rider_inseam_cm)} cm",
        f"- Inseam/height ratio: {_fmt(inseam_height_ratio)}",
        f"- Bike: {bike_context.get('name', 'N/A') if bike_context else 'N/A'}",
        f"- Category: {bike_context.get('category', 'N/A') if bike_context else 'N/A'}",
        f"- Crank length: {_fmt(crank_length_mm)} mm",
        f"- Stem length: {_fmt(stem_length_mm)} mm",
        f"- LeMond saddle-height reference (0.883*inseam): {_fmt(lemond_saddle_height_mm)} mm",
        f"- Camera distance: {_fmt(camera_distance_mm)} mm",
        f"- Camera profile: {camera_profile}",
        f"- Camera focal length equivalent: {_fmt(camera_focal_length_equiv_mm)} mm",
        f"- Camera target offset forward of seatpost: {_fmt(camera_target_offset_forward_mm)} mm",
        f"- Estimated scale X/Y: {_fmt(estimated_mm_per_px_x)} / {_fmt(estimated_mm_per_px_y)} mm per px",
        "",
        "## Session Summary",
        f"- Frames analyzed: {len(records)}",
        f"- Frames with valid pose: {len(rows)}",
        f"- Completed pedal cycles detected: {completed_cycle_count}",
        f"- Knee angle median: {_fmt(_safe_median(knee_angles))} deg",
        f"- Hip closure median: {_fmt(hip_closure_median)} deg",
        f"- Torso angle median (acute): {_fmt(torso_acute_median)} deg",
        f"- Upper arm / torso median: {_fmt(upper_arm_torso_median)} deg",
        f"- Elbow angle median: {_fmt(elbow_median)} deg",
        f"- Hand position target set: {hand_position}",
        f"- Knee angle proxy at bottom of stroke (median across completed cycles): {_fmt(knee_bottom)} deg",
        f"- Knee angle proxy at top of stroke (median across completed cycles): {_fmt(knee_top)} deg",
        f"- Ankle articulation range (median across completed cycles): {_fmt(ankle_articulation_range)} deg",
        "",
        "## Delta To Target Ranges",
        "",
        _delta_line(
            "Knee angle @ bottom of stroke",
            knee_bottom,
            knee_target_low,
            knee_target_high,
            knee_delta,
        ),
        _minimum_line(
            "Minimum knee angle @ top of stroke",
            knee_top,
            knee_min_target,
            knee_min_delta,
        ),
        _delta_line(
            "Elbow angle (median)",
            elbow_median,
            elbow_target_low,
            elbow_target_high,
            elbow_delta,
        ),
        _delta_line(
            "Upper arm / torso angle (median)",
            upper_arm_torso_median,
            upper_arm_target_low,
            upper_arm_target_high,
            upper_arm_delta,
        ),
        _delta_line(
            "Hip closure angle (median)",
            hip_closure_median,
            hip_closure_target_low,
            hip_closure_target_high,
            hip_closure_delta,
        ),
        _delta_line(
            "Ankle articulation range",
            ankle_articulation_range,
            ankle_range_target_low,
            ankle_range_target_high,
            ankle_range_delta,
        ),
        _delta_line(
            f"Torso angle to horizontal (median, acute, {hand_position})",
            torso_acute_median,
            torso_target_low,
            torso_target_high,
            torso_delta,
        ),
        _saddle_delta_line(saddle_adjust_mm),
        "",
        "## Suggestions Based On Your Delta",
        "",
    ]

    lines.extend(_knee_recommendations(knee_bottom, knee_top, saddle_adjust_mm))
    lines.extend(_ankle_recommendations(ankle_articulation_range))
    lines.extend(_cockpit_recommendations(torso_acute_median, upper_arm_torso_median, elbow_median, hand_position, stem_length_mm))
    lines.extend(_hip_recommendations(hip_closure_median, bike_category))

    lines.extend(
        [
            "",
            "## Source Notes",
            "- BikeDynamics saddle height cues: knee angle at full extension close to 141 deg, minimum knee angle not less than 70 deg, ankle articulation roughly 15-20 deg, and saddle sweet spot often within 2-3 mm: https://bikedynamics.co.uk/fit02.htm",
            "- BikeDynamics handlebar reach cues: torso around 40-50 deg on the hoods or 30-40 deg on the drops, minimum hip angle around 45-50 deg for many riders, upper arm around 85-90 deg to torso, and relaxed shoulders with soft elbows: https://bikedynamics.co.uk/fit03.htm",
            "- LeMond saddle-height calculator reference (0.883 * inseam): discussed on the BikeDynamics saddle-height page above.",
            "- Pedal-cycle extrema in this report are estimated from knee-angle turning points in the video, not from a crank sensor.",
            "- Distance calibration is an estimate from camera distance plus a 35mm-equivalent focal length model, assuming the bike plane is approximately parallel to the image plane.",
            "",
            "## Important",
            "- This is educational guidance, not medical advice.",
            "- Make small changes (2-5 mm or 2-3 deg equivalent) and re-test.",
            "- If pain persists, consult a qualified bike fitter or sports physio.",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def _knee_recommendations(knee_bottom: float, knee_top: float, saddle_adjust_mm: float) -> list[str]:
    if not math.isfinite(knee_bottom):
        return ["- Knee angle at the bottom of the stroke could not be estimated reliably; improve marker visibility and retest."]
    if knee_bottom < 140.0:
        saddle_hint = _saddle_hint_line(saddle_adjust_mm, direction="lower")
        return [
            "- Bottom-of-stroke knee angle is low, which suggests the leg is reaching too straight.",
            "- Try lowering saddle slightly (2-5 mm), then re-test.",
            saddle_hint,
            "- Re-check whether ankle articulation also settles into the 15-20 deg corridor.",
        ]
    if knee_bottom > 143.0:
        saddle_hint = _saddle_hint_line(saddle_adjust_mm, direction="raise")
        return [
            "- Bottom-of-stroke knee angle is high, which suggests the knee stays too bent.",
            "- Try raising saddle slightly (2-5 mm), then re-test.",
            saddle_hint,
            "- If top-of-stroke tightness remains, also review crank length and cleat position.",
        ]
    if math.isfinite(knee_top) and knee_top < 70.0:
        return [
            "- Minimum knee angle is below 70 deg near the top of the stroke.",
            "- This can indicate excessive compression at the top; review crank length, cleat setback, and saddle height together.",
        ]
    return ["- Knee angle proxies are within the BikeDynamics saddle-height corridor; keep saddle height and refine other contacts."]


def _ankle_recommendations(ankle_articulation_range: float) -> list[str]:
    if not math.isfinite(ankle_articulation_range):
        return ["- Ankle articulation range is unavailable; verify ankle and forefoot visibility."]
    if ankle_articulation_range > 20.0:
        return [
            "- Ankle articulation range is high, which can support the theory that the saddle is too high.",
            "- Re-test after small saddle reductions and check whether the ankle quiets down.",
        ]
    if ankle_articulation_range < 15.0:
        return [
            "- Ankle articulation range is low, which can support the theory that the saddle is too low.",
            "- If the top of the stroke still feels tight, review crank length as well.",
        ]
    return ["- Ankle articulation sits inside the BikeDynamics corridor; this supports the current saddle-height estimate."]


def _cockpit_recommendations(
    torso_acute_median: float,
    upper_arm_torso_median: float,
    elbow_median: float,
    hand_position: str,
    stem_length_mm: float,
) -> list[str]:
    if not math.isfinite(torso_acute_median):
        return ["- Torso angle is unavailable; improve side-view visibility and retest."]
    torso_low, torso_high = ((30.0, 40.0) if hand_position == "drops" else (40.0, 50.0))
    if torso_acute_median > torso_high or upper_arm_torso_median < 85.0:
        stem_hint = (
            "- Before changing stem length, confirm you are actually riding on the hoods rather than the bar tops."
            if hand_position == "hoods"
            else "- For drops work, confirm hood and bar rotation first before changing the stem."
        )
        return [
            "- Cockpit posture looks relatively compact or upright for the selected hand position.",
            "- A slightly longer and/or lower cockpit may improve the shoulder-to-bar relationship if comfort allows.",
            stem_hint,
        ]
    if torso_acute_median < torso_low or upper_arm_torso_median > 90.0 or elbow_median > 160.0:
        stem_hint = (
            "- With a 110 mm stem, try 100 mm only if handling and front-weight balance remain stable."
            if math.isfinite(stem_length_mm) and stem_length_mm >= 110.0
            else "- Consider a shorter stem or more spacers if hand pressure is high."
        )
        return [
            "- Cockpit posture looks stretched or low for the selected hand position.",
            "- Reduce reach/drop slightly with stem, spacer, or hood-position changes.",
            stem_hint,
            "- Goal is torso and shoulder posture that keeps the shoulders relaxed and elbows soft.",
        ]
    return ["- Cockpit posture is broadly aligned with the BikeDynamics reach cues; evaluate it further on longer rides."]


def _hip_recommendations(hip_closure_median: float, bike_category: str) -> list[str]:
    if not math.isfinite(hip_closure_median):
        return ["- Hip closure angle is unavailable; confirm shoulder and hip landmarks are stable."]
    if hip_closure_median < 45.0:
        return [
            "- Hip closure is tight for a standard road posture.",
            "- Open the hip slightly with bar height, reach reduction, or saddle fore-aft review if comfort or power suffers.",
        ]
    if hip_closure_median > 50.0:
        cat_hint = (
            "- For endurance-road setups, a slightly more open hip is acceptable if comfort is the main goal."
            if "endurance" in bike_category
            else "- If performance is the goal, a slightly lower front end may still be available."
        )
        return [
            "- Hip closure is fairly open, so there may still be room to lower the front end if desired.",
            cat_hint,
        ]
    return ["- Hip closure is in the BikeDynamics sustain range for many riders; keep it unless comfort or power says otherwise."]


def _delta_line(name: str, value: float, low: float, high: float, delta: float) -> str:
    if not math.isfinite(value):
        return f"- {name}: value unavailable (target {low:.1f}-{high:.1f} deg)"
    if not math.isfinite(delta) or abs(delta) < 1e-9:
        return f"- {name}: {_fmt(value)} deg (within {low:.1f}-{high:.1f} deg)"
    direction = "below" if value < low else "above"
    return f"- {name}: {_fmt(value)} deg ({abs(delta):.1f} deg {direction} target {low:.1f}-{high:.1f})"


def _minimum_line(name: str, value: float, minimum: float, delta: float) -> str:
    if not math.isfinite(value):
        return f"- {name}: value unavailable (target >= {minimum:.1f} deg)"
    if not math.isfinite(delta) or abs(delta) < 1e-9:
        return f"- {name}: {_fmt(value)} deg (meets >= {minimum:.1f} deg)"
    return f"- {name}: {_fmt(value)} deg ({abs(delta):.1f} deg below minimum {minimum:.1f})"


def _finite(rows: list[dict], key: str) -> list[float]:
    out: list[float] = []
    for row in rows:
        val = row.get(key, float("nan"))
        try:
            v = float(val)
        except Exception:
            continue
        if math.isfinite(v):
            out.append(v)
    return out


def _safe_median(values: list[float]) -> float:
    return float(median(values)) if values else float("nan")


def _dedupe_consecutive(values: list[float], tolerance: float = 1e-6) -> list[float]:
    deduped: list[float] = []
    for value in values:
        if not deduped or abs(value - deduped[-1]) > tolerance:
            deduped.append(value)
    return deduped


def _max_int(rows: list[dict], key: str) -> int:
    values: list[int] = []
    for row in rows:
        try:
            value = int(row.get(key, -1))
        except Exception:
            continue
        if value >= 0:
            values.append(value)
    return max(values) if values else 0


def _to_acute_deg(angle: float) -> float:
    if not math.isfinite(angle):
        return float("nan")
    wrapped = angle % 180.0
    return min(wrapped, 180.0 - wrapped)


def _delta_to_range(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return float("nan")
    if value < low:
        return value - low
    if value > high:
        return value - high
    return 0.0


def _delta_to_minimum(value: float, minimum: float) -> float:
    if not math.isfinite(value):
        return float("nan")
    if value < minimum:
        return value - minimum
    return 0.0


def _fmt(value: float) -> str:
    if not math.isfinite(value):
        return "NaN"
    return f"{value:.1f}"


def _get_num(ctx: dict | None, key: str) -> float:
    if not ctx:
        return float("nan")
    try:
        v = float(ctx.get(key, float("nan")))
    except Exception:
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def _estimate_saddle_adjustment_mm(
    knee_bottom_deg: float,
    low: float,
    high: float,
    deg_per_mm: float,
) -> float:
    if not math.isfinite(knee_bottom_deg) or deg_per_mm <= 0:
        return float("nan")
    if low <= knee_bottom_deg <= high:
        return 0.0
    nearest = low if knee_bottom_deg < low else high
    # Positive mm = raise saddle, negative mm = lower saddle.
    return (knee_bottom_deg - nearest) / deg_per_mm


def _saddle_delta_line(saddle_adjust_mm: float) -> str:
    if not math.isfinite(saddle_adjust_mm):
        return "- Saddle-height delta estimate: unavailable"
    if abs(saddle_adjust_mm) < 1e-9:
        return "- Saddle-height delta estimate: within target range"
    direction = "raise" if saddle_adjust_mm > 0 else "lower"
    return f"- Saddle-height delta estimate: {abs(saddle_adjust_mm):.1f} mm ({direction}), apply gradually"


def _saddle_hint_line(saddle_adjust_mm: float, direction: str) -> str:
    if not math.isfinite(saddle_adjust_mm):
        return "- Estimated saddle delta unavailable; proceed by 2-5 mm steps only."
    mm = abs(saddle_adjust_mm)
    if mm < 3:
        return f"- Estimated change is small (~{mm:.1f} mm {direction}). Start with 2-3 mm."
    return f"- Estimated total change is ~{mm:.1f} mm {direction}, but apply in 2-5 mm steps with re-tests."
