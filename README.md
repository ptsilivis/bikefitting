# Bike Fit Pose App

Side-view bike fit analysis from prerecorded video using MediaPipe Pose, optional sticker-assisted tracking, and optional camera-distance-based scale estimation.

## What It Does
- Detects a rider from side-view video
- Measures bike-fit angles frame by frame
- Tracks pedal-cycle extrema for BDC/TDC-style knee checks
- Generates:
  - an annotated output video
  - a per-frame CSV
  - a markdown fit guide
- Optionally refines joints with colored stickers
- Optionally estimates `mm` from `px` using camera distance and lens profile

## Current Fit Metrics
- Knee angle
- Hip closure angle
- Torso angle to horizontal
- Upper-arm-to-torso angle
- Elbow angle
- Ankle angle
- Knee bottom-of-stroke proxy
- Knee top-of-stroke proxy
- Ankle articulation range
- Knee-to-pedal and knee-to-forefoot horizontal offsets

## Repository Setup
```bash
cd bike_fit_pose_app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Important:
- Python `3.14` is expected.
- If `mediapipe.solutions` is unavailable, the app uses MediaPipe Tasks.
- In Tasks mode you must provide a `.task` model file, typically `pose_landmark_detection_full.task`.

## Main Command Template
```bash
python3 app.py \
  --input /path/to/input_video.MOV \
  --output /path/to/annotated_output.mp4 \
  --csv /path/to/metrics.csv \
  --guide-output /path/to/fit_guide.md \
  --pose-model /path/to/pose_landmark_detection_full.task \
  --slowmo-factor 4.0 \
  --annotation-scale 3 \
  --hand-position hoods \
  --crank-length-mm 172.5
```

## Run Without Markers
Use this for standard recordings without stickers.

```bash
python3 app.py \
  --input input_video.MOV \
  --output annotated_output.mp4 \
  --csv metrics.csv \
  --guide-output fit_guide.md \
  --pose-model pose_landmark_detection_full.task \
  --slowmo-factor 4.0 \
  --annotation-scale 3 \
  --hand-position hoods \
  --crank-length-mm 172.5
```

## Run With Camera Calibration Estimate
Use this when you know the camera distance and lens profile and want estimated `mm` outputs in addition to `px`.

For your current setup:
- camera distance: `1730 mm`
- target point: `200 mm` in front of the seatpost
- iPhone 15 Pro `1x` lens: `24 mm` full-frame equivalent

```bash
python3 app.py \
  --input input_video.MOV \
  --output annotated_output.mp4 \
  --csv metrics.csv \
  --guide-output fit_guide.md \
  --pose-model pose_landmark_detection_full.task \
  --slowmo-factor 4.0 \
  --annotation-scale 3 \
  --hand-position hoods \
  --crank-length-mm 172.5 \
  --camera-distance-mm 1730 \
  --camera-profile iphone15pro-main-1x \
  --camera-target-offset-forward-mm 200
```

## Run With Markers
Use this when the rider has colored stickers on key landmarks.

Recommended sticker points:
- shoulder
- elbow
- wrist
- hip
- knee
- ankle
- heel
- forefoot / toe marker

Example:
```bash
python3 app.py \
  --input stickers_hoods_1.MOV \
  --output output_stickers_1.mp4 \
  --csv metrics_sticker_1.csv \
  --guide-output fit_guide_stickers_1.md \
  --pose-model pose_landmark_detection_full.task \
  --slowmo-factor 4.0 \
  --annotation-scale 3 \
  --hand-position hoods \
  --crank-length-mm 172.5 \
  --camera-distance-mm 1730 \
  --camera-profile iphone15pro-main-1x \
  --camera-target-offset-forward-mm 200 \
  --marker-detection assisted \
  --marker-color-preset neon_green \
  --marker-search-radius-px 60 \
  --marker-knee-search-radius-px 40 \
  --marker-foot-search-radius-px 110 \
  --marker-memory-weight 0.75 \
  --marker-carry-distance-px 30
```

## Marker Tuning
General controls:
- `--marker-detection assisted`
- `--marker-color-preset neon_green|neon_orange|yellow|pink|red`
- `--marker-search-radius-px 60`

Knee-specific stabilization:
- `--marker-knee-search-radius-px 45`
- `--marker-memory-weight 0.65`
- `--marker-carry-distance-px 35`

Toe / forefoot-specific search:
- `--marker-foot-search-radius-px 90`

Practical guidance:
- Use matte round stickers
- Use one strong color only
- Keep clothing and background plain
- Make the toe marker slightly larger than the others

## Calibration Notes
The app can estimate `mm/px` from:
- camera distance to bike plane
- 35mm-equivalent focal length

Built-in camera profiles:
- `iphone15pro-main-1x` = `24 mm`
- `iphone15pro-ultrawide-0.5x` = `13 mm`
- `iphone15pro-tele-3x` = `77 mm`

This is useful for relative comparisons and approximate real-world offsets. It is not metrology-grade calibration.

## Important CLI Options
- `--input`: input video path
- `--output`: annotated output video path
- `--csv`: per-frame metrics CSV
- `--guide-output`: markdown fit guide
- `--pose-model`: MediaPipe `.task` file
- `--slowmo-factor`: slower output playback
- `--annotation-scale`: larger overlays
- `--hand-position hoods|drops`: selects torso target corridor
- `--crank-length-mm`: used in saddle-height delta estimation
- `--bike-model canyon_endurace_cf_7`: built-in geometry profile
- `--camera-distance-mm`: estimated camera-to-bike-plane distance
- `--camera-profile`: built-in lens profile
- `--camera-focal-length-equiv-mm`: manual focal length override
- `--camera-target-offset-forward-mm`: metadata note for where the camera was aimed
- `--marker-detection off|assisted`: enable sticker-assisted tracking
- `--marker-color-preset`: sticker color preset
- `--marker-search-radius-px`: general sticker search radius
- `--marker-knee-search-radius-px`: tighter knee-specific search radius
- `--marker-foot-search-radius-px`: larger toe-specific search radius
- `--marker-memory-weight`: temporal bias toward previous sticker position
- `--marker-carry-distance-px`: carry previous marker when close enough

## Output Files
The app writes:
- annotated video: `.mp4`
- CSV metrics: `.csv`
- fit guide: `.md`

Useful CSV fields include:
- `knee_bottom_dead_center_proxy_deg`
- `knee_min_angle_proxy_deg`
- `ankle_articulation_range_deg`
- `knee_pedal_horizontal_offset_px`
- `knee_pedal_horizontal_offset_mm`
- `knee_forefoot_horizontal_offset_px`
- `knee_forefoot_horizontal_offset_mm`
- `marker_joint_count`
- `shoulder_source`
- `hip_source`
- `knee_source`
- `ankle_source`
- `foot_index_source`
- `estimated_mm_per_px_x`
- `estimated_mm_per_px_y`

## Fit Targets
The current overlay and guide are aligned to the BikeDynamics references:
- Saddle height: https://bikedynamics.co.uk/fit02.htm
- Reach / front end: https://bikedynamics.co.uk/fit03.htm

Current practical targets:
- Knee angle at bottom of stroke: `140-143°`
- Minimum knee angle at top of stroke: `>=70°`
- Ankle articulation: `15-20°`
- Torso angle on hoods: `40-50°`
- Torso angle on drops: `30-40°`
- Upper arm to torso: `85-90°`
- Elbow angle: practical comfort corridor `130-160°`

## Notes
- Assumes one rider, fixed camera, side view.
- Angles are generally more reliable than distances.
- `mm` outputs are estimated, not exact.
- Sticker refinement only overrides a joint when a valid color blob is found near the predicted location.
- Toe and knee marker tracking have dedicated refinement paths, because those joints are the noisiest.
