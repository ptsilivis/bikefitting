"""I/O utilities for video and CSV in the bike-fit prototype."""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd


def open_video_capture(input_path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open input video: {input_path}")
    return cap


def open_video_writer(output_path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise ValueError(f"Could not open output writer: {output_path}")
    return writer


def save_metrics_csv(records: list[dict], csv_path: str) -> None:
    output = Path(csv_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(output, index=False)
