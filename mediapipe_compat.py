"""Compatibility helpers for MediaPipe imports across package variants."""

from __future__ import annotations

import sys


def get_mediapipe_module():
    """Returns the imported mediapipe module."""
    try:
        import mediapipe as mp  # type: ignore
    except Exception as exc:
        raise ImportError(
            "Failed to import mediapipe. Install dependencies with: pip install -r requirements.txt"
        ) from exc
    return mp


def try_get_mediapipe_solutions():
    """Returns MediaPipe solutions module when available, else None."""
    mp = get_mediapipe_module()

    if hasattr(mp, "solutions"):
        return mp.solutions

    try:
        from mediapipe.python import solutions as mp_solutions  # type: ignore

        return mp_solutions
    except Exception:
        return None


def require_pose_backend_hint() -> str:
    """Returns a concise backend hint with current Python and MediaPipe versions."""
    mp = get_mediapipe_module()
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    mp_ver = getattr(mp, "__version__", "unknown")
    return (
        f"MediaPipe solutions API is unavailable (python={py_ver}, mediapipe={mp_ver}). "
        "Use MediaPipe Tasks Pose Landmarker with a local .task model file."
    )
