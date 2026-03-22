"""Bike geometry profiles used to contextualize fit guidance."""

from __future__ import annotations


ENDURANCE_ROAD = "endurance_road"

BIKE_PROFILES: dict[str, dict] = {
    "canyon_endurace_cf_7": {
        "name": "Canyon Endurace CF 7",
        "category": ENDURANCE_ROAD,
        "wheels": "700c",
        "stack_mm": 611.0,
        "reach_mm": 387.0,
        "stack_reach_ratio": 1.58,
        "top_tube_mm": 558.0,
        "seat_tube_mm": 552.0,
        "seat_tube_angle_deg": 73.5,
        "head_tube_mm": 186.0,
        "head_tube_angle_deg": 73.0,
        "bb_drop_mm": 73.0,
        "bb_height_mm": 263.0,
        "front_center_mm": 602.0,
        "chainstay_mm": 415.0,
        "wheelbase_mm": 1006.0,
        "rake_mm": 44.0,
        "trail_mm": 58.0,
        "standover_mm": 838.0,
        "stem_length_mm": 110.0,
        "crank_length_mm": 172.5,
        "handlebar_width_mm": 440.0,
    }
}


def get_bike_profile(model_key: str | None) -> dict | None:
    if not model_key:
        return None
    return BIKE_PROFILES.get(model_key.strip().lower())
