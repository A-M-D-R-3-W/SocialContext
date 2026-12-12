import json
import math
from pathlib import Path

import numpy as np


GP_FRAME_FIELDS = [
    "frame_index", "timestamp_s", "status", "reason", "width", "height", "detected_people",
    "projected_people", "unprojected_people", "groups", "plane_inlier_fraction",
    "instantaneous_groups", "held_groups", "confirmed_tracks", "tentative_tracks", "lost_tracks",
    "projection_failure_counts", "normal_fallback", "normal_reset", "intrinsics_reset",
    "current_floor_support", "scale_correction",
]


def gp_json_safe(value):
    if isinstance(value, np.ndarray):
        return gp_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return gp_json_safe(value.item())
    if isinstance(value, dict):
        return {str(key): gp_json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [gp_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def gp_frame_summary(prediction):
    width, height = prediction["image_size_wh"]
    geometry = prediction.get("stabilization_geometry", {})
    return {
        "frame_index": prediction["frame_index"], "timestamp_s": prediction["timestamp_s"],
        "status": prediction["status"], "reason": prediction["reason"],
        "width": width, "height": height,
        "detected_people": prediction.get("detected_people_count"),
        "projected_people": prediction.get("projected_people_count"),
        "unprojected_people": prediction.get("unprojected_people_count"),
        "groups": prediction.get("group_count"),
        "plane_inlier_fraction": prediction.get("sample_inlier_fraction"),
        "instantaneous_groups": prediction.get("instantaneous_group_count"),
        "held_groups": prediction.get("held_group_count"),
        "confirmed_tracks": prediction.get("confirmed_track_count"),
        "tentative_tracks": prediction.get("tentative_track_count"),
        "lost_tracks": len(prediction["lost_tracks"]),
        "projection_failure_counts": json.dumps(prediction.get("projection_failure_counts", {})),
        **{key: geometry.get(key) for key in
           ("normal_fallback", "normal_reset", "intrinsics_reset", "current_floor_support", "scale_correction")},
    }
