import math
from pathlib import Path

import cv2


def gp_probe_video(path, fps_override=None):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}. Edit GP_VIDEO_PATH above.")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open {path}; check the codec/file.")
        reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps = reported_fps if fps_override is None else float(fps_override)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid FPS; set GP_FPS_OVERRIDE to the recording FPS.")
        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first = capture.read()
        if not ok or first is None:
            raise RuntimeError("The video opened but its first frame could not be decoded.")
        height, width = first.shape[:2]
        return {"path": str(path), "fps": fps,
                "reported_fps": reported_fps,
                "frame_count_reported": int(count) if math.isfinite(count) and count > 0 else None,
                "width": width, "height": height}
    finally:
        capture.release()
