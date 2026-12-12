"""Detect people and pose keypoints and build initial detection records."""

from ultralytics import YOLO

from ..settings import GP_PERSON_CONF, GP_PERSON_ANCHOR, GP_UNPROJECTED_COLOR


class GPPersonDetector:
    def __init__(self, device, model_path):
        self.device = device
        self.model = YOLO(model_path)

    def detect(self, bgr, frame_index):
        result = self.model.predict(source=bgr, imgsz=960, conf=GP_PERSON_CONF, device=self.device, verbose=False)[0]
        if result.boxes is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        has_keypoints = (result.keypoints is not None and result.keypoints.conf is not None)
        xy = result.keypoints.xy.cpu().numpy() if has_keypoints else None
        conf = result.keypoints.conf.cpu().numpy() if has_keypoints else None
        detections = []
        for i, (box, score) in enumerate(zip(boxes, scores)):
            available = has_keypoints and i < len(xy) and xy.shape[1] >= 17
            detection_id = f"D{frame_index}_{i + 1}"
            detections.append({
                "detection_index": i, "detection_id": detection_id, "label": detection_id,
                "track_id": None, "tracking_status": "unassigned", "observed": True,
                "box_xyxy": box.copy(), "detection_confidence": float(score),
                "keypoints_available": bool(available),
                "keypoints_xy": xy[i].copy() if available else None,
                "keypoints_confidence": conf[i].copy() if available else None,
                "ankle_confidence": conf[i, [15, 16]].copy() if available else None,
                "projection_status": "unavailable", "projection_reason": "not_processed",
                "projection_reasons": [], "anchor_method": GP_PERSON_ANCHOR, "anchor_uv": None,
                "camera_xyz": None, "ground_xy": None, "height_relative": None,
                "bubble_radius_relative": None, "group_id": None, "group_status": "position_unknown",
                "color_rgb": GP_UNPROJECTED_COLOR,
            })
        return detections
