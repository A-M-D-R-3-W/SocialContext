"""Predict visible ground and ground inferred beneath occluders."""

import cv2
import numpy as np
from ultralytics import YOLO


class GPGroundSegmenter:
    def __init__(self, device, model_path):
        self.device = device
        self.model = YOLO(model_path)

        ground_classes = {
            "floor",
            "rug",
            "road",
            "sidewalk",
            "path",
            "grass",
            "earth",
        }

        self.floor_ids = [
            class_id
            for class_id, name in self.model.names.items()
            if name.lower() in ground_classes
        ]

        if not self.floor_ids:
            raise ValueError("No matching ground classes found.")

        self.occluder_ids = [
            class_id
            for class_id, name in self.model.names.items()
            if name.lower() in {"person", "bicycle"}
        ]

    def predict_masks(self, bgr):
        height, width = bgr.shape[:2]
        result = self.model.predict(source=bgr, imgsz=640, device=self.device, save=False, verbose=False)[0]
        labels = result.semantic_mask.data.cpu().numpy().squeeze()
        if labels.shape != (height, width):
            labels = cv2.resize(
                labels.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST
            )

        visible = np.isin(labels, self.floor_ids)
        occluders = np.isin(labels, self.occluder_ids)
        if not visible.any() or not occluders.any():
            return visible, np.zeros_like(visible)

        interpolated = cv2.inpaint(
            visible.astype(np.uint8) * 255,
            occluders.astype(np.uint8) * 255,
            inpaintRadius=5,
            flags=cv2.INPAINT_NS,
        )
        return visible, occluders & (interpolated >= 128) & ~visible
