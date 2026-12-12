import numpy as np


class GPTrackerDetections:
    def __init__(self, boxes, scores):
        self.xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(scores, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)

    @property
    def xywh(self):
        boxes = self.xyxy.copy()
        boxes[:, :2] = (self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2
        boxes[:, 2:] = self.xyxy[:, 2:] - self.xyxy[:, :2]
        return boxes

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return GPTrackerDetections(self.xyxy[index], self.conf[index])
