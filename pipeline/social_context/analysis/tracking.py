from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..settings import GP_TRACK_LOST_SECONDS, GP_TRACK_GMC_METHOD, GP_PERSON_CONF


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


class GPVideoTracker:
    def __init__(self, processed_fps):
        import ultralytics
        if ultralytics.__version__ != "8.4.215":
            raise RuntimeError(
                "This pipeline expects ultralytics==8.4.215. "
                "Install the dependencies from pipeline/requirements.txt and rerun the pipeline."
            )
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import YAML
        from ultralytics.trackers.basetrack import TrackState
        self.TrackState = TrackState
        cfg = YAML.load(Path(ultralytics.__file__).parent / "cfg/trackers/botsort.yaml")
        cfg.update(track_buffer=max(1, int(np.ceil(processed_fps * GP_TRACK_LOST_SECONDS))),
                   gmc_method=GP_TRACK_GMC_METHOD, with_reid=False,
                   track_high_thresh=min(0.25, GP_PERSON_CONF),
                   track_low_thresh=min(0.10, GP_PERSON_CONF),
                   new_track_thresh=min(0.25, GP_PERSON_CONF))
        self.tracker = BOTSORT(SimpleNamespace(**cfg))
        self.last_seen = {}

    def update(self, detections, bgr, timestamp):
        valid_indices = [i for i, p in enumerate(detections)
                         if np.isfinite(p["box_xyxy"]).all() and np.isfinite(p["detection_confidence"])
                         and p["box_xyxy"][2] > p["box_xyxy"][0] and p["box_xyxy"][3] > p["box_xyxy"][1]]
        data = GPTrackerDetections([detections[i]["box_xyxy"] for i in valid_indices],
                                   [detections[i]["detection_confidence"] for i in valid_indices])
        self.tracker.update(data, bgr)
        assigned = set()
        for track in self.tracker.tracked_stracks:
            if track.state != self.TrackState.Tracked or track.frame_id != self.tracker.frame_id:
                continue
            index = int(track.idx)
            if not 0 <= index < len(valid_indices):
                continue
            index = valid_indices[index]
            if index in assigned:
                continue
            assigned.add(index)
            tid = int(track.track_id)
            detections[index].update(track_id=tid, label=f"T{tid}",
                                     tracking_status="confirmed" if track.is_activated else "tentative")
            self.last_seen[tid] = float(timestamp)

        lost = []
        live = {p["track_id"] for p in detections if p["track_id"] is not None}
        for track in self.tracker.lost_stracks:
            tid = int(track.track_id)
            age = timestamp - self.last_seen.get(tid, -float("inf"))
            if track.state != self.TrackState.Lost or not 0 <= age <= GP_TRACK_LOST_SECONDS:
                continue
            live.add(tid)
            lost.append({"track_id": tid, "label": f"T{tid}", "observed": False,
                         "tracking_status": "predicted", "box_xyxy": np.asarray(track.xyxy).copy(),
                         "last_observed_age_s": float(age), "projection_status": "unavailable",
                         "projection_reason": "no_current_detection", "ground_xy": None,
                         "camera_xyz": None, "temporal_group_id": None})
        self.last_seen = {tid: value for tid, value in self.last_seen.items() if tid in live}
        return lost, live
