"""Coordinate per-frame inference, geometry, stabilization, tracking, and grouping."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO

import cv2
import numpy as np

from ..analysis.body_orientation import gp_assign_body_orientation
from ..analysis.geometry import gp_fit_plane, gp_plane_axes
from ..analysis.grouping import GPGroupMemory, gp_assign_groups
from ..analysis.person_geometry import gp_project_detections, gp_assign_bubbles
from ..analysis.stabilization import GPStabilizer
from ..analysis.tracking import GPVideoTracker
from ..settings import (
    GP_BODY_ENABLED,
    GP_DA3_FLOOR_MEDIAN_Z,
    GP_MAX_IMAGE_SIDE,
    GP_MAX_RANGE,
    GP_PERSONAL_SPACE_K,
)


def gp_new_video_state(processed_fps):
    return {"tracker": GPVideoTracker(processed_fps), "group_memory": GPGroupMemory(),
            "stabilizer": GPStabilizer(), "partial_prediction": None}


def gp_resize_video_frame(frame):
    h, w = frame.shape[:2]
    factor = min(1., GP_MAX_IMAGE_SIDE / max(h, w))
    size = (max(2, int(round(w * factor)) // 2 * 2), max(2, int(round(h * factor)) // 2 * 2))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size != (w, h) else frame.copy()


def gp_empty_view(frame_index, timestamp, image_hw):
    height, width = image_hw
    return {
        "schema_version": 4, "frame_index": frame_index, "timestamp_s": timestamp,
        "timestamp_basis": "frame_index / effective_input_fps", "view": "stabilized",
        "status": "ok", "reason": "", "units": "scene_relative", "identity_scope": "video_run",
        "image_size_wh": [width, height], "people": [], "projected_people": [], "lost_tracks": [],
        "instantaneous_groups": [], "groups": [], "grouping_available": False,
        "detected_people_count": 0, "projected_people_count": 0, "unprojected_people_count": 0,
        "group_count": 0, "instantaneous_group_count": None, "held_group_count": 0,
    }


def gp_finish_stabilized_view(view, geometry, body_detections, image_hw, state, live_ids, geometry_error):
    timestamp = view["timestamp_s"]
    detections, lost = view["people"], view["lost_tracks"]
    stabilizer = state["stabilizer"]
    if geometry is None:
        view.update(status="skipped", reason=geometry_error or "geometry unavailable")
        projected = gp_project_detections(detections, image_hw, geometry_error=view["reason"])
        stabilizer.measurements(detections, None, image_hw, timestamp)
        instantaneous_groups = []
    else:
        view.update(geometry)
        K, normal, offset = geometry["intrinsics"], geometry["normal"], geometry["offset"]
        projected = gp_project_detections(detections, image_hw, K, normal, offset)

        stabilizer.measurements(detections, geometry, image_hw, timestamp)
        reference_height, height_count, height_source = gp_assign_bubbles(projected, K, normal, image_hw)
        measured_reference = reference_height
        reference_height = stabilizer.heights(projected, reference_height, geometry, timestamp)
        matched = gp_assign_body_orientation(projected, body_detections, normal, reference_height)
        stabilizer.headings(projected, geometry, timestamp)
        (instantaneous_groups, pairs, individuals, available, candidates, orientation_pairs,
         rejected, unknown) = gp_assign_groups(projected, reference_height)
        available = bool(available and (not detections or projected))
        view.update(reference_height_relative=reference_height, measurement_reference_height_relative=measured_reference,
                    reference_height_sample_count=height_count, reference_height_source=height_source,
                    personal_space_k=GP_PERSONAL_SPACE_K, instantaneous_groups=instantaneous_groups,
                    instantaneous_group_count=len(instantaneous_groups) if available else None, grouping_available=available,
                    proximity_pairs=pairs, candidate_groups=candidates, orientation_pairs=orientation_pairs,
                    orientation_rejected=rejected, orientation_unknown=unknown, individuals=individuals,
                    body_orientation_matched_count=matched)
    for person in projected:
        person["instantaneous_group_id"] = person.get("group_id")
    memory = state["group_memory"]
    groups = memory.update(detections, instantaneous_groups, lost, live_ids, timestamp)
    view.update(projected_people=projected, projected_people_count=len(projected),
                unprojected_people_count=len(detections) - len(projected),
                projection_failure_counts=dict(Counter(p["projection_reason"] for p in detections
                                                      if p["projection_status"] != "valid")),
                groups=groups, group_count=len(groups), held_group_count=sum(g["status"] == "held" for g in groups),
                confirmed_track_count=sum(p["tracking_status"] == "confirmed" for p in detections),
                tentative_track_count=sum(p["tracking_status"] == "tentative" for p in detections))


class GPFrameProcessor:
    def __init__(self, *, ground_segmenter, depth_estimator, person_detector, body_worker):
        self.ground_segmenter = ground_segmenter
        self.depth_estimator = depth_estimator
        self.person_detector = person_detector
        self.body_worker = body_worker

    def process_frame(self, bgr, timestamp_s, frame_index, state):
        image_hw = bgr.shape[:2]
        height, width = image_hw
        result = gp_empty_view(frame_index, timestamp_s, image_hw)
        state["partial_prediction"] = result
        detections = self.person_detector.detect(bgr, frame_index)
        lost, live_ids = state["tracker"].update(detections, bgr, timestamp_s)
        result.update(
            people=detections, lost_tracks=lost, detected_people_count=len(detections),
            unprojected_people_count=len(detections),
        )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        visuals = {"rgb": rgb}
        geometry = stabilized_geometry = None
        geometry_error = None

        # Geometry can fail on a usable video frame. Keep tracking and group memory running.
        stage = "segmentation_ground"
        try:
            visible, inferred = self.ground_segmenter.predict_masks(bgr)
            visuals.update(visible=visible, inferred=inferred)
            interior = cv2.erode(visible.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

            stage = "depth"
            with redirect_stdout(StringIO()):
                depth, intrinsics, depth_scale = self.depth_estimator.predict(rgb, interior)

            stage = "plane_geometry"
            rows, cols = np.indices((height, width))
            rays = np.stack([cols, rows, np.ones_like(cols)], axis=-1) @ np.linalg.inv(intrinsics).T
            points = rays * depth[..., None]
            valid = (np.isfinite(points).all(axis=-1) & (points[..., 2] > 0.2)
                     & (np.linalg.norm(points, axis=-1) < GP_MAX_RANGE))
            floor_points = points[interior & valid]
            del points, rays, depth, rows, cols

            normal, offset, support = gp_fit_plane(floor_points)
            right, forward = gp_plane_axes(normal)
            geometry = {
                "normal": normal, "offset": offset, "intrinsics": intrinsics,
                "ground_origin_camera_xyz": -offset * normal, "ground_right": right, "ground_forward": forward,
                "sample_inlier_fraction": support, "depth_scale": depth_scale,
                "normalization": f"median interior visible-floor Z = {GP_DA3_FLOOR_MEDIAN_Z} relative units",
            }
        except ValueError as error:
            geometry_error = f"{stage}: {error}"
        else:
            try:
                stabilized_geometry, result["stabilization_geometry"] = state["stabilizer"].geometry(
                    geometry, floor_points, image_hw, timestamp_s
                )
            except ValueError as error:
                geometry_error = str(error)
                result["stabilization_geometry"] = {"mode": "unavailable", "reason": geometry_error}
            del floor_points

        body_detections = self.body_worker.predict(bgr) if GP_BODY_ENABLED and geometry is not None else []
        gp_finish_stabilized_view(result, stabilized_geometry, body_detections, image_hw, state, live_ids, geometry_error)
        state["stabilizer"].prune(live_ids)
        return result, visuals
