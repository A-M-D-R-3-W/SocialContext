import numpy as np

from .geometry import gp_plane_axes, gp_intersect_plane, gp_body_direction
from ..settings import (
    GP_ANCHOR_BETA,
    GP_ANCHOR_MIN_CUTOFF,
    GP_BOX_BETA,
    GP_BOX_MIN_CUTOFF,
    GP_FILTER_RESET_SECONDS,
    GP_HEADING_BETA,
    GP_HEADING_MIN_CUTOFF,
    GP_HEIGHT_BETA,
    GP_HEIGHT_MIN_CUTOFF,
    GP_JOINT_BETA,
    GP_JOINT_MIN_CUTOFF,
    GP_KEYPOINT_CONF,
    GP_K_JUMP_RATIO,
    GP_K_MIN_CUTOFF,
    GP_NORMAL_BETA,
    GP_NORMAL_MIN_CUTOFF,
    GP_NORMAL_RESET_DEG,
    GP_PERSONAL_SPACE_K,
    GP_PLANE_TOLERANCE,
    GP_SCALE_BETA,
    GP_SCALE_MIN_CUTOFF,
    GP_SMOOTH_ANCHORS,
    GP_SMOOTH_BOXES,
    GP_SMOOTH_HEADINGS,
    GP_SMOOTH_HEIGHT,
    GP_SMOOTH_INTRINSICS,
    GP_SMOOTH_KEYPOINTS,
    GP_SMOOTH_PLANE,
    GP_SMOOTH_SCALE,
    GP_STABILIZATION_ENABLED,
    GP_STABILIZE_GEOMETRY,
    GP_STAB_MIN_PLANE_SUPPORT,
)


class GPOneEuro:
    def __init__(self, minimum_cutoff, beta=0.):
        if minimum_cutoff <= 0 or beta < 0:
            raise ValueError("Filter cutoffs must be positive and beta nonnegative.")
        self.minimum_cutoff = float(minimum_cutoff)
        self.beta = float(beta)
        self.reset_seconds = GP_FILTER_RESET_SECONDS
        self.timestamp = self.raw = self.value = self.velocity = None

    @staticmethod
    def alpha(cutoff, dt):
        return 1. / (1. + 1. / (2. * np.pi * cutoff * dt))

    def reset(self, sample, timestamp):
        sample = np.asarray(sample, dtype=np.float64)
        if not np.isfinite(sample).all() or not np.isfinite(timestamp):
            raise ValueError("Filter sample and time must be finite.")
        self.timestamp = float(timestamp)
        self.raw = self.value = sample.copy()
        self.velocity = np.zeros_like(sample)
        return sample.copy()

    def update(self, sample, timestamp):
        sample = np.asarray(sample, dtype=np.float64)
        if not np.isfinite(sample).all() or not np.isfinite(timestamp):
            raise ValueError("Filter sample and time must be finite.")
        if self.timestamp is None:
            return self.reset(sample, timestamp)
        dt = float(timestamp) - self.timestamp
        if dt <= 0:
            raise ValueError("Filter timestamps must increase.")
        if dt > self.reset_seconds or sample.shape != self.value.shape:
            return self.reset(sample, timestamp)
        derivative = (sample - self.raw) / dt
        a = self.alpha(1.0, dt)
        velocity = a * derivative + (1 - a) * self.velocity
        cutoff = self.minimum_cutoff + self.beta * float(np.linalg.norm(velocity))
        a = self.alpha(cutoff, dt)
        self.value = a * sample + (1 - a) * self.value
        self.raw, self.velocity, self.timestamp = sample.copy(), velocity, float(timestamp)
        return self.value.copy()


class GPStabilizer:
    def __init__(self):
        self.intrinsics = GPOneEuro(GP_K_MIN_CUTOFF, 0.)
        self.normal = GPOneEuro(GP_NORMAL_MIN_CUTOFF, GP_NORMAL_BETA)
        self.height = GPOneEuro(GP_SCALE_MIN_CUTOFF, GP_SCALE_BETA)
        self.reference_height = GPOneEuro(GP_HEIGHT_MIN_CUTOFF, GP_HEIGHT_BETA)
        self.track_filters = {}

    def filter_track(self, tid, name, sample, timestamp, minimum_cutoff, beta):
        if tid is None:
            return np.asarray(sample).copy()
        key = (int(tid), name)
        if key not in self.track_filters:
            self.track_filters[key] = GPOneEuro(minimum_cutoff, beta)
        return self.track_filters[key].update(sample, timestamp)

    def prune(self, live_ids):
        self.track_filters = {k: v for k, v in self.track_filters.items() if k[0] in live_ids}

    def geometry(self, raw, current_floor_points, image_hw, timestamp):
        K = np.asarray(raw["intrinsics"], dtype=np.float64)
        normal = np.asarray(raw["normal"], dtype=np.float64)
        offset = float(raw["offset"])
        if not GP_STABILIZATION_ENABLED or not GP_STABILIZE_GEOMETRY:
            return dict(raw), {"mode": "disabled", "scale_correction": 1., "normal_fallback": False}
        h, w = image_hw
        if K[0, 0] <= 0 or K[1, 1] <= 0 or offset >= -1e-8:
            raise ValueError("Invalid intrinsics or ground-plane distance for stabilization.")

        parameters = np.array([np.log(K[0, 0] / w), np.log(K[1, 1] / h), K[0, 2] / w, K[1, 2] / h])
        intrinsic_reset = False
        if GP_SMOOTH_INTRINSICS:
            if self.intrinsics.raw is not None:
                intrinsic_reset = np.max(np.abs(parameters[:2] - self.intrinsics.raw[:2])) > np.log(GP_K_JUMP_RATIO)
            filtered = (self.intrinsics.reset(parameters, timestamp) if intrinsic_reset
                        else self.intrinsics.update(parameters, timestamp))
        else:
            filtered = parameters
        stabilized_K = K.copy()
        stabilized_K[0, 0], stabilized_K[1, 1] = np.exp(filtered[0]) * w, np.exp(filtered[1]) * h
        stabilized_K[0, 2], stabilized_K[1, 2] = filtered[2] * w, filtered[3] * h

        A = np.linalg.solve(stabilized_K, K)
        transformed_normal = np.linalg.solve(A.T, normal)
        length = np.linalg.norm(transformed_normal)
        transformed_normal /= length
        transformed_offset = offset / length
        measured_height = abs(transformed_offset)
        height = (float(np.exp(self.height.update(np.array(np.log(measured_height)), timestamp)))
                  if GP_SMOOTH_SCALE else measured_height)
        scale = height / measured_height
        normal_reset = False
        if GP_SMOOTH_PLANE:
            if self.normal.value is not None:
                prior = self.normal.value / max(np.linalg.norm(self.normal.value), 1e-12)
                angle = np.degrees(np.arccos(np.clip(prior @ transformed_normal, -1., 1.)))
                normal_reset = angle > GP_NORMAL_RESET_DEG
            filtered_normal = (self.normal.reset(transformed_normal, timestamp) if normal_reset or intrinsic_reset
                               else self.normal.update(transformed_normal, timestamp))
            filtered_normal /= max(np.linalg.norm(filtered_normal), 1e-12)
        else:
            filtered_normal = transformed_normal.copy()
        stable_offset = -height

        sample = np.asarray(current_floor_points)[::max(1, len(current_floor_points) // 4000)][:4000]
        transformed = (sample @ A.T) * scale
        tolerance = GP_PLANE_TOLERANCE * scale * max(np.linalg.norm(A, 2), 1.)
        residual_support = float(np.mean(np.abs(transformed @ filtered_normal + stable_offset) < tolerance))
        fallback = residual_support < GP_STAB_MIN_PLANE_SUPPORT
        if fallback:
            filtered_normal = transformed_normal.copy()
            self.normal.reset(filtered_normal, timestamp)
            residual_support = float(np.mean(np.abs(transformed @ filtered_normal + stable_offset) < tolerance))
        right, forward = gp_plane_axes(filtered_normal)
        result = dict(raw)
        result.update(intrinsics=stabilized_K, normal=filtered_normal, offset=stable_offset,
                      ground_origin_camera_xyz=-stable_offset * filtered_normal,
                      ground_right=right, ground_forward=forward,
                      depth_scale=raw.get("depth_scale", 1.) * scale,
                      normalization="raw DA3 floor-median units followed by causal relative plane-distance smoothing; not metric")
        diagnostics = {"mode": "filtered", "scale_correction": float(scale),
                       "normal_fallback": bool(fallback), "normal_reset": bool(normal_reset),
                       "intrinsics_reset": bool(intrinsic_reset), "current_floor_support": residual_support,
                       "measured_camera_plane_distance": measured_height,
                       "filtered_camera_plane_distance": height,
                       "note": "causal relative-scale smoothing; slow scale drift and actual camera motion remain"}
        return result, diagnostics

    def measurements(self, detections, geometry, image_hw, timestamp):
        if not GP_STABILIZATION_ENABLED:
            return
        h, w = image_hw
        wh = np.array([w, h], dtype=float)
        if geometry is not None:
            K, normal, offset = geometry["intrinsics"], geometry["normal"], geometry["offset"]
            inverse_K = np.linalg.inv(K)
            right, forward = gp_plane_axes(normal)
            origin = -offset * normal
        for person in detections:
            tid = person.get("track_id")
            person["measurement_anchor_uv"] = person["anchor_uv"].copy() if person["anchor_uv"] is not None else None
            person["measurement_box_xyxy"] = person["box_xyxy"].copy()
            if GP_SMOOTH_ANCHORS and geometry is not None and person["projection_status"] == "valid":
                anchor = self.filter_track(tid, "anchor", person["anchor_uv"] / wh, timestamp,
                                           GP_ANCHOR_MIN_CUTOFF, GP_ANCHOR_BETA) * wh
                point, valid = gp_intersect_plane(inverse_K @ np.array([*anchor, 1.]), normal, offset)
                if bool(valid) and 0 <= anchor[0] < w and 0 <= anchor[1] < h:
                    person.update(anchor_uv=anchor, camera_xyz=point,
                                  ground_xy=np.array([(point - origin) @ right, (point - origin) @ forward]),
                                  anchor_filter_status="filtered")
                else:
                    person["anchor_filter_status"] = "current_measurement_fallback"
                    if tid is not None:
                        self.track_filters[(tid, "anchor")].reset(person["measurement_anchor_uv"] / wh, timestamp)
            if GP_SMOOTH_BOXES and np.isfinite(person["box_xyxy"]).all():
                divisor = np.array([w, h, w, h], dtype=float)
                box = self.filter_track(tid, "box", person["box_xyxy"] / divisor, timestamp,
                                        GP_BOX_MIN_CUTOFF, GP_BOX_BETA) * divisor
                if box[2] > box[0] and box[3] > box[1]:
                    person["box_xyxy"] = box
            if GP_SMOOTH_KEYPOINTS and person.get("keypoints_available"):
                xy, confidence = person["keypoints_xy"].copy(), person["keypoints_confidence"]
                for joint, value in enumerate(xy):
                    if confidence[joint] >= GP_KEYPOINT_CONF and np.isfinite(value).all() and 0 < value[0] < w and 0 < value[1] < h:
                        xy[joint] = self.filter_track(tid, f"joint_{joint}", value / wh, timestamp,
                                                     GP_JOINT_MIN_CUTOFF, GP_JOINT_BETA) * wh
                person["keypoints_xy"] = xy

    def heights(self, projected, reference_height, geometry, timestamp):
        if not GP_STABILIZATION_ENABLED or not GP_SMOOTH_HEIGHT:
            return reference_height
        plane_distance = abs(float(geometry["offset"]))
        for person in projected:
            height = person.get("height_relative")
            if height is not None and np.isfinite(height) and height > 0:
                person["measurement_height_relative"] = float(height)
                log_ratio = np.log(height / plane_distance)
                filtered = self.filter_track(person.get("track_id"), "height", np.array(log_ratio), timestamp,
                                             GP_HEIGHT_MIN_CUTOFF, GP_HEIGHT_BETA)
                person["height_relative"] = float(np.exp(filtered) * plane_distance)

        if reference_height is None:
            return None
        ratio = float(np.exp(self.reference_height.update(np.array(np.log(reference_height / plane_distance)), timestamp)))
        filtered_reference = ratio * plane_distance
        for person in projected:
            person["bubble_radius_relative"] = .5 * GP_PERSONAL_SPACE_K * filtered_reference
        return float(filtered_reference)

    def headings(self, projected, geometry, timestamp):
        if not GP_STABILIZATION_ENABLED or not GP_SMOOTH_HEADINGS:
            return
        for person in projected:
            body = person.get("body_orientation", {})
            if body.get("status") != "estimated":
                continue
            yaw = float(body["yaw_mebow_deg"])
            radians = np.deg2rad(yaw)
            vector = np.array([np.cos(radians), np.sin(radians)])
            filtered = self.filter_track(person.get("track_id"), "heading", vector, timestamp,
                                         GP_HEADING_MIN_CUTOFF, GP_HEADING_BETA)
            length = np.linalg.norm(filtered)
            smoothed = float(np.degrees(np.arctan2(filtered[1], filtered[0])) % 360.) if length > 1e-6 else yaw
            xy, xyz, ground_yaw = gp_body_direction(smoothed, geometry["normal"])
            body.update(measurement_yaw_mebow_deg=yaw, yaw_mebow_deg=smoothed,
                        yaw_ground_deg=ground_yaw, direction_ground_xy=xy, direction_camera_xyz=xyz,
                        temporal_filter="circular_unit_vector")
