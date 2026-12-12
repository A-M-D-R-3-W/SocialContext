"""Project people onto the ground plane and estimate personal-space radii."""

import numpy as np

from .geometry import gp_plane_axes, gp_intersect_plane
from ..settings import (
    GP_ANKLE_CONF,
    GP_HEIGHT_MAD_LIMIT,
    GP_HEIGHT_MIN_BOX_PX,
    GP_HEIGHT_MIN_SAMPLES,
    GP_PERSONAL_SPACE_K,
    GP_PERSON_ANCHOR,
    GP_REFERENCE_HEIGHT_FALLBACK,
    GP_REQUIRE_BOTH_ANKLES,
)


def gp_project_detections(detections, image_hw, K=None, normal=None, offset=None, geometry_error=None):
    h, w = image_hw
    geometry_available = all(v is not None for v in (K, normal, offset))
    if geometry_available:
        inverse_K = np.linalg.inv(K)
        right, forward = gp_plane_axes(normal)
        origin = -offset * normal
    projected = []
    for person in detections:
        reasons = []
        box = np.asarray(person["box_xyxy"])
        if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
            reasons.append("invalid_bbox")
        if GP_PERSON_ANCHOR == "bbox" and np.isfinite(box).all() and box[3] >= h - 2:
            reasons.append("bbox_bottom_truncated")
        if not person["keypoints_available"]:
            reasons.append("keypoints_unavailable")
            valid_ankles = np.array([False, False])
        else:
            ankles = person["keypoints_xy"][[15, 16]]
            scores = person["ankle_confidence"]
            valid_ankles = ((scores >= GP_ANKLE_CONF) & np.isfinite(ankles).all(axis=1)
                            & (ankles[:, 0] > 0) & (ankles[:, 0] < w)
                            & (ankles[:, 1] > 0) & (ankles[:, 1] < h))
            if valid_ankles.sum() < (2 if GP_REQUIRE_BOTH_ANKLES else 1):
                reasons.append("insufficient_valid_ankles")
        if not geometry_available:
            reasons.append("geometry_unavailable")
            person["geometry_error"] = geometry_error
        if not reasons:
            x1, y1, x2, y2 = box
            anchor = (np.array([(x1 + x2) / 2, y2]) if GP_PERSON_ANCHOR == "bbox"
                      else ankles[valid_ankles].mean(axis=0))
            if not (np.isfinite(anchor).all() and 0 <= anchor[0] < w and 0 <= anchor[1] < h):
                reasons.append("invalid_anchor")
            else:
                person["anchor_uv"] = anchor.copy()
                ray = inverse_K @ np.array([*anchor, 1.0])
                point, valid = gp_intersect_plane(ray, normal, offset)
                if not bool(valid):
                    reasons.append("invalid_ground_intersection")
                else:
                    relative = point - origin
                    person.update(camera_xyz=point.copy(),
                                  ground_xy=np.array([relative @ right, relative @ forward]))
        person["projection_reasons"] = reasons
        person["projection_reason"] = reasons[0] if reasons else None
        person["projection_status"] = "unavailable" if reasons else "valid"
        if not reasons:
            projected.append(person)
    return projected


def gp_person_height(person, K, normal, image_hw):
    h, w = image_hw
    x1, y1, x2, y2 = map(float, person["box_xyxy"])
    if (
        y2 - y1 < GP_HEIGHT_MIN_BOX_PX
        or x1 <= 2 or y1 <= 2
        or x2 >= w - 2 or y2 >= h - 2
    ):
        return np.nan

    up = -normal
    a = K @ person["camera_xyz"]
    b = K @ up
    denominator = b[1] - y1 * b[2]
    if abs(denominator) < 1e-8:
        return np.nan

    height = (y1 * a[2] - a[1]) / denominator
    if not np.isfinite(height) or height <= 0:
        return np.nan

    head = person["camera_xyz"] + height * up
    projected = K @ head
    if head[2] <= 0.1 or projected[2] <= 0:
        return np.nan

    head_uv = projected[:2] / projected[2]
    if not x1 <= head_uv[0] <= x2:
        return np.nan
    return float(height)


def gp_assign_bubbles(people, K, normal, image_hw):
    for person in people:
        person["height_relative"] = gp_person_height(
            person, K, normal, image_hw
        )
        person["height_reference_inlier"] = False
        person["bubble_radius_relative"] = None

    indices = [
        i for i, p in enumerate(people)
        if np.isfinite(p["height_relative"])
    ]
    heights = np.array([people[i]["height_relative"] for i in indices])
    keep = np.ones(len(heights), dtype=bool)

    if len(heights) >= 3:
        median = float(np.median(heights))
        mad = float(np.median(np.abs(heights - median)))
        tolerance = GP_HEIGHT_MAD_LIMIT * max(1.4826 * mad, 0.05 * median)
        keep = np.abs(heights - median) <= tolerance

    accepted = heights[keep]
    reference_height = None
    source = "unavailable"

    if len(accepted) >= GP_HEIGHT_MIN_SAMPLES:
        reference_height = float(np.median(accepted))
        source = "median reconstructed upright height"
        for index, flag in zip(indices, keep):
            people[index]["height_reference_inlier"] = bool(flag)
    elif GP_REFERENCE_HEIGHT_FALLBACK is not None:
        reference_height = float(GP_REFERENCE_HEIGHT_FALLBACK)
        if not np.isfinite(reference_height) or reference_height <= 0:
            raise ValueError("Reference-height fallback must be positive.")
        source = "manual scene-relative fallback"

    if reference_height is not None:
        radius = 0.5 * GP_PERSONAL_SPACE_K * reference_height
        for person in people:
            person["bubble_radius_relative"] = radius

    return reference_height, len(accepted), source
