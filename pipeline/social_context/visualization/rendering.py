"""Render annotated camera frames and top-down views."""

import cv2
import numpy as np

from .drawing import color_mask, gp_video_text, gp_dashed_box
from ..analysis.geometry import gp_plane_axes
from ..analysis.grouping import (
    GP_INDIVIDUAL_COLOR,
    GP_ORIENTATION_REJECTED_COLOR,
    GP_ORIENTATION_UNKNOWN_COLOR,
    gp_stable_group_color,
)
from ..settings import (
    GP_BODY_ARROW_COLOR,
    GP_BODY_CONE_WIDTH_DEG,
    GP_DRAW_BUBBLES,
    GP_DRAW_GROUND,
    GP_DRAW_LOST_TRACKS,
    GP_DRAW_TOPDOWN,
    GP_GRID_SPACING,
    GP_HELD_COLOR,
    GP_KEYPOINT_CONF,
    GP_MAX_RANGE,
    GP_OUTPUT_MAX_WIDTH,
    GP_SHOW_SKELETON,
    GP_STAB_GRID_COLOR,
    GP_STAB_GRID_MULTIPLIER,
    GP_TOPDOWN_GROUND_TEXTURE,
    GP_TOPDOWN_PANEL_WIDTH,
    GP_TOPDOWN_SHOW_GRID,
    GP_TOPDOWN_X_LIMITS,
    GP_TOPDOWN_Y_LIMITS,
    GP_UNPROJECTED_COLOR,
)


def gp_body_geometry(person, normal):
    body = person.get('body_orientation', {})
    if body.get('status') != 'estimated':
        return None, None
    foot = person['camera_xyz']
    length = body['arrow_length_relative']
    segment = np.vstack([foot, foot + length * body['direction_camera_xyz']])
    cone = None
    if GP_BODY_CONE_WIDTH_DEG > 0:
        right, forward = gp_plane_axes(normal)
        angles = np.deg2rad(np.linspace(
            body['yaw_ground_deg'] - GP_BODY_CONE_WIDTH_DEG / 2,
            body['yaw_ground_deg'] + GP_BODY_CONE_WIDTH_DEG / 2, 31,
        ))
        arc = foot + length * (np.sin(angles)[:, None] * right + np.cos(angles)[:, None] * forward)
        cone = np.vstack([foot, arc, foot])
    return segment, cone


def gp_draw_body_image(image, person, K, normal):
    segment, cone = gp_body_geometry(person, normal)
    if segment is None:
        return
    color = GP_BODY_ARROW_COLOR
    h, w = image.shape[:2]

    def project(points):
        if np.any(points[:, 2] <= 0.1):
            return None
        homogeneous = points @ K.T
        uv = homogeneous[:, :2] / homogeneous[:, 2:]
        if not np.isfinite(uv).all() or np.max(np.abs(uv)) > 1e6:
            return None
        return np.rint(uv).astype(np.int32)

    if cone is not None:
        polygon = project(cone)
        if polygon is not None:
            overlay = image.copy()
            cv2.fillPoly(overlay, [polygon], color)
            cv2.addWeighted(overlay, 0.18, image, 0.82, 0, dst=image)
            cv2.polylines(image, [polygon], True, color, 1, cv2.LINE_AA)
    endpoints = project(segment)
    if endpoints is not None:
        visible, first, second = cv2.clipLine((0, 0, w, h), tuple(endpoints[0]), tuple(endpoints[1]))
        if visible:
            cv2.arrowedLine(image, first, second, (0, 0, 0), 5, cv2.LINE_AA, tipLength=0.25)
            cv2.arrowedLine(image, first, second, color, 3, cv2.LINE_AA, tipLength=0.25)


def gp_draw_bubble_image(image, person, K, normal):
    radius = person["bubble_radius_relative"]
    if radius is None:
        return

    right, forward = gp_plane_axes(normal)
    theta = np.linspace(0, 2 * np.pi, 181)
    ring = (
        person["camera_xyz"]
        + radius * np.cos(theta)[:, None] * right
        + radius * np.sin(theta)[:, None] * forward
    )
    projected = ring @ K.T
    good = np.isfinite(projected).all(axis=1) & (ring[:, 2] > 0.1)
    uv = np.full((len(ring), 2), np.nan)
    uv[good] = projected[good, :2] / projected[good, 2, None]
    h, w = image.shape[:2]

    for i in range(len(ring) - 1):
        if not (good[i] and good[i + 1]):
            continue
        segment = uv[i:i + 2]
        if np.max(np.abs(segment)) > 1e7:
            continue
        p1, p2 = np.rint(segment).astype(int)
        visible, p1, p2 = cv2.clipLine(
            (0, 0, w, h), tuple(p1), tuple(p2)
        )
        if visible:
            cv2.line(image, p1, p2, person["color_rgb"], 2, cv2.LINE_AA)


def gp_draw_skeleton(image, person, color):
    if not GP_SHOW_SKELETON:
        return
    xy = person["keypoints_xy"]
    confidence = person["keypoints_confidence"]
    h, w = image.shape[:2]
    valid = (
        (confidence >= GP_KEYPOINT_CONF)
        & np.isfinite(xy).all(axis=1)
        & (xy[:, 0] > 0) & (xy[:, 0] < w)
        & (xy[:, 1] > 0) & (xy[:, 1] < h)
    )
    bones = [
        (0, 1), (0, 2), (1, 2), (1, 3), (2, 4),
        (3, 5), (4, 6), (5, 6),
        (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16),
    ]
    for a, b in bones:
        if valid[a] and valid[b]:
            cv2.line(
                image, tuple(np.rint(xy[a]).astype(int)),
                tuple(np.rint(xy[b]).astype(int)),
                color, 2, cv2.LINE_AA,
            )
    for joint in xy[valid]:
        center = tuple(np.rint(joint).astype(int))
        cv2.circle(image, center, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, center, 2, color, -1, cv2.LINE_AA)


def gp_temporal_label(person):
    gid = person.get("temporal_group_id")
    if gid is None:
        return ""
    return f'G{gid}' + (" held" if person.get("membership_status") == "held" else "")


def gp_person_display_color(person):
    if person.get("projection_status") != "valid":
        return GP_UNPROJECTED_COLOR
    # Show current orientation rejection even while temporal membership is held.
    if person.get("group_status") == "orientation_rejected":
        return GP_ORIENTATION_REJECTED_COLOR
    if person.get("temporal_group_id") is not None:
        return gp_stable_group_color(person["temporal_group_id"])
    if person.get("group_status") == "orientation_unknown":
        return GP_ORIENTATION_UNKNOWN_COLOR
    # Pending/nonmembers should not inherit frame-local candidate group colors.
    return GP_INDIVIDUAL_COLOR


def gp_topdown_stabilized_view(prediction, visuals, height):
    width = max(180, int(GP_TOPDOWN_PANEL_WIDTH) // 2 * 2)
    panel = np.full((height, width, 3), 30, dtype=np.uint8)
    xmin, xmax = map(float, GP_TOPDOWN_X_LIMITS)
    ymin, ymax = map(float, GP_TOPDOWN_Y_LIMITS)
    margin, top, bottom = 18, 18, max(22, height - 18)
    scale = min((width - 2 * margin) / (xmax - xmin), max(1, bottom - top) / (ymax - ymin))
    left = (width - (xmax - xmin) * scale) / 2

    def pixel(xy):
        return tuple(np.rint([left + (xy[0] - xmin) * scale, top + (ymax - xy[1]) * scale]).astype(int))

    def inside(xy):
        return np.isfinite(xy).all() and xmin <= xy[0] <= xmax and ymin <= xy[1] <= ymax

    geometry_available = all(k in prediction for k in ("intrinsics", "normal", "offset")) and "visible" in visuals
    if geometry_available and GP_TOPDOWN_GROUND_TEXTURE:
        x0 = max(0, int(np.ceil(left)))
        x1 = min(width, int(np.floor(left + (xmax - xmin) * scale)) + 1)
        y0 = top
        y1 = min(height - 18, int(np.floor(top + (ymax - ymin) * scale)) + 1)
        if x1 > x0 and y1 > y0:
            x = xmin + (np.arange(x0, x1) - left) / scale
            y = ymax - (np.arange(y0, y1) - top) / scale
            xx, yy = np.meshgrid(x, y)
            normal, offset, K = prediction["normal"], prediction["offset"], prediction["intrinsics"]
            right, forward = gp_plane_axes(normal)
            points = -offset * normal + xx[..., None] * right + yy[..., None] * forward
            projected = points @ K.T
            z = projected[..., 2]
            mx = np.divide(projected[..., 0], z, out=np.full_like(z, -1.), where=z > 0.1)
            my = np.divide(projected[..., 1], z, out=np.full_like(z, -1.), where=z > 0.1)
            h, w = visuals["rgb"].shape[:2]
            valid = ((z > 0.1) & np.isfinite(mx) & np.isfinite(my) & (mx >= 0) & (my >= 0)
                     & (mx < w - 1) & (my < h - 1) & (np.linalg.norm(points, axis=-1) < GP_MAX_RANGE))
            mx = np.where(valid, mx, -1).astype(np.float32)
            my = np.where(valid, my, -1).astype(np.float32)

            def warp(array, method):
                return cv2.remap(array, mx, my, method, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            texture = warp(visuals["rgb"], cv2.INTER_LINEAR)
            visible = warp(visuals["visible"].astype(np.uint8), cv2.INTER_NEAREST).astype(bool) & valid
            inferred = warp(visuals["inferred"].astype(np.uint8), cv2.INTER_NEAREST).astype(bool) & valid & ~visible
            roi = panel[y0:y1, x0:x1]
            roi[visible] = texture[visible]
            roi[inferred] = (255, 165, 0)
            if GP_TOPDOWN_SHOW_GRID:
                step, thickness = GP_GRID_SPACING * GP_STAB_GRID_MULTIPLIER, 0.8 / scale
                near_x = np.abs((xx + step / 2) % step - step / 2) < thickness
                near_y = np.abs((yy + step / 2) % step - step / 2) < thickness
                roi[(near_x | near_y) & (visible | inferred)] = GP_STAB_GRID_COLOR
    cv2.rectangle(panel, pixel((xmin, ymax)), pixel((xmax, ymin)), (100, 100, 100), 1)
    if inside((0, 0)):
        cv2.drawMarker(panel, pixel((0, 0)), (255, 70, 70), cv2.MARKER_CROSS, 13, 2)
    for i, person in enumerate(prediction.get("projected_people", [])):
        xy = np.asarray(person["ground_xy"])
        if not inside(xy):
            continue
        color = gp_person_display_color(person)
        center = pixel(xy)
        radius = person.get("bubble_radius_relative")
        if GP_DRAW_BUBBLES and radius is not None and np.isfinite(radius):
            cv2.circle(panel, center, min(10000, max(1, int(radius * scale))), color, 2, cv2.LINE_AA)
        cv2.circle(panel, center, 4, color, -1, cv2.LINE_AA)
        body = person.get("body_orientation", {})
        if body.get("status") == "estimated":
            endpoint = xy + np.asarray(body["direction_ground_xy"]) * body["arrow_length_relative"]
            if inside(endpoint):
                cv2.arrowedLine(panel, center, pixel(endpoint), GP_BODY_ARROW_COLOR, 2, tipLength=0.3)

        label_key = int(person.get("track_id") or person.get("detection_index", i))
        side = 1 if label_key % 2 == 0 else -1
        tx = center[0] + 9 if side == 1 else max(4, center[0] - 70)
        ty = int(np.clip(center[1] - 10 - (label_key % 3) * 12, top + 12, height - 22))
        cv2.line(panel, center, (tx, ty), color, 1, cv2.LINE_AA)
        gid = person.get("temporal_group_id")
        gp_video_text(panel, person["label"] + (f" G{gid}" if gid is not None else ""), (tx, ty), color, .40)
    if not geometry_available:
        gp_video_text(panel, "Map unavailable", (10, max(30, height // 2)), GP_UNPROJECTED_COLOR)
    return panel


def gp_render_stabilized_view(prediction, visuals):
    rgb = visuals["rgb"].copy()
    if GP_DRAW_GROUND and "visible" in visuals:
        rgb = color_mask(rgb, visuals["visible"], [0, 255, 120], alpha=.15)
        rgb = color_mask(rgb, visuals["inferred"], [255, 165, 0], alpha=.3)
    for person in prediction.get("people", []):
        box = person["box_xyxy"]
        if box is None or not np.isfinite(box).all():
            continue
        valid = person.get("projection_status") == "valid"
        color = gp_person_display_color(person)
        x1, y1, x2, y2 = np.rint(box).astype(int)
        if valid:
            cv2.rectangle(rgb, (x1, y1), (x2, y2), color, 2)
            if GP_DRAW_BUBBLES:
                gp_draw_bubble_image(rgb, dict(person, color_rgb=color), prediction["intrinsics"], prediction["normal"])
            gp_draw_body_image(rgb, person, prediction["intrinsics"], prediction["normal"])
        else:
            gp_dashed_box(rgb, box, color)
        if person.get("keypoints_available"):
            gp_draw_skeleton(rgb, person, color)
        group_label = gp_temporal_label(person)
        label = person["label"] + (" " + group_label if group_label else "")
        gp_video_text(rgb, label, (max(0, x1), max(44, y1 - 8)), color)
    if GP_DRAW_LOST_TRACKS:
        for person in prediction.get("lost_tracks", []):
            box = person["box_xyxy"]
            if not np.isfinite(box).all():
                continue
            gp_dashed_box(rgb, box, GP_HELD_COLOR, 1)
            gp_video_text(rgb, person["label"] + " predicted",
                          (int(max(0, box[0])), int(max(44, box[1] - 4))), GP_HELD_COLOR, .40)

    for group in prediction.get("groups", []):
        box = group["box_xyxy"]
        if box is None:
            continue
        color = tuple(group["color_rgb"])
        if group["status"] == "held":
            gp_dashed_box(rgb, box, color, 1)
        x1, y1, x2, y2 = np.rint(box).astype(int)
        label = f'{group["label"]}: {group["observed_member_count"]}/{group["count"]}'
        if group["status"] == "held":
            label += " held"
        gp_video_text(rgb, label, (max(0, x1), min(rgb.shape[0] - 8, y2 + 16)), color, .42)
    cv2.rectangle(rgb, (0, 0), (rgb.shape[1] - 1, 28), (20, 20, 20), -1)
    header = (f'Frame {prediction["frame_index"]} | {prediction["timestamp_s"]:.2f}s | '
              f'People {prediction.get("detected_people_count", 0)} | Groups {prediction.get("group_count", 0)}')
    if prediction["status"] != "ok":
        header += " | Error" if prediction["status"] == "error" else " | Geometry unavailable"
    gp_video_text(rgb, header, (6, 19), scale=.46)
    scene = prediction.get("scene")
    if scene is not None:
        gp_video_text(rgb, f'Scene: {scene["label"]} ({scene["confidence"]:.1%})',
                      (6, rgb.shape[0] - 12), scale=.60)
    if GP_DRAW_TOPDOWN:
        rgb = np.concatenate([rgb, gp_topdown_stabilized_view(prediction, visuals, rgb.shape[0])], axis=1)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def gp_render_video_frame(prediction, visuals):
    rendered = gp_render_stabilized_view(prediction, visuals)
    if GP_OUTPUT_MAX_WIDTH and rendered.shape[1] > GP_OUTPUT_MAX_WIDTH:
        scale = GP_OUTPUT_MAX_WIDTH / rendered.shape[1]
        size = (int(GP_OUTPUT_MAX_WIDTH) // 2 * 2,
                max(2, int(round(rendered.shape[0] * scale)) // 2 * 2))
        rendered = cv2.resize(rendered, size, interpolation=cv2.INTER_AREA)
    return rendered
