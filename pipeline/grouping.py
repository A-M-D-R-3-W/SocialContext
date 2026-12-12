import numpy as np


def gp_group_measurements(people):
    boxes = np.asarray([person["box_xyxy"] for person in people])
    return {
        "count": len(people),
        "members": [person["label"] for person in people],
        "centroid_ground_xy": np.mean([person["ground_xy"] for person in people], axis=0),
        "box_xyxy": np.array([
            boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max(),
        ]),
    }


def gp_group_heading(person):
    body = person.get('body_orientation', {})
    if body.get('status') != 'estimated':
        return None
    value = np.asarray(body.get('direction_ground_xy'), dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all():
        return None
    length = float(np.linalg.norm(value))
    return value / length if length > 1e-8 else None


def gp_direction_angle(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    length = float(np.linalg.norm(first) * np.linalg.norm(second))
    if not np.isfinite(length) or length <= 1e-10:
        return None
    return float(np.degrees(np.arccos(np.clip((first @ second) / length, -1, 1))))
