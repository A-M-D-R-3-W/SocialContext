import numpy as np

from ..settings import GP_PLANE_TOLERANCE, GP_MAX_RANGE, GP_BODY_YAW_OFFSET_DEG


def gp_plane_axes(normal):
    right = np.array([1.0, 0.0, 0.0])
    right -= normal * (right @ normal)
    length = np.linalg.norm(right)
    if length < 1e-6:
        raise ValueError("Plane orientation is unsuitable for a floor view.")
    right /= length
    forward = np.cross(right, normal)
    if forward[2] < 0:
        forward = -forward
    return right, forward


def gp_box_iou_matrix(first, second):
    first = np.asarray(first, dtype=float).reshape(-1, 4)
    second = np.asarray(second, dtype=float).reshape(-1, 4)
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.maximum(high - low, 0).prod(axis=-1)
    area_first = np.maximum(first[:, 2:] - first[:, :2], 0).prod(axis=-1)
    area_second = np.maximum(second[:, 2:] - second[:, :2], 0).prod(axis=-1)
    union = area_first[:, None] + area_second[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def gp_fit_plane(points):
    if len(points) < 100:
        raise ValueError("Too few valid visible-ground points.")

    rng = np.random.default_rng(7)
    sample = points[rng.choice(len(points), min(6000, len(points)), replace=False)]
    triples = sample[rng.integers(0, len(sample), size=(400, 3))]
    normals = np.cross(
        triples[:, 1] - triples[:, 0],
        triples[:, 2] - triples[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-7
    if not good.any():
        raise ValueError("Ground points do not define a stable plane.")

    normals = normals[good] / lengths[good, None]
    offsets = -np.einsum("ij,ij->i", normals, triples[good, 0])
    distances = np.abs(sample @ normals.T + offsets)
    best = np.argmax((distances < GP_PLANE_TOLERANCE).sum(axis=0))
    keep = distances[:, best] < GP_PLANE_TOLERANCE

    for _ in range(3):
        if keep.sum() < 3:
            raise ValueError("Too few plane inliers.")
        center = sample[keep].mean(axis=0)
        _, _, vh = np.linalg.svd(sample[keep] - center, full_matrices=False)
        normal = vh[-1]
        offset = -normal @ center
        keep = np.abs(sample @ normal + offset) < GP_PLANE_TOLERANCE

    if offset > 0:
        normal, offset = -normal, -offset

    support = float(keep.mean())
    if support < 0.40:
        raise ValueError(f"Weak plane fit: {support:.0%} inliers.")
    return normal, float(offset), support


def gp_intersect_plane(rays, normal, offset):
    denominator = rays @ normal
    distance = np.divide(
        -offset, denominator,
        out=np.full_like(denominator, np.nan, dtype=np.float64),
        where=np.abs(denominator) > 1e-6,
    )
    points = rays * distance[..., None]
    valid = (
        np.isfinite(points).all(axis=-1)
        & (distance > 0)
        & (points[..., 2] > 0.1)
        & (np.linalg.norm(points, axis=-1) < GP_MAX_RANGE)
    )
    return points, valid


def gp_body_direction(yaw_mebow_deg, normal):
    angle = np.deg2rad((float(yaw_mebow_deg) + GP_BODY_YAW_OFFSET_DEG) % 360)
    ground_xy = np.array([-np.sin(angle), np.cos(angle)])
    right, forward = gp_plane_axes(normal)
    direction = ground_xy[0] * right + ground_xy[1] * forward
    return ground_xy, direction, float(np.degrees(np.arctan2(ground_xy[0], ground_xy[1])) % 360)
