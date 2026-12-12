import numpy as np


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
