"""Match body-orientation detections to projected people."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import gp_box_iou_matrix, gp_body_direction
from ..settings import (
    GP_BODY_ARROW_HEIGHT_FRACTION,
    GP_BODY_CONF,
    GP_BODY_ENABLED,
    GP_BODY_MATCH_IOU,
    GP_BODY_MATCH_MARGIN,
)


def gp_assign_body_orientation(people, detections, normal, reference_height):
    for person in people:
        person['body_orientation'] = {
            'status': 'unmatched' if GP_BODY_ENABLED else 'disabled',
            'reason': 'no reliable JointBDOE box match',
            'yaw_mebow_deg': None, 'yaw_ground_deg': None,
            'direction_ground_xy': None, 'direction_camera_xyz': None,
            'detection_confidence': None, 'match_iou': None,
            'angular_confidence': None,
            'arrow_length_relative': None,
        }
    if not GP_BODY_ENABLED or not people or not detections:
        return 0
    usable = [d for d in detections
              if np.isfinite(d['yaw_mebow_deg'])
              and np.isfinite(d['detection_confidence'])
              and float(d['detection_confidence']) >= GP_BODY_CONF
              and np.isfinite(d['box_xyxy']).all()]
    if not usable:
        return 0
    iou = gp_box_iou_matrix([p['box_xyxy'] for p in people], [d['box_xyxy'] for d in usable])

    reward = np.where(iou >= GP_BODY_MATCH_IOU, iou, 0.0)
    rows, columns = linear_sum_assignment(reward, maximize=True)
    matched = 0
    for row, col in zip(rows, columns):
        overlap = float(iou[row, col])
        if overlap < GP_BODY_MATCH_IOU:
            continue
        other_row = np.delete(iou[row], col)
        other_column = np.delete(iou[:, col], row)
        if ((len(other_row) and other_row.max() >= overlap - GP_BODY_MATCH_MARGIN)
                or (len(other_column) and other_column.max() >= overlap - GP_BODY_MATCH_MARGIN)):
            people[row]['body_orientation'].update({
                'status': 'ambiguous_match', 'reason': 'similar overlapping person boxes',
            })
            continue
        person, detection = people[row], usable[col]
        direction_xy, direction_xyz, ground_yaw = gp_body_direction(detection['yaw_mebow_deg'], normal)
        individual_height = person.get('height_relative')
        drawing_height = individual_height
        if drawing_height is None or not np.isfinite(drawing_height) or drawing_height <= 0:
            drawing_height = reference_height

        if drawing_height is None or not np.isfinite(drawing_height) or drawing_height <= 0:
            drawing_height = abs(float(person['camera_xyz'] @ normal))
        length = GP_BODY_ARROW_HEIGHT_FRACTION * float(drawing_height)
        person['body_orientation'].update({
            'status': 'estimated', 'reason': 'pretrained JointBDOE-S; one-to-one box match',
            'yaw_mebow_deg': float(detection['yaw_mebow_deg']),
            'yaw_ground_deg': ground_yaw,
            'direction_ground_xy': direction_xy.copy(),
            'direction_camera_xyz': direction_xyz.copy(),
            'detection_confidence': float(detection['detection_confidence']),
            'match_iou': overlap, 'box_xyxy': np.asarray(detection['box_xyxy']).copy(),
            'arrow_length_relative': length,
            'angle_convention': 'MEBOW: 0 away, 90 left, 180 toward, 270 right',
        })
        matched += 1
    return matched
