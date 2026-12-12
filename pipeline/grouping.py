from itertools import combinations

import numpy as np


# RGB group colors: exclude red/orange; gray remains available for individuals.
GP_GROUP_COLORS = (
    (31, 119, 180), (44, 160, 44), (148, 103, 189), (23, 190, 207),
    (227, 119, 194), (188, 189, 34), (174, 199, 232), (152, 223, 138),
    (197, 176, 213), (158, 218, 229),
)

GP_GROUP_ORIENTATION_FILTER = True
GP_GROUP_FACING_DEG = 60.0
GP_GROUP_SAME_DIRECTION_DEG = 40.0
GP_GROUP_BACK_TO_BACK_DEG = 120.0
GP_ORIENTATION_REJECTED_COLOR = (255, 0, 0)  # RGB red.
GP_ORIENTATION_UNKNOWN_COLOR = (185, 115, 240)
GP_INDIVIDUAL_COLOR = (170, 170, 170)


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


def gp_assign_proximity_groups(people, reference_height):
    for person in people:
        person.update(
            group_id=None, group_size=None, group_status="unassigned", color_rgb=GP_INDIVIDUAL_COLOR
        )
    if people and reference_height is None:
        return [], [], [], False

    parents = list(range(len(people)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    proximity_pairs = []
    for i, j in combinations(range(len(people)), 2):
        first, second = people[i], people[j]
        distance = float(np.linalg.norm(first["ground_xy"] - second["ground_xy"]))
        threshold = first["bubble_radius_relative"] + second["bubble_radius_relative"]
        if distance <= threshold:
            parents[root(j)] = root(i)
            proximity_pairs.append({
                "people": (first["label"], second["label"]),
                "distance_relative": distance,
                "distance_in_reference_heights": distance / reference_height,
            })

    components = {}
    for index, person in enumerate(people):
        components.setdefault(root(index), []).append(person)
    candidates = []
    for members in components.values():
        if len(members) == 1:
            person = members[0]
            person.update(group_status="individual", group_size=1)
        else:
            candidates.append(members)

    candidates.sort(key=lambda members: (
        float(np.mean([person["ground_xy"][0] for person in members])),
        float(np.mean([person["ground_xy"][1] for person in members])),
    ))
    groups = [
        dict(gp_group_measurements(members), group_id=group_id, label=f"G{group_id}",
             color_rgb=gp_stable_group_color(group_id))
        for group_id, members in enumerate(candidates, start=1)
    ]
    individuals = [person["label"] for person in people if person["group_status"] == "individual"]
    return groups, proximity_pairs, individuals, True


def gp_stable_group_color(group_id):
    return GP_GROUP_COLORS[(group_id - 1) % len(GP_GROUP_COLORS)]


def gp_group_orientation_pair(first, second, center):
    result = {
        'people': (first['label'], second['label']),
        'status': 'unknown', 'reason': 'missing body orientation', 'rules': [],
        'heading_difference_deg': None, 'toward_other_deg': [None, None],
        'toward_candidate_center_deg': [None, None], 'back_to_back': False,
    }
    a, b = gp_group_heading(first), gp_group_heading(second)
    if a is None or b is None:
        return result
    first_xy, second_xy = np.asarray(first['ground_xy']), np.asarray(second['ground_xy'])
    displacement = second_xy - first_xy
    delta = gp_direction_angle(a, b)
    toward = [gp_direction_angle(a, displacement), gp_direction_angle(b, -displacement)]
    toward_center = [gp_direction_angle(a, center - first_xy),
                     gp_direction_angle(b, center - second_xy)]
    result.update({'heading_difference_deg': delta, 'toward_other_deg': toward,
                   'toward_candidate_center_deg': toward_center})
    if delta is None:
        result['reason'] = 'invalid heading'
        return result
    back = all(v is not None and v > GP_GROUP_BACK_TO_BACK_DEG + 1e-7 for v in toward)
    result['back_to_back'] = bool(back)
    if back:
        result.update(status='rejected', reason='back_to_back')
        return result
    rules = []
    if all(v is not None and v <= GP_GROUP_FACING_DEG + 1e-7 for v in toward):
        rules.append('facing_each_other')
    if delta <= GP_GROUP_SAME_DIRECTION_DEG + 1e-7:
        rules.append('same_direction')
    if all(v is not None and v <= GP_GROUP_FACING_DEG + 1e-7 for v in toward_center):
        rules.append('shared_candidate_center')
    result.update(status='passed' if rules else 'rejected', rules=rules,
                   reason='+'.join(rules) if rules else 'no_orientation_rule_passed')
    return result


def gp_assign_groups(people, reference_height):
    for person in people:
        person.update(candidate_group_id=None, candidate_group_size=None,
                      candidate_color_rgb=None, orientation_filter={
                          'decision': 'not_candidate', 'reason': 'no proximity candidate',
                          'compatible_people': [], 'unknown_people': [], 'rules': [],
                      })
    instantaneous_groups, proximity_pairs, individuals, available = gp_assign_proximity_groups(people, reference_height)
    if not available:
        for person in people:
            person['orientation_filter'].update(decision='unassigned', reason='proximity grouping unavailable')
        return [], proximity_pairs, individuals, False, [], [], [], []
    by_label = {p['label']: p for p in people}
    groups, candidates, all_checks, rejected, unknown = [], [], [], [], []
    lookup = {}
    for raw in instantaneous_groups:
        candidate_id = raw['group_id']
        members = [by_label[label] for label in raw['members']]
        center = raw['centroid_ground_xy']
        candidate = dict(raw)
        candidate.update(candidate_id=candidate_id, label=f'C{candidate_id}',
                         centroid_ground_xy=center.copy(), accepted_members=[],
                         rejected_members=[], unknown_members=[], accepted_group_id=None,
                         accepted_count=0, rejected_count=0, unknown_count=0)
        per_person = {p['label']: [] for p in members}
        for person in members:
            person.update(candidate_group_id=candidate_id, candidate_group_size=len(members),
                          candidate_color_rgb=raw['color_rgb'])
        for first, second in combinations(members, 2):
            check = gp_group_orientation_pair(first, second, center)
            check['candidate_group_id'] = candidate_id
            all_checks.append(check)
            lookup[frozenset(check['people'])] = check
            per_person[first['label']].append((second['label'], check))
            per_person[second['label']].append((first['label'], check))
        kept = []
        for person in members:
            checks = per_person[person['label']]
            compatible = [label for label, check in checks if check['status'] == 'passed']
            uncertain = [label for label, check in checks if check['status'] == 'unknown']
            rules = sorted({rule for _, check in checks if check['status'] == 'passed' for rule in check['rules']})
            if not GP_GROUP_ORIENTATION_FILTER or compatible:
                decision = 'kept'
                reason = 'orientation filter disabled' if not GP_GROUP_ORIENTATION_FILTER else 'compatible peer: ' + ', '.join(compatible)
                kept.append(person)
                candidate['accepted_members'].append(person['label'])
            elif uncertain:
                decision, reason = 'unknown', 'no passing pair; orientation unavailable for at least one comparison'
                person.update(group_id=None, group_size=None, group_status='orientation_unknown',
                              color_rgb=GP_ORIENTATION_UNKNOWN_COLOR)
                candidate['unknown_members'].append(person['label'])
                unknown.append(person['label'])
            else:
                decision = 'rejected'
                reason = ('back-to-back with all candidate peers' if checks and all(c['back_to_back'] for _, c in checks)
                          else 'no facing, shared-center or same-direction match')
                person.update(group_id=None, group_size=None, group_status='orientation_rejected',
                              color_rgb=GP_ORIENTATION_REJECTED_COLOR)
                candidate['rejected_members'].append(person['label'])
                rejected.append(person['label'])
            person['orientation_filter'] = {
                'decision': decision, 'reason': reason, 'compatible_people': compatible,
                'unknown_people': uncertain, 'rules': rules,
                'candidate_center_ground_xy': center.copy(),
            }

        if kept:
            group = dict(raw, candidate_group_id=candidate_id, **gp_group_measurements(kept))
            for person in kept:
                person.update(group_id=candidate_id, group_size=len(kept), group_status='grouped',
                              color_rgb=raw['color_rgb'])
            groups.append(group)
            candidate['accepted_group_id'] = candidate_id
        candidate.update(accepted_count=len(kept), rejected_count=len(candidate['rejected_members']),
                         unknown_count=len(candidate['unknown_members']))
        candidates.append(candidate)
    for pair in proximity_pairs:
        check = lookup.get(frozenset(pair['people']))
        pair['candidate_group_id'] = by_label[pair['people'][0]]['candidate_group_id']
        pair['orientation_status'] = check['status'] if check else 'unknown'
        pair['orientation_reason'] = check['reason'] if check else 'not evaluated'
        pair['orientation_rules'] = list(check['rules']) if check else []
    return groups, proximity_pairs, individuals, True, candidates, all_checks, rejected, unknown
