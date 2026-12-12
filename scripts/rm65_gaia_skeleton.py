"""Recover observed FZMotion phalange rotations without discarding bone frames."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


NAMES = ('RightHand', *(f'Thumb{i}' for i in range(1, 5)),
         *(f'Index{i}' for i in range(1, 5)), *(f'Middle{i}' for i in range(1, 5)),
         *(f'Ring{i}' for i in range(1, 5)), 'PinkyLittle', *(f'Pinky{i}' for i in range(1, 5)))
PARENTS = (-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19, 20)
# Proximal/middle/distal phalanges, matching robot link_2/link_3/link_4.
BONE_IDS = np.array([1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 18, 19, 20])


def wrist_bone_rotations(skeleton, space, *, structural_local=False, allow_partial=False,
                         required_bone_ids=None):
    """Return (15, 3, 3) observed rotations in the human wrist frame (and optional validity mask).

    The exact vendor hand can report all-zero parents; only that specific
    representation is repaired. Position verification cannot validate a rotation.
    """
    if space not in ('local', 'world') or skeleton.get('type') != 1:
        raise ValueError('骨架旋转需要右手类型和已验证的 local/world 坐标系')
    bones = skeleton.get('bones', ())
    by_id = {b['id']: b for b in bones}
    if len(bones) != 22 or set(by_id) != set(range(22)):
        raise ValueError('骨架需要 22 个互不重复的厂家节点')
    all_zero = all(b['parent_id'] == 0 for b in bones)
    if by_id[0]['parent_id'] not in (-1, 0):
        raise ValueError('手腕根节点层级无效')
    required = set(BONE_IDS.tolist()) if required_bone_ids is None else set(required_bone_ids)
    matrices = []
    bone_observed = np.ones(22, dtype=bool)
    for i, expected in enumerate(NAMES):
        bone = by_id[i]
        if bone.get('name') != expected:
            raise ValueError(f'骨架节点 {i} 名称应为 {expected}')
        if not all_zero and i and bone['parent_id'] != PARENTS[i]:
            raise ValueError(f'骨架节点 {i} 的层级与厂家标准不一致')
        q = np.asarray([bone[k] for k in ('qx', 'qy', 'qz', 'qw')], dtype=float)
        if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
            raise ValueError(f'{expected} 骨骼四元数无效')
        # Structural bases carry a fixed model transform, not an observation.
        # All moving phalanges and the wrist must have orientation observations unless allow_partial=True.
        confidence = float(bone.get('confidence', 0.))
        if not np.isfinite(confidence) or confidence < 0:
            raise ValueError(f'{expected} 骨骼置信度无效')
        needs_observation = i == 0 or i in BONE_IDS or i == 17
        if structural_local and space == 'local' and i in (1, 17):
            needs_observation = False
        if needs_observation and confidence <= 0:
            if not allow_partial or i == 0 or i in required:
                raise ValueError(f'{expected} 骨骼缺少有效朝向置信度')
            bone_observed[i] = False
        r = Rotation.from_quat(q).as_matrix()
        matrices.append(r if space == 'world' or i == 0 else matrices[PARENTS[i]] @ r)
    matrices = np.asarray(matrices)
    rotations = matrices[0].T @ matrices[BONE_IDS]
    if allow_partial:
        return rotations, bone_observed[BONE_IDS]
    return rotations


def read_bone_rotations_with_mask(source, indices, frame_numbers, quality, hand_name, *,
                                  required_bone_ids=(1, 2, 3, 5, 6, 7)):
    """Read source bone rotations plus (N, 15) per-bone observation validity mask."""
    indices = np.asarray(indices)
    frame_numbers = np.asarray(frame_numbers)
    if (indices.ndim != 1 or len(indices) == 0 or len(quality) != len(indices)
            or frame_numbers.shape != indices.shape or indices.dtype.kind not in 'iu'
            or indices[0] < 0 or np.any(np.diff(indices) <= 0)):
        raise ValueError('骨骼来源索引、质量信息或帧号无效')
    result = np.empty((len(indices), 15, 3, 3))
    bone_valid = np.ones((len(indices), 15), dtype=bool)
    wanted = {int(row): i for i, row in enumerate(indices)}
    structural_reference = {}
    structural_deviation = {}
    unobserved_structure = set()
    with Path(source).open(encoding='utf-8') as stream:
        for row, line in enumerate(stream):
            index = wanted.pop(row, None)
            if index is None:
                continue
            frame = json.loads(line)['data']
            if frame['frame_number'] != frame_numbers[index]:
                raise ValueError(f'骨骼来源第 {row} 行帧号不匹配')
            hands = [s for s in frame.get('custom_skeletons', ())
                     if s.get('name') == hand_name and s.get('type') == 1]
            if len(hands) != 1:
                raise ValueError(f'骨骼来源需要唯一的右手 {hand_name}')
            space = quality[index].get('space')
            by_id = {b['id']: b for b in hands[0]['bones']}
            for identity in (1, 17):
                bone = by_id[identity]
                q = [bone[k] for k in ('qx', 'qy', 'qz', 'qw')]
                r = Rotation.from_quat(q)
                reference = structural_reference.setdefault(identity, r)
                structural_deviation[identity] = max(structural_deviation.get(identity, 0.),
                                                      (reference.inv() * r).magnitude())
                if bone['confidence'] <= 0:
                    unobserved_structure.add(identity)
                if identity in unobserved_structure and (
                        space != 'local' or structural_deviation[identity] > 1e-3):
                    raise ValueError(f'{bone["name"]} 无观测，且不是可验证的固定局部结构变换')
            rot, valid_mask = wrist_bone_rotations(
                hands[0], space, structural_local=True, allow_partial=True,
                required_bone_ids=required_bone_ids)
            result[index] = rot
            bone_valid[index] = valid_mask
            if not wanted:
                break
    if wanted:
        raise ValueError('原始动捕缺少骨骼来源帧')
    return result, bone_valid


def read_bone_rotations(source, indices, frame_numbers, quality, hand_name):
    """Read exactly the source rows used by AKO, checking identity and frame ID."""
    rotations, bone_valid = read_bone_rotations_with_mask(
        source, indices, frame_numbers, quality, hand_name, required_bone_ids=BONE_IDS.tolist())
    if not bone_valid.all():
        raise ValueError('骨骼缺少有效朝向置信度')
    return rotations
