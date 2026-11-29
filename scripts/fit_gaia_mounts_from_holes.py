"""Fit the four fixed joints from paired mating-face hole centers in millimetres."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from assemble_gaia_tool import INTERFACES


def fit_interface(parent_mm, child_mm):
    parent = np.asarray(parent_mm, dtype=float)
    child = np.asarray(child_mm, dtype=float)
    if (parent.ndim != 2 or parent.shape[1] != 3 or len(parent) < 3
            or child.shape != parent.shape or not np.isfinite(parent).all()
            or not np.isfinite(child).all()):
        raise ValueError('需要至少三对有限的三维孔中心，父子列表长度相同')
    p = parent - parent.mean(axis=0)
    c = child - child.mean(axis=0)
    if min(np.linalg.matrix_rank(p), np.linalg.matrix_rank(c)) < 2:
        raise ValueError('孔中心必须包含至少三个不共线的点')
    u, _, vt = np.linalg.svd(c.T @ p)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    translation = parent.mean(axis=0) - rotation @ child.mean(axis=0)
    errors = np.linalg.norm(child @ rotation.T + translation - parent, axis=1)
    with warnings.catch_warnings():
        # At pitch +/-90 degrees SciPy selects one equivalent Euler triple.
        warnings.filterwarnings('ignore', message='Gimbal lock detected.*', category=UserWarning)
        rpy = Rotation.from_matrix(rotation).as_euler('xyz')
    return {'xyz': (translation / 1000).tolist(), 'rpy': rpy.tolist()}, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('holes', type=Path, help='每组按同一物理螺栓顺序列出 parent_mm 和 child_mm')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-error-mm', type=float, default=0.5,
                        help='允许的单孔拟合残差，默认 0.5 mm')
    args = parser.parse_args()
    if not np.isfinite(args.max_error_mm) or args.max_error_mm <= 0:
        parser.error('--max-error-mm 必须为正的有限数')
    try:
        holes = json.loads(args.holes.read_text(encoding='utf-8'))
        if not isinstance(holes, dict) or set(holes) != set(INTERFACES):
            raise ValueError('输入须包含四组接口：' + ', '.join(INTERFACES))
        mounts = {}
        for name in INTERFACES:
            try:
                pair = holes[name]
                mounts[name], errors = fit_interface(pair['parent_mm'], pair['child_mm'])
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f'{name}: {error}') from error
            if errors.max() > args.max_error_mm:
                raise ValueError(f'{name}: 最大单孔残差 {errors.max():.3f} mm 超限，请检查对应顺序和单位')
            print(f'{name}: RMS {np.linalg.norm(errors) / np.sqrt(len(errors)):.3f} mm, '
                  f'最大 {errors.max():.3f} mm')
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(mounts, stream, indent=2, allow_nan=False)
            stream.write('\n')
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == '__main__':
    main()
