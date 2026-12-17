"""Fixed initial-frame alignment and non-executing Notebook configuration reads."""
import ast
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.rm65_gaia_skeleton_solver import SolverSettings

ROOT = Path(__file__).resolve().parents[2]
FINGERS = ('thumb','index','middle','ring','little')


def align_recorded_motion(positions, rotations, markers, initial_pose):
    positions, rotations, markers, initial_pose = map(np.asarray,
        (positions, rotations, markers, initial_pose))
    n = len(positions)
    if (not n or positions.shape != (n,3) or rotations.shape != (n,3,3)
            or markers.shape != (n,3,3) or initial_pose.shape != (4,4)
            or not all(np.isfinite(a).all() for a in (positions,rotations,markers,initial_pose))
            or not np.allclose(initial_pose[3], [0,0,0,1], atol=1e-10, rtol=0)):
        raise ValueError('初帧对齐需要有限位置、旋转、三球及 SE(3) 位姿')
    matrices = np.concatenate((rotations, initial_pose[None,:3,:3]))
    if (not np.allclose(matrices.transpose(0,2,1)@matrices,np.eye(3),atol=1e-7,rtol=0)
            or not np.allclose(np.linalg.det(matrices),1.,atol=1e-7,rtol=0)):
        raise ValueError('初帧对齐不接受镜像或非旋转矩阵')
    rotation = initial_pose[:3,:3] @ rotations[0].T
    translation = initial_pose[:3,3] - rotation @ positions[0]
    return positions@rotation.T+translation, rotation@rotations, markers@rotation.T+translation


def notebook_settings(path=ROOT/'workflow/rm65_gaia/hardware_replay/rm65_gaia_hardware_replay.ipynb', *, root=ROOT):
    """Only read literal assignments and Path division; never execute Notebook cells."""
    path = Path(path).resolve()
    content = path.read_bytes()
    wanted = ('OUTPUT','RETARGET_METHOD','SKELETON_REFERENCE_PLAN','SKELETON_TRAJECTORY_MODE',
              'NAIL_OFFSETS_MM','PREPARATION_SLOWDOWN','MIN_SLOWDOWN',
              'MAX_RECORDED_SLOWDOWN','MAX_TOTAL_SLOWDOWN')
    env = {'ROOT':Path(root).resolve()}
    def value(node):
        if isinstance(node,ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Div):
            left,right = value(node.left),value(node.right)
            if not isinstance(left,Path) or not isinstance(right,str):
                raise ValueError('仅支持常量 Path 路径配置')
            return left/right
        return ast.literal_eval(node)
    for cell in json.loads(content)['cells']:
        if cell.get('cell_type') != 'code':
            continue
        for node in ast.parse(''.join(cell.get('source',[]))).body:
            if isinstance(node,ast.Assign):
                for target in node.targets:
                    if isinstance(target,ast.Name) and target.id in wanted:
                        env[target.id] = value(node.value)
    missing = set(wanted)-set(env)
    if missing:
        raise ValueError(f'Notebook 缺少配置：{sorted(missing)}')
    if env['RETARGET_METHOD'] != 'skeleton':
        raise ValueError('本验证入口要求 Notebook 使用 skeleton 算法')
    reference = Path(env['SKELETON_REFERENCE_PLAN']).resolve()
    reference_bytes = reference.read_bytes()
    with np.load(reference,allow_pickle=False) as saved:
        config = json.loads(saved['config'].item())
    if config.get('retarget_method') != 'skeleton' or not config.get('skeleton_solver_settings'):
        raise ValueError('参考计划没有 skeleton 求解设置')
    settings = asdict(SolverSettings(**dict(config['skeleton_solver_settings'],
                            trajectory_mode=env['SKELETON_TRAJECTORY_MODE'])))
    offsets = np.asarray([env['NAIL_OFFSETS_MM'][f] for f in FINGERS],float)
    if offsets.shape != (5,3) or not np.isfinite(offsets).all():
        raise ValueError('Notebook M3 偏移无效')
    return dict(notebook=str(path),notebook_sha256=hashlib.sha256(content).hexdigest(),
                reference_plan=str(reference),reference_sha256=hashlib.sha256(reference_bytes).hexdigest(),
                solver_settings=settings,nail_offsets_mm=offsets.tolist(),
                preparation_slowdown=float(env['PREPARATION_SLOWDOWN']),
                recorded_slowdown=float(env['MIN_SLOWDOWN']),
                max_recorded_slowdown=env['MAX_RECORDED_SLOWDOWN'],
                max_total_slowdown=env['MAX_TOTAL_SLOWDOWN'])
