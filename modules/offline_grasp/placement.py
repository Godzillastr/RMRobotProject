"""World placement shared by IK and dynamics, without relocating recorded motion."""
import numpy as np
from scipy.spatial.transform import Rotation

from modules.mocap_cube import Y_UP_TO_Z_UP


def world_pose(value):
    pose=np.asarray(value,float)
    if (pose.shape!=(4,4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3],[0,0,0,1],atol=1e-10,rtol=0)
            or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-8,rtol=0)
            or not np.isclose(np.linalg.det(pose[:3,:3]),1.,atol=1e-8,rtol=0)):
        raise ValueError('世界位姿需要有限的 SE(3) 矩阵')
    return pose


def initial_placement(mocap_rigid,rigid_cube, *, frame='mocap-world',cube_position=None,
                      scene_yaw_deg=None,base_position=None,base_yaw_deg=None):
    mocap_rigid,rigid_cube=world_pose(mocap_rigid),world_pose(rigid_cube)
    alignment=np.eye(4)
    alignment[:3,:3]=Y_UP_TO_Z_UP
    initial_cube=alignment@mocap_rigid@rigid_cube
    if frame=='mocap-world':
        if cube_position is not None or scene_yaw_deg is not None:
            raise ValueError('mocap-world 从动捕读取方块位姿；指定方块位置/场景旋转须显式使用 --scene-frame relocated')
        base_position=(-.6,-.2,-.1) if base_position is None else base_position
    elif frame=='relocated':
        p=np.asarray((0.,.5,.3) if cube_position is None else cube_position,float)
        yaw_offset=0. if scene_yaw_deg is None else scene_yaw_deg
        if p.shape!=(3,) or not np.isfinite(p).all() or p[2]<=.025 or not np.isfinite(yaw_offset):
            raise ValueError('虚拟方块位置需要有限的米制 XYZ，中心高于 25 mm')
        yaw=np.arctan2(initial_cube[1,0],initial_cube[0,0])
        initial_cube[:3,:3]=Rotation.from_euler('z',yaw+np.deg2rad(yaw_offset)).as_matrix()
        initial_cube[:3,3]=p
        alignment=initial_cube@np.linalg.inv(rigid_cube)@np.linalg.inv(mocap_rigid)
        base_position=(0.,0.,0.) if base_position is None else base_position
    else:
        raise ValueError('scene frame 必须为 mocap-world 或 relocated')
    p=np.asarray(base_position,float)
    if p.shape!=(3,) or not np.isfinite(p).all():
        raise ValueError('基座位置需要三个有限的 MuJoCo 世界坐标，单位米')
    if base_yaw_deg is None:
        delta=initial_cube[:2,3]-p[:2]
        base_yaw_deg=np.degrees(np.arctan2(delta[1],delta[0])) if frame=='mocap-world' else 0.
    if not np.isfinite(base_yaw_deg):
        raise ValueError('基座水平朝向必须有限')
    base_pose=np.eye(4)
    base_pose[:3,:3]=Rotation.from_euler('z',base_yaw_deg,degrees=True).as_matrix()
    base_pose[:3,3]=p
    return dict(alignment=alignment,initial_cube=initial_cube,base_pose=base_pose)


def place_model_base(model,pose):
    """IK uses world targets; move only the robot root, leaving qpos unchanged."""
    pose=world_pose(pose)
    root=model.body('base_link').id
    if model.body_parentid[root]!=0:
        raise ValueError('离线模型需要 base_link 为世界的直接子节点')
    model.body_pos[root]=pose[:3,3]
    model.body_quat[root]=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]


def wrist_reachability(model,target):
    """Triangle-inequality bound; a pass is necessary, never sufficient for IK."""
    root=model.body('base_link').id
    shoulder=model.body('Link1').id
    if model.body_parentid[shoulder]!=root:
        raise ValueError('可达性检查要求 Link1 直接连接基座')
    rotation=Rotation.from_quat(model.body_quat[root][[1,2,3,0]]).as_matrix()
    origin=model.body_pos[root]+rotation@model.body_pos[shoulder]
    radius=0.
    body=model.body('right_base_link').id
    while body!=shoulder:
        if body==0:
            raise ValueError('手腕未连接到机械臂肩部')
        if model.body_jntnum[body]:
            joints=range(model.body_jntadr[body],model.body_jntadr[body]+model.body_jntnum[body])
            # This link-length bound is valid for this URDF's zero-anchor hinges.
            if any(model.jnt_type[j]!=3 or np.linalg.norm(model.jnt_pos[j])>1e-12 for j in joints):
                raise ValueError('链长上界检查仅支持零偏置转动关节')
        radius+=float(np.linalg.norm(model.body_pos[body]))
        body=int(model.body_parentid[body])
    target=np.asarray(target,float)
    if target.shape!=(3,) or not np.isfinite(target).all():
        raise ValueError('首帧手腕坐标无效')
    distance=float(np.linalg.norm(target-origin))
    return dict(target_wrist_world_m=target.tolist(),shoulder_world_m=origin.tolist(),
                shoulder_to_target_m=distance,conservative_reach_upper_bound_m=radius,
                position_error_lower_bound_m=max(0.,distance-radius),
                position_reachable=bool(distance<=radius+1e-9),
                note='仅位置必要条件；未放松关节限位、手腕朝向或原重定向验收')
