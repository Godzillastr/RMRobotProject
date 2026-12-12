"""Reuse the hardware Notebook's solver, preparation, retiming and acceptance."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from modules.mocap_cube import load_recording as load_cube_recording, Y_UP_TO_Z_UP
from modules.offline_grasp.targets import ROOT, notebook_settings
from modules.offline_grasp.placement import initial_placement,place_model_base,wrist_reachability
from modules.sim_teleop.scene import ARM_NAMES, HAND_NAMES


def controls_from_qpos(qpos, joint_names, control_names):
    qpos, joint_names = np.asarray(qpos), list(joint_names)
    if (qpos.ndim != 2 or qpos.shape[1] != len(joint_names)
            or len(set(joint_names)) != len(joint_names) or not np.isfinite(qpos).all()
            or any(name not in joint_names for name in control_names)):
        raise ValueError('控制映射需要完整的按名标量关节轨迹，不接受 freejoint 分量')
    return qpos[:,[joint_names.index(name) for name in control_names]].copy()


def recorded_only(action):
    """Start at the first recorded pose without changing its retimed commands."""
    times=np.asarray(action['time_s'],float)
    stages=np.asarray(action['stage'])
    recorded=np.flatnonzero(stages=='Recorded trajectory')
    if (times.ndim!=1 or stages.shape!=times.shape or len(recorded)<2
            or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or np.any(stages[recorded[0]:]!='Recorded trajectory')):
        raise ValueError('需要连续有效的录制动作段')
    first=int(recorded[0])
    fields=('time_s','stage','qpos','controls','source_recording_time_s','wrist_target_rot',
            'object_pos','object_rot','marker_pos','mocap_tip_pos','corrected_tip_pos',
            'tip_target_pos','tip_pos','tip_error_mm','pinch_error_mm','pinch_gap_error_mm',
            'bone_target_rot','bone_error_deg','hand_valid','hand_age_s','error_mm_deg',
            'reference_hand_pos','finger_valid','bone_valid')
    result=dict(action)
    for name in fields:
        if name in action:
            value=np.asarray(action[name])
            if not value.ndim or len(value)!=len(times):
                raise ValueError(f'录制字段 {name} 与计划帧数不一致')
            result[name]=value[first:].copy()
    # Rebuild an exact uniform clock to avoid floating-point subtraction drift.
    if np.allclose(np.diff(times),np.diff(times)[0],atol=1e-10,rtol=0):
        result['time_s']=np.arange(len(times)-first)*(times[1]-times[0])
    else:result['time_s']=times[first:]-times[first]
    if 'config' in action:
        config=json.loads(np.asarray(action['config']).item())
        config.update(preparation_removed=True,
                      removed_preparation_s=float(config.get('removed_preparation_s',0.))+float(times[first]-times[0]),
                      offline_initialization='first retargeted recorded pose, zero joint velocities')
        config.setdefault('simulation_base_pose_world',np.eye(4).tolist())
        result['config']=json.dumps(config,ensure_ascii=False)
    return result


def validate_raw_fit(action, *, tactile_mode='none', max_surface_error_mm=10.0):
    """离线规划求解后的几何拟合硬阈值验收约束（任一超限即终止规划并写入 failure.json）。

    包含三项硬性验收标准：
      1. 全段手腕朝向最大偏差 <= MAX_WRIST_ERROR_DEG（定义于 scripts/replay_rm65_gaia_live_target.py）。
      2. 拇指自由空间位置最大偏差 <= MAX_THUMB_ERROR_MM（默认 15 mm；触觉模式下仅在未接触帧 w_0 <= 1e-6 检查）。
      3. 触觉满接触段 (contact_weight >= 0.99) 指腹贴面位置误差 <= max_surface_error_mm（默认 10 mm）。
    """
    sys.path.insert(0,str(ROOT/'scripts'))
    from replay_rm65_gaia_live_target import MAX_THUMB_ERROR_MM, MAX_WRIST_ERROR_DEG
    valid=np.asarray(action['hand_valid'],bool)
    tips=np.asarray(action['tip_error_mm'])[valid]
    angles=np.asarray(action['error_mm_deg'])[valid,1]
    if 'finger_valid' in action:
        fvalid=np.asarray(action['finger_valid'],bool)[valid]
        tips_ok=bool(len(tips) and fvalid[:,0].all() and fvalid[:,1].all() and np.isfinite(tips[fvalid]).all())
    else:
        tips_ok=bool(len(tips) and np.isfinite(tips).all())
    if not tips_ok:
        raise ValueError('原始指尖误差无效')
    if not np.isfinite(angles).all() or angles.max()>MAX_WRIST_ERROR_DEG:
        raise ValueError(f'原始手腕朝向误差超过 Notebook {MAX_WRIST_ERROR_DEG:g}° 限值')
    if tactile_mode=='none':
        if tips[:,0].max()>MAX_THUMB_ERROR_MM:
            raise ValueError(f'原始拇指误差超过 Notebook {MAX_THUMB_ERROR_MM:g} mm 限值')
    else:
        weight=np.asarray(action['tactile_contact_weight'])[valid]
        free_thumb=weight[:,0]<=1e-6
        if np.any(free_thumb) and tips[free_thumb,0].max()>MAX_THUMB_ERROR_MM:
            raise ValueError(f'未接触段拇指误差超过 Notebook {MAX_THUMB_ERROR_MM:g} mm 限值')
        surf=np.asarray(action['tactile_surface_error_mm'])[valid]
        contact_mask=weight>=0.99
        if np.any(contact_mask):
            vals=surf[contact_mask]
            if not np.isfinite(vals).all() or vals.max()>max_surface_error_mm:
                raise ValueError(f'触觉接触段指腹贴面误差 {float(np.nanmax(vals)):.2f} mm 超过 {max_surface_error_mm:g} mm 限值')


def interpolate_wrist_targets(times,rotations,query):
    query=np.asarray(query,float)
    result=np.full((*query.shape,3,3),np.nan)
    valid=np.isfinite(query)
    result[valid]=Slerp(times,Rotation.from_matrix(rotations))(
        np.clip(query[valid],times[0],times[-1])).as_matrix()
    return result


def attach_wrist_targets(action,hand_alignment):
    """Rebuild the original requested wrist rotation on the retimed source clock."""
    config=json.loads(np.asarray(action['config']).item())
    manifest=json.loads(Path(config['recording']['path']).read_text())
    with np.load(Path(manifest['hand_dir'])/'trajectory.npz',allow_pickle=False) as hand:
        indices=hand['source_indices']
    with np.load(manifest['wrist'],allow_pickle=False) as wrist:
        times=wrist['time_s'][indices]
        relative=wrist['rotation_object_hand'][indices]
    raw=load_cube_recording(manifest['source'],rigid_id=manifest['rigid_id'],
                            marker_ids=tuple(manifest['marker_ids']),unit=manifest['unit'])
    rotations=np.asarray(action['calibration'])[:3,:3]@raw.rigid_rotation[indices]@relative@hand_alignment
    action['wrist_target_rot']=interpolate_wrist_targets(times,rotations,action['source_recording_time_s'])
    return action


def plan(recording_path, cube_calibration, output, *, cube_position=None,
         scene_yaw_deg=None, notebook=None,include_preparation=False,
         scene_frame='mocap-world',base_position=None,base_yaw_deg=None,
         tactile_mode='none',tactile_file=None,target_force_n=3.0,
         tactile_on_adc=100.0,tactile_off_adc=50.0,tactile_top_k=2,
         pad_align_sigma_rad=0.12,surface_normal_sigma_mm=2.0,
         surface_tangent_sigma_mm=5.0,nail_offsets_mm=None,
         solver_overrides=None,allow_partial_hand=None):
    # These functions do not open devices; never call hardware.plan/devices.
    if tactile_mode not in ('none','surface-press'):
        raise ValueError('tactile_mode 必须为 none 或 surface-press')
    if not np.isfinite(target_force_n) or target_force_n<0:
        raise ValueError('target_force_n 必须为有限非负数')
    sys.path.insert(0,str(ROOT/'scripts'))
    import replay_rm65_gaia_hardware as hardware
    from replay_recording import load_recording
    from rm65_gaia_skeleton_solver import SolverSettings

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'规划目录已存在：{output}')
    # 默认从硬件 Notebook 及其引用的 SKELETON_REFERENCE_PLAN 读取基准 solver_settings；
    # 若离线实验传入 solver_overrides（例如修改 bone_sigma_rad / wrist_sigma_rad 等权重），在此覆盖并校验合法性。
    settings = notebook_settings() if notebook is None else notebook_settings(notebook)
    resolved_solver_settings = dict(settings['solver_settings'])
    if solver_overrides:
        if not isinstance(solver_overrides, dict):
            raise ValueError('solver_overrides 必须是 SolverSettings 字段字典')
        resolved_solver_settings.update(solver_overrides)
        resolved_solver_settings = asdict(SolverSettings(**resolved_solver_settings))
    recording = load_recording(recording_path)
    calibration_path = Path(cube_calibration).resolve()
    cube = json.loads(calibration_path.read_text())
    if cube['source_sha256'] != recording.digests['source_sha256']:
        raise ValueError('方块标定与手部录制来源不一致')
    model = hardware.load_model()
    with np.load(recording.hand_dir/'trajectory.npz',allow_pickle=False) as hand:
        index = int(hand['source_indices'][0])
    raw = load_cube_recording(recording.source,rigid_id=recording.rigid_id,
                              marker_ids=recording.marker_ids,unit=recording.unit)
    mocap_rigid = np.eye(4)
    mocap_rigid[:3,:3], mocap_rigid[:3,3] = raw.rigid_rotation[index],raw.rigid_position_m[index]
    rigid_cube = np.asarray(cube['rigid_to_cube'],float)
    placement=initial_placement(mocap_rigid,rigid_cube,frame=scene_frame,
        cube_position=cube_position,scene_yaw_deg=scene_yaw_deg,
        base_position=base_position,base_yaw_deg=base_yaw_deg)
    initial_cube=placement['initial_cube']
    alignment=placement['alignment']
    base_pose=placement['base_pose']
    place_model_base(model,base_pose)
    target = initial_cube @ np.linalg.inv(rigid_cube)
    with np.load(settings['reference_plan'],allow_pickle=False) as reference:
        names = reference['joint_names'].tolist()
        q_reference = reference['qpos'][0]
    names_model = [model.joint(i).name for i in range(model.njnt)]
    qpos = controls_from_qpos(q_reference[None],names,names_model)[0]
    if nail_offsets_mm is None:
        resolved_nail_offsets = np.asarray(settings['nail_offsets_mm'], float)
    elif isinstance(nail_offsets_mm, dict):
        resolved_nail_offsets = np.asarray([nail_offsets_mm[f] for f in hardware.replay.FINGERS], float)
    else:
        resolved_nail_offsets = np.asarray(nail_offsets_mm, float)
    if resolved_nail_offsets.shape != (5, 3) or not np.isfinite(resolved_nail_offsets).all():
        raise ValueError('nail_offsets_mm 需为五指各 3 个有限毫米值')
    config = dict(retarget_method='skeleton',recorded_smooth_window=0,
                  preparation_slowdown=settings['preparation_slowdown'],
                  recorded_slowdown=settings['recorded_slowdown'],
                  max_recorded_slowdown=settings['max_recorded_slowdown'],
                  max_total_slowdown=settings['max_total_slowdown'],
                  nail_offsets_distal3_mm=dict(zip(hardware.replay.FINGERS,resolved_nail_offsets.tolist())),
                  solver_settings=resolved_solver_settings,
                  solver_overrides=solver_overrides,
                  recording=recording.provenance(),notebook_settings=settings,
                  source_motion='fixed initial alignment, preserve recorded world wrist motion',
                  scene_frame=scene_frame,scene_yaw_deg=scene_yaw_deg,
                  simulation_base_pose_world=base_pose.tolist(),
                  mocap_to_sim_world=alignment.tolist(),
                  include_preparation=bool(include_preparation),
                  preparation_s=0. if not include_preparation else None,
                  initial_cube_pose=initial_cube.tolist(),rigid_to_cube=rigid_cube.tolist(),
                  cube_calibration=str(calibration_path),
                  cube_calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
                  robot_model=str(hardware.replay.MODEL),model_sha256=hardware.file_digest(hardware.replay.MODEL),
                  tactile_mode=tactile_mode,
                  tactile_settings=(None if tactile_mode=='none' else dict(
                      target_force_n=float(target_force_n),on_adc=float(tactile_on_adc),
                      off_adc=float(tactile_off_adc),top_k=int(tactile_top_k),
                      pad_align_sigma_rad=float(pad_align_sigma_rad),
                      surface_normal_sigma_mm=float(surface_normal_sigma_mm),
                      surface_tangent_sigma_mm=float(surface_tangent_sigma_mm),
                      tactile_file=None if tactile_file is None else str(Path(tactile_file).resolve()))),
                  geometry_acceptance=('original Notebook thresholds; not relaxed'
                                       if tactile_mode=='none' else
                                       'free-space Notebook thresholds + tactile surface-flush <= 5 mm + PD force offset'))
    output.mkdir(parents=True)
    (output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    try:
        if scene_frame=='mocap-world':
            with np.load(recording.wrist,allow_pickle=False) as wrist:
                initial_wrist=mocap_rigid[:3,3]+mocap_rigid[:3,:3]@(wrist['position_mm'][index]/1000.)
            reach=wrist_reachability(model,alignment[:3,:3]@initial_wrist+alignment[:3,3])
            (output/'reachability.json').write_text(json.dumps(reach,ensure_ascii=False,indent=2)+'\n')
            if not reach['position_reachable']:
                raise ValueError(f"录制首帧手腕不可达：肩部距离 {reach['shoulder_to_target_m']*100:.2f} cm，"
                    f"模型链长上界 {reach['conservative_reach_upper_bound_m']*100:.2f} cm，"
                    f"位置误差至少 {reach['position_error_lower_bound_m']*100:.2f} cm。"
                    '已保留绝对动捕坐标和指定基座，未平移示教；去掉准备段无法改变可达范围。')
        tactile_builder=None
        tactile_report={}
        if tactile_mode=='surface-press':
            from modules.offline_grasp.tactile_surface import (
                BoxSurfaceQuery, extract_tactile_activation, load_mocap_monotonic_ns,
                resolve_tactile_path,
            )
            glove_path=resolve_tactile_path(recording.source,tactile_file)
            config['tactile_settings']['tactile_file']=str(glove_path)
            config['tactile_settings']['tactile_sha256']=hardware.file_digest(glove_path)
            (output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
            cube_halfsize=np.full(3,float(cube.get('side_m',0.05))/2.0)

            def tactile_builder(obj_pos,obj_rot,src_indices,times_sec):
                target_ns,_=load_mocap_monotonic_ns(recording.source,src_indices)
                extracted=extract_tactile_activation(
                    glove_path,target_ns,top_k=tactile_top_k,
                    on_adc=tactile_on_adc,off_adc=tactile_off_adc)
                poses=np.broadcast_to(np.eye(4),(len(obj_pos),4,4)).copy()
                poses[:,:3,:3]=np.einsum('nij,jk->nik',obj_rot,rigid_cube[:3,:3])
                poses[:,:3,3]=obj_pos+np.einsum('nij,j->ni',obj_rot,rigid_cube[:3,3])
                surface=BoxSurfaceQuery(poses,cube_halfsize)
                tactile_report.update(
                    tactile_file=str(glove_path),
                    reference_scale_adc=extracted['reference_scale_adc'].tolist(),
                    active_frames_per_finger=np.sum(extracted['active_gate'],axis=0).astype(int).tolist(),
                    peak_activity_adc=np.max(extracted['activity_adc'],axis=0).tolist(),
                    peak_activation=np.max(extracted['activation'],axis=0).tolist(),
                    params=extracted['params'],
                )
                # 组装传给 solve_skeleton_replay 的触觉几何与力约束参数字典（毫米在此统一转为米）：
                return dict(surface=surface,activation=extracted['activation'],
                            contact_weight=extracted['contact_weight'],
                            target_force_n=float(target_force_n),
                            pad_align_sigma_rad=float(pad_align_sigma_rad),
                            surface_sigma_m=float(surface_normal_sigma_mm)/1000.0,
                            surface_tangent_sigma_m=float(surface_tangent_sigma_mm)/1000.0)

        recording_meta = json.loads(Path(recording_path).read_text())
        resolved_partial = (bool(recording_meta.get('allow_partial_hand', False))
                            if allow_partial_hand is None else bool(allow_partial_hand))
        config['allow_partial_hand'] = resolved_partial
        (output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
        action = hardware.replay.build(model,recording.wrist,recording.hand_dir,recording.source,
            ako_thumb_anchor=True,start=recording.start,end=recording.end,live_object_pose=target,
            initial_qpos=qpos,rigid_id=recording.rigid_id,marker_ids=recording.marker_ids,
            unit=recording.unit,first_frame_warmup=8,
            nail_offsets_mm=resolved_nail_offsets,retarget_method='skeleton',
            arm_rate=hardware.ARM_RATE,hand_rate=hardware.HAND_RATE,
            skeleton_settings=resolved_solver_settings,preserve_object_motion=True,
            tactile_guide=tactile_builder,allow_partial_hand=resolved_partial)
        np.savez_compressed(output/'raw_action.npz',**action)
        with (output/'raw_diagnostics.json').open('w') as stream:
            errors=action['tip_error_mm'][action['hand_valid']]
            angle=action['error_mm_deg'][action['hand_valid'],1]
            diag=dict(tip_peak_mm=[
                          (None if not np.any(np.isfinite(errors[:,f])) else float(np.nanmax(errors[:,f])))
                          for f in range(errors.shape[1])],
                      wrist_peak_deg=float(np.max(angle)))
            if tactile_mode=='surface-press':
                surf=action['tactile_surface_error_mm'][action['hand_valid']]
                align=action['tactile_pad_align_error_deg'][action['hand_valid']]
                dq=action['tactile_dq_press_deg'][action['hand_valid']]
                tau=action['tactile_tau_nm'][action['hand_valid']]
                diag['tactile_surface_peak_mm']=[
                    (None if not np.any(np.isfinite(surf[:,f])) else float(np.nanmax(surf[:,f])))
                    for f in range(5)]
                diag['tactile_pad_align_peak_deg']=[
                    (None if not np.any(np.isfinite(align[:,f])) else float(np.nanmax(align[:,f])))
                    for f in range(5)]
                diag['tactile_pad_align_mean_deg']=[
                    (None if not np.any(np.isfinite(align[:,f])) else float(np.nanmean(align[:,f])))
                    for f in range(5)]
                diag['tactile_dq_press_peak_deg']=np.max(np.abs(dq),axis=0).tolist()
                diag['tactile_tau_peak_nm']=np.max(np.abs(tau),axis=0).tolist()
                tactile_report.update(
                    surface_peak_mm=diag['tactile_surface_peak_mm'],
                    pad_align_peak_deg=diag['tactile_pad_align_peak_deg'],
                    pad_align_mean_deg=diag['tactile_pad_align_mean_deg'],
                    dq_press_peak_deg=diag['tactile_dq_press_peak_deg'],
                    tau_peak_nm=diag['tactile_tau_peak_nm'],
                    target_force_n=float(target_force_n),
                    pad_align_sigma_rad=float(pad_align_sigma_rad),
                    surface_normal_sigma_mm=float(surface_normal_sigma_mm),
                    surface_tangent_sigma_mm=float(surface_tangent_sigma_mm),
                )
                (output/'tactile_diagnostics.json').write_text(
                    json.dumps(tactile_report,ensure_ascii=False,indent=2)+'\n')
            json.dump(diag,stream,indent=2)
        validate_raw_fit(action,tactile_mode=tactile_mode)
        limits=model.jnt_range[hardware.replay.joint_info(model,recording.hand_manifest['control_names'])]
        hand_alignment=action['human_to_robot_wrist_rotation'].copy()
        raw_finger_valid=action.get('finger_valid')
        raw_bone_valid=action.get('bone_valid')
        raw_split=int(np.flatnonzero(np.asarray(action['stage'])=='Recorded trajectory')[0])
        raw_rec_t=(np.asarray(action['time_s'],float)[raw_split:]-np.asarray(action['time_s'],float)[raw_split]
                   +float(action.get('recording_start_s',0.)))
        action,_=hardware.retime_action(model,action,config,recording.hand_manifest,limits,
                                        target=target,calibration=alignment)
        if raw_finger_valid is not None and not np.all(raw_finger_valid[raw_split:]):
            fv_rec=np.asarray(raw_finger_valid[raw_split:],bool)
            bv_rec=np.asarray(raw_bone_valid[raw_split:],bool)
            q_rec=np.asarray(action['source_recording_time_s'],float)
            rec_mask=np.isfinite(q_rec)
            nearest=np.clip(np.round(np.interp(q_rec[rec_mask],raw_rec_t,np.arange(len(raw_rec_t)))).astype(int),
                            0,len(raw_rec_t)-1)
            fv_out=np.zeros((len(q_rec),5),dtype=bool);fv_out[rec_mask]=fv_rec[nearest]
            bv_out=np.zeros((len(q_rec),15),dtype=bool);bv_out[rec_mask]=bv_rec[nearest]
            action['finger_valid']=fv_out;action['bone_valid']=bv_out
            for f_idx in range(5):
                bad=rec_mask & (~fv_out[:,f_idx])
                if np.any(bad):
                    for k in ('tip_target_pos','mocap_tip_pos'):
                        if k in action:action[k][bad,f_idx]=np.nan
                    if 'tip_error_mm' in action:action['tip_error_mm'][bad,f_idx]=np.nan
                    if 'reference_hand_pos' in action:
                        action['reference_hand_pos'][bad,1+4*f_idx:5+4*f_idx]=np.nan
                    if f_idx>=1:
                        for k in ('pinch_error_mm','pinch_gap_error_mm'):
                            if k in action:action[k][bad,f_idx-1]=np.nan
            for b_idx in range(15):
                bad_b=rec_mask & (~bv_out[:,b_idx])
                if np.any(bad_b):
                    if 'bone_target_rot' in action:action['bone_target_rot'][bad_b,b_idx]=np.nan
                    if 'bone_error_deg' in action:action['bone_error_deg'][bad_b,b_idx]=np.nan
        action=attach_wrist_targets(action,hand_alignment)
        # Store the desired actuator goals by names, never copy a cube freejoint.
        action['control_names']=np.array(ARM_NAMES+HAND_NAMES)
        action['controls']=controls_from_qpos(action['qpos'],names_model,ARM_NAMES+HAND_NAMES)
        action['initial_cube_pose']=initial_cube
        if not include_preparation:action=recorded_only(action)
        np.savez_compressed(output/'plan.npz',**action)
        return output/'plan.npz'
    except Exception as error:
        (output/'failure.json').write_text(json.dumps(dict(stage='planning',
            error_type=type(error).__name__,message=str(error),config=config),ensure_ascii=False,indent=2)+'\n')
        raise
