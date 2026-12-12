"""Actuator-only execution and contact-based grasp metrics; never drives the cube."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from contextlib import nullcontext

import mujoco
import numpy as np

from modules.sim_teleop.scene import (
    FINGERS, SimulationScene, build_scene, numbers, resolve_fingertip_contact,
)
from modules.offline_grasp.planning import controls_from_qpos,recorded_only


def evaluate_lift(log, *, clearance_m=.02, hold_s=1., penetration_limit_m=.002):
    times = np.asarray(log['time_s'],float)
    clearance = np.asarray(log['clearance_m'],float)
    forces = np.asarray(log['finger_force_n'],float)
    if (times.ndim != 1 or len(times)<2 or np.any(np.diff(times)<=0)
            or clearance.shape != times.shape or forces.shape != (len(times),5)
            or not np.isfinite(times).all() or not np.isfinite(clearance).all()
            or not np.isfinite(forces).all()):
        raise ValueError('抓取指标需要递增时间与有效高度和五指接触力')
    free = ~np.asarray(log['table_contact'],bool) & ~np.asarray(log['other_support'],bool)
    elevated = (clearance>=clearance_m) & free
    pinched = ((forces[:,0]>.01) & np.any(forces[:,1:]>.01,axis=1)
               & np.asarray(log['opposing_contact'],bool))
    def longest(mask):
        edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
        intervals = [[float(times[a]),float(times[b-1])] for a,b in zip(edges[::2],edges[1::2])]
        return max((b-a for a,b in intervals),default=0.),intervals
    geometric,geometric_intervals=longest(elevated)
    pinch,pinch_intervals=longest(elevated&pinched)
    penetration=np.asarray(log['penetration_m'],float)
    reliable=bool(penetration.shape==times.shape and np.isfinite(penetration).all()
                  and np.max(penetration)<=penetration_limit_m)
    return dict(reliable_success=bool(pinch>=hold_s and reliable),
                geometric_lift=bool(geometric>=hold_s),pinch_lift=bool(pinch>=hold_s),
                physical_reliability=reliable,geometric_lift_longest_s=geometric,
                pinch_lift_longest_s=pinch,geometric_lift_intervals_s=geometric_intervals,
                pinch_lift_intervals_s=pinch_intervals,max_clearance_m=float(clearance.max()),
                max_penetration_m=float(penetration.max()),criteria=dict(clearance_m=clearance_m,
                 hold_s=hold_s,penetration_limit_m=penetration_limit_m))


def contact_metrics(scene):
    """Count only cube contacts; classify all finger links, palm/arm and support."""
    model,data=scene.model,scene.data
    cube_id=model.geom('cube_surface').id
    forces=np.zeros(5)
    directions=np.zeros((5,3))
    table,other,depth=False,False,0.
    details=[]
    for index,contact in enumerate(data.contact):
        if cube_id not in (contact.geom1,contact.geom2):
            continue
        gid=contact.geom2 if contact.geom1==cube_id else contact.geom1
        geom=model.geom(gid)
        body=model.body(int(geom.bodyid[0])).name or ''
        wrench=np.zeros(6)
        mujoco.mj_contactForce(model,data,index,wrench)
        normal=max(0.,float(wrench[0]))
        depth=max(depth,max(0.,-float(contact.dist)))
        finger=next((i for i,f in enumerate(FINGERS) if body.startswith(f'right_{f}_link_')),None)
        name=geom.name or f'geom_{gid}'
        if finger is not None:
            forces[finger]+=normal
            directions[finger]+=np.asarray(contact.frame).reshape(3,3)[0]*normal*(
                -1 if contact.geom1==cube_id else 1)
            category=FINGERS[finger]
        elif name in ('worktable','floor'):
            table=table or normal>.01
            category=name
        else:
            other=other or normal>.01
            category='palm_or_arm'
        details.append(dict(geom=name,body=body,category=category,normal_n=normal,
                            distance_m=float(contact.dist)))
    norm=np.linalg.norm(directions,axis=1)
    cosines=(directions[1:]@directions[0])/np.maximum(norm[1:]*norm[0],1e-20)
    opposed=bool(forces[0]>.01 and np.any((forces[1:]>.01)&(cosines<-.25)))
    return dict(finger_force_n=forces,opposing_contact=opposed,table_contact=table,other_support=other,
                penetration_m=depth,contacts=details)


def robot_table_metrics(scene):
    """All robot-to-table contacts, including fingers and hand/arm support."""
    model,data=scene.model,scene.data
    forces=np.zeros(6)  # thumb/index/middle/ring/little, then hand/arm
    depth=0.
    details=[]
    table=model.geom('worktable').id
    robot_root=model.body('base_link').id
    for index,contact in enumerate(data.contact):
        if table not in (contact.geom1,contact.geom2):continue
        gid=int(contact.geom2 if contact.geom1==table else contact.geom1)
        identity=int(model.geom_bodyid[gid])
        body=model.body(identity).name or ''
        ancestor=identity
        while ancestor and ancestor!=robot_root:
            ancestor=int(model.body_parentid[ancestor])
        if ancestor!=robot_root:continue
        force=np.zeros(6)
        mujoco.mj_contactForce(model,data,index,force)
        normal=max(0.,float(force[0]))
        finger=next((i for i,f in enumerate(FINGERS) if body.startswith(f'right_{f}_link_')),5)
        forces[finger]+=normal
        depth=max(depth,max(0.,-float(contact.dist)))
        details.append(dict(body=body,geom=model.geom(gid).name,normal_n=normal,distance_m=float(contact.dist)))
    return dict(robot_table_force_n=forces,robot_table_penetration_m=depth,contacts=details)


def initialize_scene(action, *, mass=.1, fingertip_contact=None):
    """Set initial robot/cube once; marker balls have no contact or mass."""
    scene=build_scene(mass=mass,fingertip_contact=fingertip_contact)
    config=json.loads(str(np.asarray(action['config']).item()))
    cube=json.loads(Path(config['cube_calibration']).read_text())
    root=ET.fromstring(scene.xml)
    from modules.offline_grasp.placement import world_pose
    from scipy.spatial.transform import Rotation
    base_pose=world_pose(config.get('simulation_base_pose_world',np.eye(4)))
    base=next(b for b in root.iter('body') if b.get('name')=='base_link')
    base.set('pos',numbers(base_pose[:3,3]))
    base.set('quat',numbers(Rotation.from_matrix(base_pose[:3,:3]).as_quat()[[3,0,1,2]]))
    # The mocap origin is not a measured floor. Keep the virtual floor at or below the base.
    floor=next(g for g in root.iter('geom') if g.get('name')=='floor')
    floor.set('pos',numbers([0.,0.,min(0.,base_pose[2,3])]))
    body=next(b for b in root.iter('body') if b.get('name')=='cube')
    for identity,point in zip(cube['marker_ids'],cube['model_markers_cube_m']):
        ET.SubElement(body,'geom',name=f'cube_ball_{identity}',type='sphere',pos=numbers(point),
                      size=str(cube['ball_radius_m']),rgba='.65 .68 .7 1',mass='0',contype='0',conaffinity='0')
    xml=ET.tostring(root,encoding='unicode')
    model=mujoco.MjModel.from_xml_string(xml)
    scene=SimulationScene(model,mujoco.MjData(model),xml,scene.cube_halfsize,scene.pads)
    ctrl=controls_from_qpos(action['controls'],action['control_names'],scene.control_names)[0]
    scene.data.qpos[scene.control_qpos]=ctrl
    for f in FINGERS[1:]:
        scene.data.joint(f'right_{f}_joint_4').qpos[0]=scene.data.joint(f'right_{f}_joint_3').qpos[0]
    scene.data.ctrl[:]=ctrl
    scene.set_cube_pose(action['initial_cube_pose'])
    scene.place_worktable(action['initial_cube_pose'])
    scene.model.geom('cube_reference_visual').rgba[3]=0.
    mujoco.mj_forward(scene.model,scene.data)
    return scene


def _save_runtime_scene(scene,path):
    root=ET.fromstring(scene.xml)
    for body in root.iter('body'):
        if body.get('mocap')=='true':
            identity=scene.model.body(body.get('name')).mocapid[0]
            body.set('pos',numbers(scene.data.mocap_pos[identity]))
            body.set('quat',numbers(scene.data.mocap_quat[identity]))
    ghost=next(g for g in root.iter('geom') if g.get('name')=='cube_reference_visual')
    ghost.set('rgba','1 .65 .1 0')
    keys=ET.SubElement(root,'keyframe')
    ET.SubElement(keys,'key',name='episode_initial',qpos=numbers(scene.data.qpos),
                  qvel=numbers(scene.data.qvel),ctrl=numbers(scene.data.ctrl),
                  mpos=numbers(scene.data.mocap_pos),mquat=numbers(scene.data.mocap_quat))
    ET.indent(root)
    Path(path).write_text(ET.tostring(root,encoding='unicode'),encoding='utf-8')


def run_episode(scene,action,output, *, settle_s=.3,hold_s=2.,view_tick=None):
    """Caller initializes once. No robot/cube qpos assignments occur in this loop."""
    output=Path(output)
    times=np.asarray(action['time_s'],float)
    controls=controls_from_qpos(action['controls'],action['control_names'],scene.control_names)
    if (len(times)<2 or times.shape!=(len(controls),) or times[0]!=0
            or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or not np.isfinite([settle_s,hold_s]).all() or min(settle_s,hold_s)<0
            or np.any(controls<scene.model.actuator_ctrlrange[:,0]-1e-10)
            or np.any(controls>scene.model.actuator_ctrlrange[:,1]+1e-10)):
        raise ValueError('仿真需要有效递增计划、限位内控制与非负稳定/保持时长')
    dt=float(scene.model.opt.timestep)
    if not np.isclose(dt,.001):
        raise ValueError('本试验要求物理步长为 1 ms')
    output.mkdir(parents=True,exist_ok=False)
    _save_runtime_scene(scene,output/'scene.xml')
    model,data=scene.model,scene.data
    table_top=float(data.geom('worktable').xpos[2]+model.geom('worktable').size[2])
    log={k:[] for k in ('time_s','clearance_m','cube_position_m','table_contact','other_support',
        'finger_force_n','opposing_contact','penetration_m','joint_error_rad','actuator_saturated',
        'robot_table_force_n','robot_table_penetration_m')}
    states={k:[] for k in ('time_s','qpos','qvel','controls','actual_controls','stage','source_recording_time_s')}
    geometric=all(k in action for k in ('tip_target_pos','bone_target_rot'))
    if geometric:
        states.update({k:[] for k in ('actual_tips_m','actual_tip_error_mm','actual_pinch_error_mm',
                                      'actual_bone_error_deg')})
        from scripts.rm65_gaia_skeleton_solver import ArmHandKinematics
        config=json.loads(np.asarray(action['config']).item())
        recording=json.loads(Path(config['recording']['path']).read_text())
        manifest=json.loads((Path(recording['hand_dir'])/'manifest.json').read_text())
        kinematics=ArmHandKinematics(model,manifest)
    elapsed=0.
    total=settle_s+float(times[-1])+hold_s
    command=controls[0].copy()
    arm_tick,hand_tick=-1,-1
    initial_sim_time=float(data.time)
    invalid=None
    cancelled=False
    with (output/'contacts.jsonl').open('w') as stream:
        for step in range(int(np.ceil(total/dt))+1):
            elapsed=step*dt
            if view_tick is not None and step%5==0 and not view_tick(scene,elapsed):
                cancelled=True
                break
            replay_time=float(np.clip(elapsed-settle_s,0,times[-1]))
            tick5=int((replay_time+1e-10)/.005)
            tick100=int((replay_time+1e-10)/.1)
            if tick5!=arm_tick:
                stamp=min(tick5*.005,times[-1])
                command[:6]=[np.interp(stamp,times,controls[:,j]) for j in range(6)]
                arm_tick=tick5
            if tick100!=hand_tick:
                stamp=min(tick100*.1,times[-1])
                command[6:]=[np.interp(stamp,times,controls[:,j]) for j in range(6,22)]
                hand_tick=tick100
            # A final non-grid sample must still reach its explicit endpoint.
            if replay_time>=times[-1]:
                command[:]=controls[-1]
            scene.step(command)
            if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                    or data.time<initial_sim_time+(step+.5)*dt):
                invalid='MuJoCo non-finite state or automatic reset'
                break
            contact=contact_metrics(scene)
            table_contact=robot_table_metrics(scene)
            cube=data.body('cube')
            clearance=float(cube.xpos[2]-np.abs(cube.xmat.reshape(3,3)[2])@scene.cube_halfsize-table_top)
            error=data.qpos[scene.control_qpos]-command
            saturated=np.abs(data.actuator_force)>=.99*np.max(np.abs(model.actuator_forcerange),axis=1)
            measured=dict(time_s=elapsed+dt,clearance_m=clearance,cube_position_m=cube.xpos.copy(),
                joint_error_rad=error.copy(),actuator_saturated=saturated.copy(),
                robot_table_force_n=table_contact['robot_table_force_n'],
                robot_table_penetration_m=table_contact['robot_table_penetration_m'],
                **{k:contact[k] for k in ('table_contact','other_support','finger_force_n','opposing_contact','penetration_m')})
            for k,v in measured.items():log[k].append(v)
            if step%5==0:
                index=int(np.clip(np.searchsorted(times,replay_time,side='right')-1,0,len(times)-1))
                stage='Settle' if elapsed<settle_s else ('Final hold' if elapsed>settle_s+times[-1] else str(action['stage'][index]))
                source=float(action['source_recording_time_s'][index])
                for k,v in dict(time_s=elapsed+dt,qpos=data.qpos.copy(),qvel=data.qvel.copy(),
                     controls=command.copy(),actual_controls=data.qpos[scene.control_qpos].copy(),
                     stage=stage,source_recording_time_s=source).items():states[k].append(v)
                if geometric:
                    from scipy.spatial.transform import Rotation
                    # Read actual link transforms, including compliant follower joints.
                    bones=data.xmat[kinematics.bone_ids].reshape(15,3,3)
                    tips=data.xpos[kinematics.distal_ids]+np.einsum('fij,fj->fi',bones[2::3],kinematics.offsets)
                    wanted=np.asarray(action['tip_target_pos'][index])
                    states['actual_tips_m'].append(tips.copy())
                    states['actual_tip_error_mm'].append(np.linalg.norm(tips-wanted,axis=1)*1000)
                    states['actual_pinch_error_mm'].append(np.linalg.norm(
                        (tips[1:]-tips[:1])-(wanted[1:]-wanted[:1]),axis=1)*1000)
                    target_bones=np.asarray(action['bone_target_rot'][index])
                    valid_bones=np.isfinite(target_bones).all(axis=(1,2))
                    angles=np.full(15,np.nan)
                    if np.any(valid_bones):
                        angles[valid_bones]=np.degrees(Rotation.from_matrix(
                            target_bones[valid_bones].transpose(0,2,1)@bones[valid_bones]).magnitude())
                    states['actual_bone_error_deg'].append(angles)
                stream.write(json.dumps(dict(time_s=elapsed+dt,contacts=contact['contacts'],
                    robot_table_contacts=table_contact['contacts']),ensure_ascii=False)+'\n')
            if step and step%10000==0:
                print(f'物理仿真 {elapsed:.1f}/{total:.1f} s，方块离桌 {clearance*1000:.1f} mm',flush=True)
    log={k:np.asarray(v) for k,v in log.items()}
    states={k:np.asarray(v) for k,v in states.items()}
    np.savez_compressed(output/'metrics.npz',**log)
    np.savez_compressed(output/'states.npz',**states)
    if len(log['time_s'])<2:
        result=dict(status='cancelled' if cancelled else 'invalid_physics',failure=invalid or 'Insufficient physical samples',
                    reliable_success=False,geometric_lift=False,pinch_lift=False,
                    physical_reliability=False,valid_samples=len(log['time_s']))
        (output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        return result
    result=evaluate_lift(log)
    result.update(status='cancelled' if cancelled else ('completed' if invalid is None else 'invalid_physics'),
        failure=invalid,mass_kg=float(model.body('cube').mass[0]),timestep_s=dt,
        table_top_m=table_top,settle_s=settle_s,final_hold_s=hold_s,
        joint_tracking_peak_deg=np.degrees(abs(log['joint_error_rad']).max(axis=0)).tolist(),
        actuator_saturation_fraction=log['actuator_saturated'].mean(axis=0).tolist(),
        finger_force_peak_n=log['finger_force_n'].max(axis=0).tolist(),
        robot_table_force_peak_n=log['robot_table_force_n'].max(axis=0).tolist(),
        robot_table_contact_duration_s=(np.sum(log['robot_table_force_n']>.01,axis=0)*dt).tolist(),
        robot_table_max_penetration_m=float(log['robot_table_penetration_m'].max()),
        robot_table_interference=bool(np.any(log['robot_table_force_n']>.01)),
        terminal_clearance_m=float(log['clearance_m'][-1]),
        terminal_slip=bool(result['pinch_lift'] and log['clearance_m'][-1]<.02),
        plan_end_s=float(times[-1]),robot_control_names=scene.control_names,
        assumptions=['unidentified friction .8; cube mass supplied in config',
                     'original scene gravcomp and actuator gains; no robot self-collision',
                     'cube poses initialized once; no weld or external lifting force',
                     '20 mm height criterion alone does not prove opposing pinch; force contacts also required'])
    if invalid or cancelled:result['reliable_success']=False
    if geometric:
        recorded=states['stage']=='Recorded trajectory'
        for key in ('actual_tip_error_mm','actual_pinch_error_mm','actual_bone_error_deg'):
            subset=states[key][recorded]
            any_valid=np.isfinite(subset).any(axis=0)
            result[key.replace('error','peak_error')]=(
                [float(np.nanmax(subset[:,j])) if any_valid[j] else None for j in range(subset.shape[1])]
                if np.any(any_valid) else None)
    groups=[]
    stages=states['stage']
    changes=np.r_[0,np.flatnonzero(stages[1:]!=stages[:-1])+1,len(stages)]
    for a,b in zip(changes[:-1],changes[1:]):
        groups.append(dict(stage=str(stages[a]),start_s=float(states['time_s'][a]),
                           end_s=float(states['time_s'][b-1])))
    result['stages']=groups
    for name in ('scene.xml','states.npz','metrics.npz'):
        result[name.replace('.','_')+'_sha256']=hashlib.sha256((output/name).read_bytes()).hexdigest()
    (output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def append_wrist_diagnostics(action,output):
    """Postprocess recorded states, without stepping or changing the physical result."""
    from scipy.spatial.transform import Rotation
    from modules.offline_grasp.planning import interpolate_wrist_targets
    output=Path(output)
    summary=json.loads((output/'summary.json').read_text())
    if 'wrist_target_rot' not in action or summary['status']!='completed':return
    with np.load(output/'states.npz',allow_pickle=False) as z:
        states={key:z[key] for key in z.files}
    model=mujoco.MjModel.from_xml_path(str(output/'scene.xml'))
    data=mujoco.MjData(model)
    valid=np.isfinite(action['wrist_target_rot']).all(axis=(1,2))
    clock=np.asarray(action['time_s'])[valid]
    query=states['time_s']-summary['settle_s']-summary['timestep_s']
    query[(states['stage']!='Recorded trajectory')&(states['stage']!='Final hold')]=np.nan
    desired=interpolate_wrist_targets(clock,action['wrist_target_rot'][valid],query)
    errors=np.full(len(query),np.nan)
    for i in np.flatnonzero(np.isfinite(query)):
        data.qpos[:]=states['qpos'][i]
        mujoco.mj_kinematics(model,data)
        errors[i]=np.degrees(Rotation.from_matrix(desired[i].T@data.body('right_base_link').xmat.reshape(3,3)).magnitude())
    states['actual_wrist_error_deg']=errors
    np.savez_compressed(output/'states.npz',**states)
    summary['actual_wrist_peak_error_deg']=float(np.nanmax(errors))
    summary['states_npz_sha256']=hashlib.sha256((output/'states.npz').read_bytes()).hexdigest()
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')


def simulate(plan_path,output, *, mass=.1,settle_s=0.,hold_s=2.,view=False,speed=1.,
             start_paused=False,include_preparation=False,fingertip_contact=None):
    plan_path=Path(plan_path).resolve()
    tip_contact=resolve_fingertip_contact(fingertip_contact)
    with np.load(plan_path,allow_pickle=False) as archive:
        action={key:archive[key] for key in archive.files}
    if not include_preparation:action=recorded_only(action)
    scene=initialize_scene(action,mass=mass,fingertip_contact=tip_contact)
    if view:
        from modules.offline_grasp.live_view import live_observer
        observer=live_observer(scene,speed=speed,start_paused=start_paused,action=action,settle_s=settle_s)
    else:observer=nullcontext(None)
    with observer as view_tick:
        result=run_episode(scene,action,output,settle_s=settle_s,hold_s=hold_s,view_tick=view_tick)
    append_wrist_diagnostics(action,output)
    result=json.loads((Path(output)/'summary.json').read_text())
    result['fingertip_contact']=tip_contact
    result['assumptions']=[
        f"fingertip contact ({tip_contact['preset']}): friction={list(tip_contact['friction'])}, "
        f"solref={list(tip_contact['solref'])}, solimp={list(tip_contact['solimp'])}, "
        f"condim={tip_contact['condim']}, impratio={tip_contact['impratio']}, noslip={tip_contact['noslip_iterations']}",
        *result.get('assumptions',[])[1:],
    ]
    (Path(output)/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    config=json.loads(np.asarray(action['config']).item())
    config.update(plan_path=str(plan_path),plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                  mass_kg=mass,friction=scene.model.geom('cube_surface').friction.tolist(),
                  fingertip_contact=tip_contact,
                  control_periods_s=dict(arm=.005,hand=.1),settle_s=settle_s,hold_s=hold_s,
                  live_view=bool(view),view_speed=float(speed),include_preparation=bool(include_preparation),
                  initial_robot_control_rad=action['controls'][0].tolist())
    (Path(output)/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    return result
