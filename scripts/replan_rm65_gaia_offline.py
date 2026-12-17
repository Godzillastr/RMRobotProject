"""Replan a saved RM65/Gaia scene without opening robot, hand or mocap devices.

Example:
    python scripts/replan_rm65_gaia_offline.py saved_plan.npz --output skeleton_plan.npz
"""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import numpy as np

import replay_rm65_gaia_hardware as workflow
from replay_recording import load_recording
from rm65_gaia_skeleton_solver import SolverSettings


def plan_summary(model, action):
    """Report durations with disjoint stage boundaries, not sample-count gaps."""
    times, stage, qpos = action['time_s'], action['stage'], action['qpos']
    starts = np.r_[0, np.flatnonzero(stage[1:] != stage[:-1]) + 1]
    ends = np.r_[starts[1:], len(times) - 1]
    segments = [dict(stage=str(stage[s]), start_s=float(times[s]), end_s=float(times[e]),
                     duration_s=float(times[e] - times[s])) for s, e in zip(starts, ends)]
    mask = stage == workflow.RECORDED_STAGE
    q, t = qpos[mask], times[mask]
    arm = workflow.addresses(model, workflow.ARM_NAMES)
    dt = np.diff(t)
    v = np.diff(q[:, arm], axis=0) / dt[:, None]
    a = 2 * np.diff(v, axis=0) / (dt[:-1] + dt[1:])[:, None]
    result = dict(total_s=float(times[-1]), stages=segments,
                  arm_peak_velocity_rad_s=np.abs(v).max(axis=0).tolist(),
                  arm_peak_acceleration_rad_s2=np.abs(a).max(axis=0).tolist())
    for key in ('tip_error_mm', 'pinch_error_mm', 'pinch_gap_error_mm', 'bone_error_deg'):
        if key in action:
            result[key] = dict(peak=np.nanmax(action[key][mask], axis=0).tolist(),
                               median=np.nanmedian(action[key][mask], axis=0).tolist())
    return result


def analysis_source_output(output):
    return workflow.replay.ROOT / 'workflow/output/rm65_gaia/analysis' / (Path(output).stem + '_source.npz')


def save_replan(model, action, old, config, recording, output, source_plan):
    """Validate and save an already computed action using common timing logic."""
    output = Path(output)
    source_output = analysis_source_output(output)
    summary_output = output.with_suffix('.summary.json')
    for path in (output, source_output, summary_output):
        if path.exists():
            raise FileExistsError(f'输出已存在，保留原文件：{path}')
    names = list(recording.hand_manifest['joint_names'])
    control_names = recording.hand_manifest['control_names']
    hand_limits = np.asarray(recording.hand_manifest['joint_limits_rad'])[
        [names.index(name) for name in control_names]]
    if 'hand_limits_rad' in old:
        hand_limits = old['hand_limits_rad']
    planned, durations = workflow.retime_action(
        model, action, config, recording.hand_manifest, hand_limits,
        target=old['target'], calibration=old['calibration'])
    recording_time = recording.end - recording.start
    report = dict(source_plan=str(Path(source_plan).resolve()), new_plan=str(output.resolve()),
                  retarget_method=config['retarget_method'], source_duration_s=recording_time,
                  source_start_s=recording.start, source_end_s=recording.end,
                  source_action=str(source_output.resolve()),
                  old=plan_summary(model, old) if 'time_s' in old else None,
                  new=plan_summary(model, planned), **durations)
    if config['retarget_method'] == 'skeleton':
        recorded = action['hand_valid']
        raw = action['qpos'][recorded]
        report['source_node_tip_peak_mm'] = np.max(action['tip_error_mm'][recorded], axis=0).tolist()
        report['source_max_joint_step_deg'] = float(np.degrees(np.abs(np.diff(raw, axis=0)).max()))
        report['source_total_joint_travel_deg'] = np.degrees(np.abs(np.diff(raw, axis=0)).sum(axis=0)).tolist()
        report['optimizer_nfev'] = int(action['optimizer_nfev'])
        report['optimizer_cost'] = float(action['optimizer_cost'])
    source_output.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with source_output.open('xb') as file:
        np.savez_compressed(file, **action, target=old['target'], calibration=old['calibration'],
                            config=np.array(json.dumps(config)))
    with output.open('xb') as file:
        np.savez_compressed(file, **planned)
    with summary_output.open('x', encoding='utf-8') as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f'新计划：{output}\n对比报告：{summary_output}', flush=True)
    return output


def replan(source_plan, output, method='skeleton', initialization_mode='continuous', knot_interval_s=.05,
           lsmr_tol=1e-6, trajectory_mode='global', max_recorded_slowdown=None,max_total_slowdown=None):
    output = Path(output)
    for path in (output, output.with_suffix('.summary.json'), analysis_source_output(output)):
        if path.exists():
            raise FileExistsError(f'输出已存在，保留原文件：{path}')
    loader = workflow.load_planning_failure if Path(source_plan).suffix == '.json' else workflow.load_plan
    model, old, original = loader(source_plan)
    if not original.get('recording'):
        raise ValueError('离线重规划需要录制清单来源，请在现场规划时指定 --recording')
    provenance = original['recording']
    recording = load_recording(Path(provenance['path']), provenance['start_s'], provenance['end_s'])
    if recording.provenance() != provenance:
        raise ValueError('录制来源与原计划不一致，拒绝离线重规划')
    config = dict(original, retarget_method=method,
                  offline_replanned_from=str(Path(source_plan).resolve()),
                  arm_rate_rad_s_rad_s2=list(workflow.ARM_RATE),
                  hand_rate_rad_s_rad_s2=list(workflow.HAND_RATE))
    for name,value in (('max_recorded_slowdown',max_recorded_slowdown),('max_total_slowdown',max_total_slowdown)):
        if value is not None:config[name]=value
    if method == 'skeleton':
        config['recorded_smooth_window'] = 0
        config['skeleton_solver_settings'] = asdict(SolverSettings(
            initialization_mode=initialization_mode, knot_interval_s=knot_interval_s, lsmr_tol=lsmr_tol,
            trajectory_mode=trajectory_mode))
    offsets = config.get('nail_offsets_distal3_mm')
    args = argparse.Namespace(recording_inputs=recording, start=recording.start, end=recording.end,
                              retarget_method=method, arm_rate=workflow.ARM_RATE,
                              hand_rate=workflow.HAND_RATE,
                              skeleton_solver_settings=config.get('skeleton_solver_settings') if method == 'skeleton' else None,
                              nail_offsets_mm=None if offsets is None else np.array([
                                  offsets[f] for f in workflow.replay.FINGERS]))
    action = workflow.build_action(model, old['target'], old['qpos'][0], args, first_frame_warmup=8)
    return save_replan(model, action, old, config, recording, output, source_plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path, help='旧计划 .npz 或失败输入 .planning_failure.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--retarget-method', choices=('skeleton', 'legacy'), default='skeleton')
    parser.add_argument('--skeleton-initialization', choices=('continuous', 'bounded_rescue'), default='continuous')
    parser.add_argument('--skeleton-knot-interval', type=float, default=.05)
    parser.add_argument('--skeleton-lsmr-tol', type=float, default=1e-6)
    parser.add_argument('--skeleton-trajectory-mode',choices=('global','sequential'),default='global')
    parser.add_argument('--max-recorded-slowdown',type=float)
    parser.add_argument('--max-total-slowdown',type=float)
    args = parser.parse_args(argv)
    output = args.output or args.plan.with_name(
        f'rm65_gaia_{datetime.now():%Y%m%dT%H%M%S_%f}_{args.retarget_method}.npz')
    try:
        replan(args.plan, output, args.retarget_method, args.skeleton_initialization,
               args.skeleton_knot_interval, args.skeleton_lsmr_tol,args.skeleton_trajectory_mode,
               args.max_recorded_slowdown,args.max_total_slowdown)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
