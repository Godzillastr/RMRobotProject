"""用实时 Rigid1 规划、预览并分步执行 RM65-B 和 GaiaHand20 的录制动作。"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
import hashlib
import json
import signal
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

from replay_rm65_gaia_live_target import MAX_THUMB_ERROR_MM, build_action, target_in_base
from replay_recording import load_recording, resolve_recording
import replay_rm65_gaia_demo as replay
from view_rm65_mocap_live import (CAPTURE_PYTHON, UNIT_TO_M, DeviceReader, fresh_payload,
                                  latest_calibration, load_calibration)

sys.path.insert(0, str(replay.ROOT))
from modules.hand import GaiaHand, HandError
from modules.robot_arm import RealManRobotArm
from modules.robot_arm.realman import RM65Kinematics


ARM_NAMES = tuple(f'joint{i}' for i in range(1, 7))
DEFAULT_PLAN_DIR = replay.ROOT / 'workflow/output/rm65_gaia/hardware_replay/runs'
DEFAULT_HAND_PORT = '/dev/serial/by-id/usb-ElmueSoft__netcult.ch_elmue__CANable_2.5_Slcan_2055337651435015-if00'
START_TOLERANCE = .01  # rad per joint
START_MOVE_VELOCITY = 10  # controller MoveJ speed percentage
START_SETTLE_TIMEOUT = 3.
ARM_PERIOD = .005
HAND_STRIDE = 20
SERVO_TIMING_SEGMENTS = (
    ('唤醒延迟', 'scheduled', 'wake'),
    ('检查机械手任务', 'wake', 'hand_check_end'),
    ('RM65 关节反馈', 'hand_check_end', 'arm_feedback_end'),
    ('Servo 目标校验', 'servo_begin', 'first_check'),
    ('发前状态校验', 'first_check', 'ready_end'),
    ('发送参数转换', 'send_mark', 'sdk_start'),
    ('SDK 发送', 'sdk_start', 'sdk_end'),
    ('提交机械手任务', 'sdk_end', 'cycle_end'),
)
# Recorded trajectory limits: (joint velocity rad/s, acceleration rad/s²).
ARM_RATE = (.6, 8)
HAND_RATE = (1.0, 12.0)
# Approach and initial hand closing keep their own slower limits.
PREPARATION_ARM_RATE = (.25, .8)
PREPARATION_HAND_RATE = (.45, 2.)
HAND_START_LIMIT_TOLERANCE = np.deg2rad(.05)
HAND_HOME_WAIT = 10.
HAND_HOME_SETTLE_TIMEOUT = 10.
HAND_SOFTWARE_ZERO_TIMEOUT = 10.
HAND_ZERO_TOLERANCE = np.deg2rad(2.)
HAND_PROBE_STEP_DEG = 5.
HAND_PROBE_STEP = np.deg2rad(HAND_PROBE_STEP_DEG)
HAND_PROBE_TOLERANCE = np.deg2rad(1.)
HAND_PROBE_READBACK_TOLERANCE = np.deg2rad(.2)
HAND_PROBE_TARGET_TIMEOUT = 2.
TARGET_MAX_AGE = .25
TARGET_TRANSLATION = .005
TARGET_ANGLE = np.deg2rad(3.)
HAND_CLOSE_STAGE = 'Hand close'
HAND_CLOSE_TRACKING_TOLERANCE = np.deg2rad(5.)
RECORDED_STAGE = 'Recorded trajectory'
PREVIEW_FIELDS = ('object_pos', 'object_rot', 'marker_pos')


def check_limits(q, limits, label, *, joint_names=None):
    if q.ndim != 2 or q.shape[1] != len(limits):
        raise ValueError(f'{label}轨迹的关节矩阵形状无效。')
    invalid = ~np.isfinite(q) | (q < limits[:, 0]) | (q > limits[:, 1])
    if invalid.any():
        frame, column = np.unravel_index(invalid.argmax(), invalid.shape)
        name = joint_names[column] if joint_names is not None else f'第 {column + 1} 轴'
        lo, hi = np.rad2deg(limits[column])
        raise ValueError(f'{label}轨迹第 {frame + 1} 帧 {name}：角度 {np.rad2deg(q[frame, column]):.4f}°，'
                         f'限位 [{lo:.4f}°, {hi:.4f}°]。')


def assert_same_target(reference, current):
    if current is None:
        raise ValueError('Rigid1 跟踪数据已中断或过期。')
    distance = np.linalg.norm(reference[:3, 3] - current[:3, 3])
    angle = Rotation.from_matrix(reference[:3, :3].T @ current[:3, :3]).magnitude()
    if distance > TARGET_TRANSLATION or angle > TARGET_ANGLE:
        raise ValueError(f'Rigid1 已偏离规划位姿 {distance*1000:.1f} mm / {np.rad2deg(angle):.1f}°，请重新规划。')


def source_clock(t):
    # The clip boundaries can land microseconds from a recorded frame.
    # Preserve the configurations, with at least a nominal 100 Hz step between them.
    return np.r_[0., np.cumsum(np.maximum(np.diff(t), .01))]


def spline_peaks(curve):
    # PCHIP 二阶导数在每段内为线性，速度极值还可能出现在二阶导数的零点。
    a, b, c, _ = curve.c
    dt = np.diff(curve.x)[:, None]
    probe = np.clip(np.divide(-b, 3*a, out=np.zeros_like(b), where=a != 0), 0, dt)
    vmax = np.max(np.abs([c, (3*a*dt+2*b)*dt+c, (3*a*probe+2*b)*probe+c]), axis=0)
    amax = np.max(np.abs([2*b, 6*a*dt+2*b]), axis=0)
    return vmax, amax


def retime(t, q, arm, hand, minimum_scale, *, settle=.8, preparation=False, fixed_hold=False):
    arm_rate = PREPARATION_ARM_RATE if preparation else ARM_RATE
    hand_rate = PREPARATION_HAND_RATE if preparation else HAND_RATE
    # Repeat both endpoints so adjoining segments and the final hold meet at rest.
    t = np.r_[-t[1], t, t[-1] + (t[-1]-t[-2])]
    q = np.vstack((q[0], q, q[-1]))
    curve = PchipInterpolator(t, q, axis=0)
    interval_vmax, interval_amax = spline_peaks(curve)
    vmax = interval_vmax.max(axis=0)
    amax = interval_amax.max(axis=0)
    scale = max(minimum_scale, 1.02*max(
        vmax[arm].max()/arm_rate[0], np.sqrt(amax[arm].max()/arm_rate[1]),
        vmax[hand].max()/hand_rate[0], np.sqrt(amax[hand].max()/hand_rate[1])))
    if fixed_hold:
        # t[-1] is only the duplicated endpoint needed for zero PCHIP slope.
        # Align the boundary by stretching motion, not the requested hold.
        end = t[-2]
        hold_frames = int(np.ceil(settle / ARM_PERIOD))
        frames = int(np.ceil((scale * end / ARM_PERIOD + hold_frames) / HAND_STRIDE)) * HAND_STRIDE
        scale = (frames - hold_frames) * ARM_PERIOD / end
    else:
        duration = scale*t[-1] + settle
        frames = int(np.ceil(duration/(ARM_PERIOD*HAND_STRIDE))) * HAND_STRIDE
    actual_t = np.arange(frames+1) * ARM_PERIOD
    actual_q = curve(np.minimum(actual_t/scale, t[-1]))
    if fixed_hold:
        actual_q[frames - hold_frames:] = q[-1]
    np.clip(actual_q, q.min(axis=0), q.max(axis=0), out=actual_q)
    return actual_t, actual_q, scale


def retime_recorded(t, q, arm, minimum_scale):
    # The assembled model has six arm joints and hand joints (including the
    # four dependent joints). Refit in the new clock for continuous velocity.
    velocity_limit = np.full(q.shape[1], HAND_RATE[0])
    acceleration_limit = np.full(q.shape[1], HAND_RATE[1])
    velocity_limit[arm], acceleration_limit[arm] = ARM_RATE
    padded_q = np.vstack((q[0], q, q[-1]))
    margin = 1.02
    speed_time = np.max(np.abs(np.diff(q, axis=0)) / velocity_limit, axis=1)
    steps = np.maximum(minimum_scale*np.diff(t), margin*speed_time)

    def fit(intervals):
        knots = np.r_[0., np.cumsum(intervals)]
        curve = PchipInterpolator(np.r_[-intervals[0], knots, knots[-1]+intervals[-1]], padded_q)
        v, a = spline_peaks(curve)
        ratios = np.maximum(np.max(v / velocity_limit, axis=1),
                            np.sqrt(np.max(a / acceleration_limit, axis=1)))
        return knots, curve, ratios

    # Keep a feasible uniform clock from the original path. Local PCHIP slope
    # changes can move a violation to adjacent intervals; never globally stretch
    # an already enlarged clock without comparing it with feasible alternatives.
    best = minimum_scale * np.diff(t)
    _, _, ratios = fit(best)
    best *= max(1., margin * ratios.max())
    for _ in range(128):
        knots, curve, ratios = fit(steps)
        stretch = max(1., margin * ratios.max())
        if steps.sum() * stretch < best.sum():
            best = steps * stretch
        if margin*ratios.max() <= 1.:
            break
        if steps.sum() >= best.sum():
            break
        steps *= np.maximum(1., margin*ratios[1:-1])
    knots, curve, ratios = fit(best)
    if not np.isfinite(ratios).all() or ratios.max() > 1.:
        raise ValueError('同步段插值的关节速度或加速度超限。')

    frames = int(np.ceil((knots[-1]+.8)/(ARM_PERIOD*HAND_STRIDE))) * HAND_STRIDE
    actual_t = np.arange(frames+1) * ARM_PERIOD
    actual_q = curve(np.minimum(actual_t, knots[-1]))
    np.clip(actual_q, q.min(axis=0), q.max(axis=0), out=actual_q)
    return actual_t, actual_q, knots


def smooth_recorded_positions(q, window):
    if window == 0:
        return q
    if window > len(q):
        raise ValueError('同步段帧数少于滤波窗口，请缩小窗口。')
    result = q.copy()
    # Preserve both endpoints and the original position envelope. Dependent
    # joints share the same original values, so filtering maintains coupling.
    filtered = savgol_filter(q, window, 2, axis=0)[1:-1]
    result[1:-1] = np.clip(filtered, q.min(axis=0), q.max(axis=0))
    return result


def report_recorded_fit(model, manifest, q, tip_target, bone_targets=None, *,
                        enforce_mocap_tip_limits=True):
    data = mujoco.MjData(model)
    distal = [model.body(f'right_{finger}_link_4').id for finger in replay.FINGERS]
    offsets = np.array([manifest['tip_offsets_m'][finger] for finger in replay.FINGERS])
    tips = np.empty_like(tip_target)
    bone_error = None
    if bone_targets is not None:
        bone_ids = [model.body(f'right_{finger}_link_{i}').id
                    for finger in replay.FINGERS for i in (2, 3, 4)]
        bone_error = np.empty((len(q), 15))
    for index, (tip, pose) in enumerate(zip(tips, q)):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        tip[:] = data.xpos[distal] + np.einsum(
            'fij,fj->fi', data.xmat[distal].reshape(-1, 3, 3), offsets)
        if bone_error is not None:
            actual = data.xmat[bone_ids].reshape(-1, 3, 3)
            bone_error[index] = np.degrees(Rotation.from_matrix(
                bone_targets[index].transpose(0, 2, 1) @ actual).magnitude())
    tip_error = np.linalg.norm(tips-tip_target, axis=2)*1000
    target_distances = np.linalg.norm(tip_target[:, 1:]-tip_target[:, :1], axis=2)
    distances = np.linalg.norm(tips[:, 1:]-tips[:, :1], axis=2)
    pinch_error = np.linalg.norm((tips[:, 1:]-tips[:, :1])
                                 - (tip_target[:, 1:]-tip_target[:, :1]), axis=2) * 1000
    tip_peak = tip_error.max(axis=0)
    pinch_peak = np.max(np.abs(distances-target_distances), axis=0)*1000
    print('重定时后逐指最大误差 (mm)，拇指到小指', np.round(tip_peak, 2).tolist(), flush=True)
    print('重定时后捏合间距最大误差 (mm)，食指到小指', np.round(pinch_peak, 2).tolist(), flush=True)
    print('重定时后捏合向量最大误差 (mm)，食指到小指', np.round(pinch_error.max(axis=0), 2).tolist(), flush=True)
    if not np.isfinite(tip_peak).all():
        raise ValueError('重定时后指尖位置误差含非有限值。')
    if enforce_mocap_tip_limits:
        if tip_peak[0] > MAX_THUMB_ERROR_MM:
            raise ValueError(f'重定时后拇指最大位置误差 {tip_peak[0]:.1f} mm，限值 {MAX_THUMB_ERROR_MM:g} mm。')
        if bone_error is not None and np.max(tip_peak) > 25.:
            raise ValueError(f'骨骼计划逐指位置误差 {np.max(tip_peak):.1f} mm 超过 25 mm 验收限值。')
        if bone_error is not None and np.max(pinch_error) > 15.:
            raise ValueError(f'骨骼计划捏合向量误差 {np.max(pinch_error):.1f} mm 超过 15 mm 验收限值。')
    return dict(tip_pos=tips, tip_error_mm=tip_error,
                pinch_error_mm=pinch_error, pinch_gap_error_mm=np.abs(distances-target_distances)*1000,
                bone_error_deg=bone_error)


def sequence_preparation(action, arm_columns):
    """Separate the saved approach waveforms while preserving the recorded movement."""
    stage = action['stage']
    if np.any(stage == HAND_CLOSE_STAGE):
        return action
    t, q = action['time_s'], action['qpos']
    if (stage.shape != t.shape or q.ndim != 2 or len(q) != len(t)
            or not np.array_equal(t, np.arange(len(t)) * ARM_PERIOD)):
        raise ValueError('计划文件的准备段时钟或关节矩阵无效。')
    starts = np.flatnonzero(stage == RECORDED_STAGE)
    if not starts.size or starts[0] == 0:
        raise ValueError('计划文件缺少准备段或录制段。')
    first_recorded = int(starts[0])
    recorded = ((first_recorded + HAND_STRIDE - 1) // HAND_STRIDE) * HAND_STRIDE
    if recorded >= len(q) - HAND_STRIDE:
        raise ValueError('计划文件的录制段过短。')

    fingers = np.ones(q.shape[1], dtype=bool)
    fingers[arm_columns] = False
    approach = q[:recorded].copy()
    hand_changed = np.flatnonzero(np.any(approach[:, fingers] != q[0, fingers], axis=1))
    close_from = ((int(hand_changed[0]) - 1) // HAND_STRIDE * HAND_STRIDE
                  if hand_changed.size else recorded - HAND_STRIDE)
    closing = approach[close_from:].copy()
    approach[:, fingers] = q[0, fingers]
    closing[:, arm_columns] = q[recorded, arm_columns]

    indices = np.r_[np.arange(recorded), np.arange(close_from, recorded), np.arange(recorded, len(q))]
    prefix_stage = np.where(stage[:recorded] == RECORDED_STAGE, stage[first_recorded - 1], stage[:recorded])
    fields = (*PREVIEW_FIELDS, *(k for k in (
        'mocap_tip_pos', 'corrected_tip_pos', 'tip_target_pos', 'tip_pos', 'tip_error_mm',
        'pinch_error_mm', 'pinch_gap_error_mm', 'bone_target_rot', 'bone_error_deg',
        'source_recording_time_s') if k in action))
    return dict(action, **{key: action[key][indices] for key in fields},
                time_s=np.arange(len(indices)) * ARM_PERIOD,
                qpos=np.concatenate((approach, closing, q[recorded:])),
                stage=np.r_[prefix_stage, np.repeat(HAND_CLOSE_STAGE, len(closing)), stage[recorded:]])


def addresses(model, names):
    return model.jnt_qposadr[replay.joint_info(model, names)]


def normalize_hand_start(model, hand_names, measured, sdk_limits, *,
                         tolerance=HAND_START_LIMIT_TOLERANCE):
    sdk_limits = np.asarray(sdk_limits, dtype=float)
    limits = model.jnt_range[replay.joint_info(model, hand_names)].copy()
    for finger in replay.FINGERS[1:]:
        column = hand_names.index(f'right_{finger}_joint_3')
        follower = model.jnt_range[model.joint(f'right_{finger}_joint_4').id]
        limits[column, 0] = max(limits[column, 0], follower[0])
        limits[column, 1] = min(limits[column, 1], follower[1])
    limits[:, 0] = np.maximum(limits[:, 0], sdk_limits[:, 0])
    limits[:, 1] = np.minimum(limits[:, 1], sdk_limits[:, 1])
    if np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError('GaiaHand 的 SDK 限位与模型限位没有共同区间。')
    return normalize_hand_readback(hand_names, measured, limits, label='规划起点',
                                   tolerance=tolerance)


def normalize_hand_readback(hand_names, measured, limits, *, label, tolerance):
    measured = np.asarray(measured, dtype=float)
    if measured.shape != (len(hand_names),) or not np.isfinite(measured).all():
        raise ValueError('GaiaHand 实测起点缺少完整有效的关节角。')
    start = np.clip(measured, limits[:, 0], limits[:, 1])
    excessive = np.flatnonzero(np.abs(measured - start) > tolerance)
    if excessive.size:
        column = excessive[0]
        lo, hi = np.rad2deg(limits[column])
        raise ValueError(f'GaiaHand 实测起点 {hand_names[column]} 为 {np.rad2deg(measured[column]):.4f}°，'
                         f'超出限位 [{lo:.4f}°, {hi:.4f}°]，偏差大于 {np.rad2deg(tolerance):g}°。')
    changed = np.flatnonzero(start != measured)
    if changed.size:
        print(f'GaiaHand {label}修正到限位：' + '、'.join(
            f'{hand_names[i]} {np.rad2deg(measured[i]):.4f}° → {np.rad2deg(start[i]):.4f}°'
            for i in changed), flush=True)
    return start


def start_qpos(model, hand_names, arm, hand):
    qpos = model.qpos0.copy()
    qpos[addresses(model, ARM_NAMES)] = arm
    qpos[addresses(model, hand_names)] = hand
    for finger in replay.FINGERS[1:]:
        driver, follower = addresses(model, [f'right_{finger}_joint_{i}' for i in (3, 4)])
        qpos[follower] = qpos[driver]
    return qpos


def load_model():
    return mujoco.MjModel.from_xml_path(str(replay.MODEL))


def check_trajectory(t, q, model, hand_names, hand_limits):
    arm = addresses(model, ARM_NAMES)
    hand = addresses(model, hand_names)
    if (t.ndim != 1 or len(t) <= HAND_STRIDE or (len(t)-1) % HAND_STRIDE
            or q.shape != (len(t), model.nq)
            or not np.array_equal(t, np.arange(len(t))*ARM_PERIOD)):
        raise ValueError('计划文件的时钟或关节矩阵无效。')
    model_names = [model.joint(i).name for i in range(model.njnt)]
    check_limits(q, model.jnt_range, '模型', joint_names=model_names)
    check_limits(q[:, arm], RM65Kinematics('RM65-B').joint_limits, 'RM65-B', joint_names=ARM_NAMES)
    check_limits(q[:, hand], np.asarray(hand_limits), 'GaiaHand', joint_names=hand_names)
    for columns, stride, rates in ((arm, 1, ARM_RATE), (hand, HAND_STRIDE, HAND_RATE)):
        dt = ARM_PERIOD*stride
        velocity = np.diff(q[::stride, columns], axis=0)/dt
        if (np.max(np.abs(velocity)) > rates[0] + 1e-8
                or np.max(np.abs(np.diff(velocity, axis=0))) / dt > rates[1] + 1e-8):
            raise ValueError('计划文件的关节指令速度或加速度超限。')
    return arm, hand


def mocap_reader(stack, config):
    return stack.enter_context(DeviceReader(str(CAPTURE_PYTHON), 'mocap-scene', [
        '--mocap-host', config['mocap_host'], '--mocap-port', str(config['mocap_port'])]))


def read_target(reader, config, calibration, wait=0.):
    stop = time.monotonic() + wait
    rigid_name = config.get('rigid_name', 'Rigid1')
    while True:
        frame = fresh_payload(reader.latest, time.monotonic(), TARGET_MAX_AGE)
        try:
            if frame is None:
                raise ValueError(f'未收到新鲜的 {rigid_name} 数据。动捕状态 {reader.status(time.monotonic())}')
            return target_in_base(frame, calibration, UNIT_TO_M[config['unit']], rigid_name, None)
        except ValueError:
            if time.monotonic() >= stop:
                raise
            time.sleep(.02)


def connect_arm(stack, config, *, read_only):
    arm = RealManRobotArm(config['robot_host'], port=config['robot_port'], model='RM65-B',
                          tool_name=config['tool'], work_frame_name='Base', read_only=read_only)
    stack.callback(arm.disconnect)
    arm.connect()
    return arm


def connect_hand(stack, port, *, state_timeout=.3):
    hand = GaiaHand(port, side='right', state_timeout=state_timeout)
    stack.callback(hand.disconnect)
    hand.connect()
    return hand


def devices(stack, config, *, read_only):
    arm = connect_arm(stack, config, read_only=read_only)
    hand = connect_hand(stack, config['hand_port'])
    return arm, hand


def check_error(actual, planned, tolerance, message):
    actual = np.asarray(actual)
    if (actual.shape != planned.shape or not np.isfinite(actual).all() or not np.isfinite(planned).all()
            or np.max(np.abs(actual-planned)) > tolerance):
        raise ValueError(message)


def check_start(actual, planned, tolerance, device):
    check_error(actual, planned, tolerance, f'{device} 当前关节角与规划起点已偏离，请重新采集并预览。')


def arm_settings(args):
    return dict(robot_host=args.robot_host, robot_port=args.robot_port, tool=args.tool)


def load_start_pose(path, settings):
    record = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(record, dict) or record.get('model') != 'RM65-B'
            or record.get('robot') != settings or record.get('unit') != 'rad'):
        raise ValueError('起点文件与当前机械臂、工具配置或关节单位不匹配。')
    q = np.asarray(record.get('joint_rad'), dtype=float)
    RM65Kinematics('RM65-B').forward(q)
    return q


def require_idle(arm):
    if not arm.is_idle():
        raise ValueError('机械臂控制器已有活动轨迹，请先停止当前运动。')


def stationary_joint(arm):
    require_idle(arm)
    before = np.asarray(arm.get_joint())
    time.sleep(.1)
    after = np.asarray(arm.get_joint())
    require_idle(arm)
    check_error(after, before, .002, '机械臂关节仍在变化，请等机械臂停稳。')
    return after


def wait_for_arm_at_start(arm, target):
    deadline = time.monotonic() + START_SETTLE_TIMEOUT
    reference = None
    idle = False
    max_error = None
    while time.monotonic() < deadline:
        idle = arm.is_idle()
        actual = np.asarray(arm.get_joint())
        max_error = np.max(np.abs(actual-target))
        now = time.monotonic()
        if now >= deadline:
            break
        if not idle or max_error > START_TOLERANCE:
            reference = None
        elif reference is None or np.max(np.abs(actual-reference)) > .002:
            reference, stable_since = actual, now
        elif now - stable_since >= .1:
            return actual
        time.sleep(min(.05, deadline-now))

    if max_error is None:
        reason = '未取得关节反馈'
    elif not idle:
        reason = f'控制器仍报告活动轨迹，六轴最大到位误差 {np.rad2deg(max_error):.3f}°'
    elif max_error > START_TOLERANCE:
        reason = f'六轴最大到位误差 {np.rad2deg(max_error):.3f}° 超过 0.57°'
    else:
        reason = '关节反馈未连续停稳'
    raise TimeoutError(f'机械臂回位后 {START_SETTLE_TIMEOUT:g} s 内未确认停稳到位：{reason}。')


def check_fixed_start(actual, target):
    actual = np.asarray(actual)
    if (actual.shape != target.shape or not np.isfinite(actual).all()
            or not np.isfinite(target).all()):
        raise ValueError('机械臂关节反馈或固定起点数据无效。')
    offsets = actual - target
    axis = int(np.argmax(np.abs(offsets)))
    if abs(offsets[axis]) > START_TOLERANCE:
        raise ValueError(f'机械臂未停在固定起点。J{axis + 1} 实测 {np.rad2deg(actual[axis]):.3f}°，'
                         f'起点 {np.rad2deg(target[axis]):.3f}°，偏差 {np.rad2deg(offsets[axis]):+.3f}°，'
                         '每轴容差 0.57°。请先执行回固定起点。')


def save_start(args):
    if args.start_pose.exists():
        raise FileExistsError(f'起点文件已存在 {args.start_pose}。另存新起点时请使用新文件名。')
    settings = arm_settings(args)
    with ExitStack() as stack:
        arm = connect_arm(stack, settings, read_only=True)
        q = stationary_joint(arm)
        RM65Kinematics('RM65-B').forward(q)
    record = dict(model='RM65-B', robot=settings, unit='rad', joint_rad=q.tolist())
    args.start_pose.parent.mkdir(parents=True, exist_ok=True)
    with args.start_pose.open('x', encoding='utf-8') as output:
        json.dump(record, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write('\n')
    print(f'固定起点已保存 {args.start_pose}', flush=True)
    print('六轴关节角 (°)', np.round(np.rad2deg(q), 3).tolist(), flush=True)


def initialize(args):
    settings = arm_settings(args)
    target = load_start_pose(args.start_pose, settings)
    print('固定起点六轴关节角 (°)', np.round(np.rad2deg(target), 3).tolist(), flush=True)
    with ExitStack() as stack:
        arm = connect_arm(stack, settings, read_only=False)
        require_idle(arm)
        current = np.asarray(arm.get_joint())
        if np.max(np.abs(current-target)) > START_TOLERANCE:
            if not arm.is_enabled():
                raise ValueError('请先在控制器上使能 RM65 六轴。')
            require_idle(arm)
            print(f'开始 MoveJ 回固定起点，控制器速度 {START_MOVE_VELOCITY}%。', flush=True)
            arm.move_joint(target, move_velocity=START_MOVE_VELOCITY)
            print('MoveJ 已返回，等待控制器空闲和关节停稳。', flush=True)
            try:
                actual = wait_for_arm_at_start(arm, target)
            except BaseException as error:
                try:
                    arm.stop()
                except Exception as stop_error:
                    error.add_note(f'回位失败后未能确认机械臂停止：{stop_error}')
                else:
                    error.add_note('回位未获确认，已请求机械臂停止并核验停稳。')
                raise
        else:
            actual = stationary_joint(arm)
        check_fixed_start(actual, target)
    print('机械臂已停在固定起点，六轴最大误差 (°)',
          round(float(np.rad2deg(np.max(np.abs(actual-target)))), 3), flush=True)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def print_base_pose(name, pose):
    print(f'{name} 原点在基座坐标系 (mm)', np.round(pose[:3, 3]*1000, 2), flush=True)
    rpy = Rotation.from_matrix(pose[:3, :3]).as_euler('xyz', degrees=True)
    print(f'{name} 朝向在基座坐标系 RPY (deg, xyz)', np.round(rpy, 2), flush=True)


def check_plan_duration(action, source_duration, *, max_recorded_slowdown=None, max_total_slowdown=None):
    """Reject an overlong plan, including terminal holds, without speeding it up."""
    if not np.isfinite(source_duration) or source_duration <= 0:
        raise ValueError('示教原时长必须为有限正数。')
    times=np.asarray(action['time_s'])
    recorded=np.flatnonzero(action['stage'] == RECORDED_STAGE)
    if not len(recorded):
        raise ValueError('计划缺少录制段。')
    for label, duration, factor in (
            ('录制段', float(times[-1]-times[recorded[0]]), max_recorded_slowdown),
            ('总时长', float(times[-1]-times[0]), max_total_slowdown)):
        if factor is None:
            continue
        if not np.isfinite(factor) or factor < 1:
            raise ValueError(f'{label}最大时长倍率必须为至少 1 的有限数。')
        if duration > factor*source_duration+1e-9:
            raise ValueError(f'{label} {duration:.2f} s（示教的 {duration/source_duration:.2f} 倍）'
                             f'超过 {factor:g} 倍上限 {factor*source_duration:.2f} s；'
                             '需调整空间轨迹，不能靠超限加速压缩时间。')


def retime_action(model, action, config, manifest, hand_limits, *, target, calibration):
    """Time and validate an already solved action without reading any devices."""
    hand_names = tuple(manifest['control_names'])
    method = config.get('retarget_method', 'legacy')
    smooth_window = 0 if method == 'skeleton' else config.get('recorded_smooth_window')
    config = dict(config, arm_rate_rad_s_rad_s2=list(ARM_RATE), hand_rate_rad_s_rad_s2=list(HAND_RATE),
                  recorded_retiming_method=('uniform_pchip' if smooth_window is None else
                                            'local_pchip_best_feasible_128'))
    offsets = config.get('nail_offsets_distal3_mm')
    nail_offsets = None if offsets is None else np.array([offsets[f] for f in replay.FINGERS])
    source_t = source_clock(action['time_s'])
    split = np.flatnonzero(action['stage'] == RECORDED_STAGE)[0]
    arm_columns = addresses(model, ARM_NAMES)
    hand_columns = addresses(model, hand_names)
    # The approach is already stationary at the first recorded pose.
    # Time it separately so fast finger changes do not delay the approach.
    approach_t, approach_q, approach_scale = retime(
        source_t[:split+1], action['qpos'][:split+1], arm_columns, hand_columns,
        config.get('preparation_slowdown', 3.), settle=0., preparation=True)
    grasp_source_t = source_t[split:]-source_t[split]
    original_source_t = action['time_s'][split:] - action['time_s'][split]
    grasp_positions = action['qpos'][split:]
    if smooth_window is None:
        grasp_t, grasp_q, grasp_scale = retime(
            grasp_source_t, grasp_positions, arm_columns, hand_columns, config.get('recorded_slowdown', 1.))
        grasp_source_samples = grasp_t/grasp_scale
    else:
        if not action['hand_valid'][split:].all():
            raise ValueError('同步段包含无效手部关键点。')
        grasp_positions = smooth_recorded_positions(grasp_positions, smooth_window)
        grasp_t, grasp_q, grasp_knots = retime_recorded(
            grasp_source_t, grasp_positions, arm_columns, config.get('recorded_slowdown', 1.))
        grasp_source_samples = np.interp(grasp_t, grasp_knots, grasp_source_t)
        reference = PchipInterpolator(original_source_t, action['tip_target_pos'][split:])
        query = np.interp(grasp_source_samples, grasp_source_t, original_source_t)
        bone_reference = None
        if method == 'skeleton':
            bone_reference = np.stack([
                Slerp(original_source_t, Rotation.from_matrix(action['bone_target_rot'][split:, i]))(query).as_matrix()
                for i in range(15)], axis=1)
        metrics = report_recorded_fit(
            model, manifest, grasp_q, reference(query), bone_reference,
            enforce_mocap_tip_limits=(config.get('tactile_mode', 'none') == 'none'))
    q = np.concatenate((approach_q, grasp_q[1:]))
    t = np.arange(len(q))*ARM_PERIOD
    check_trajectory(t, q, model, hand_names, hand_limits)

    source_samples = np.r_[np.minimum(approach_t/approach_scale, source_t[split]),
                           source_t[split]+grasp_source_samples[1:]]
    index = np.maximum(0, np.searchsorted(source_t, source_samples, side='right')-1)
    approach_frames = len(approach_t) - 1
    index[:approach_frames] = np.minimum(index[:approach_frames], split - 1)
    index[approach_frames:] = np.maximum(index[approach_frames:], split)
    output = {key: action[key][index] for key in (*PREVIEW_FIELDS, 'stage')}
    output['mocap_tip_pos'] = action['tip_target_pos'][index].astype(np.float32)
    if nail_offsets is not None and np.any(nail_offsets):
        output['corrected_tip_pos'] = output['mocap_tip_pos']
        output['mocap_tip_pos'] = action['reference_hand_pos'][index[:, None], replay.TIP_LANDMARKS].astype(np.float32)
    if method == 'skeleton':
        def padded(values):
            return np.concatenate((np.full((approach_frames, *values.shape[1:]), np.nan), values))
        output['tip_target_pos'] = padded(reference(query))
        for key in ('tip_pos', 'tip_error_mm', 'pinch_error_mm', 'pinch_gap_error_mm', 'bone_error_deg'):
            output[key] = padded(metrics[key])
        output['bone_target_rot'] = padded(bone_reference)
        output['source_recording_time_s'] = np.r_[np.full(approach_frames, np.nan),
            float(action['recording_start_s']) + query]
        output['bone_offsets'] = action['bone_offsets']
        output['bone_calibration_source_index'] = action['bone_calibration_source_index']
        output['initializer_diagnostics'] = action.get('initializer_diagnostics', np.array('[]'))
        # Use continuous source targets in the preview, including compensation.
        display = PchipInterpolator(original_source_t,
            action['reference_hand_pos'][split:][:, replay.TIP_LANDMARKS])(query)
        output['mocap_tip_pos'] = padded(display)
        if nail_offsets is not None and np.any(nail_offsets):
            output['corrected_tip_pos'] = output['tip_target_pos']
        config = dict(config, bone_calibration='first_ako_pose_estimate',
                      skeleton_solver_settings=json.loads(action['skeleton_solver_settings'].item()),
                      bone_calibration_source_index=int(action['bone_calibration_source_index']),
                      retimed_motion_duration_s=float(grasp_knots[-1]),
                      terminal_hold_s=float(grasp_t[-1] - grasp_knots[-1]))
        config['initializer_budget_exhausted_frames'] = [
            row['frame'] for row in json.loads(output['initializer_diagnostics'].item())
            if row.get('initial_budget_exhausted', row.get('budget_exhausted', False))]
        config['initializer_rescue_frames'] = [
            row['frame'] for row in json.loads(output['initializer_diagnostics'].item()) if row.get('rescued')]
        config['initializer_continued_frames'] = [
            row['frame'] for row in json.loads(output['initializer_diagnostics'].item()) if row.get('continued')]
    output.update(time_s=t, qpos=q, target=target, calibration=calibration,
                  joint_names=action['joint_names'], config=json.dumps(config))
    output = sequence_preparation(output, arm_columns)
    check_trajectory(output['time_s'], output['qpos'], model, hand_names, hand_limits)
    recording=config.get('recording')
    source_duration=(float(recording['end_s']-recording['start_s']) if recording is not None else
                     float(action['time_s'][-1]-action['time_s'][split]))
    check_plan_duration(output, source_duration,
                        max_recorded_slowdown=config.get('max_recorded_slowdown'),
                        max_total_slowdown=config.get('max_total_slowdown'))
    return output, dict(approach_s=float(approach_t[-1]), recorded_s=float(grasp_t[-1]))


def build_action_with_diagnostics(model, target, qpos, args, config, calibration, hand_limits,
                                  *, first_frame_warmup=0):
    """Keep the captured scene on solver failure; a diagnostic is never a plan."""
    return _planning_diagnostics(
        lambda: build_action(model, target, qpos, args, first_frame_warmup=first_frame_warmup),
        model, target, qpos, args, config, calibration, hand_limits)


def retime_action_with_diagnostics(model, action, config, manifest, hand_limits, *,
                                   target, calibration, initial_qpos, args):
    """Preserve the same scene when dense validation rejects the solved action."""
    return _planning_diagnostics(
        lambda: retime_action(model, action, config, manifest, hand_limits,
                             target=target, calibration=calibration),
        model, target, initial_qpos, args, config, calibration, hand_limits)


def _planning_diagnostics(operation, model, target, qpos, args, config, calibration, hand_limits):
    try:
        return operation()
    except ValueError as error:
        path = Path(args.file).with_suffix('.planning_failure.json')
        captured_config = dict(config)
        if captured_config.get('retarget_method') == 'skeleton':
            from dataclasses import asdict
            from rm65_gaia_skeleton_solver import SolverSettings
            captured_config['skeleton_solver_settings'] = (
                getattr(args, 'skeleton_solver_settings', None) or asdict(SolverSettings()))
        payload = dict(schema='rm65_gaia_planning_failure_v1', error=str(error),
                       config=captured_config, target=np.asarray(target).tolist(),
                       calibration=np.asarray(calibration).tolist(),
                       initial_qpos=np.asarray(qpos).tolist(),
                       hand_limits_rad=np.asarray(hand_limits).tolist(),
                       joint_names=[model.joint(i).name for i in range(model.njnt)])
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8') as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write('\n')
        except OSError as save_error:
            print(f'规划诊断快照保存失败：{save_error}', flush=True)
            raise error
        raise ValueError(f'{error}\n离线诊断快照已保存：{path}') from error


def load_planning_failure(path):
    """Read a captured planning input, checking model identity and pose validity."""
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if payload.get('schema') != 'rm65_gaia_planning_failure_v1':
        raise ValueError('文件不是 RM65/Gaia 规划失败输入快照')
    config = payload['config']
    if file_digest(replay.MODEL) != config['model_sha256']:
        raise ValueError('URDF 与规划输入快照不一致')
    model = load_model()
    names = [model.joint(i).name for i in range(model.njnt)]
    if payload['joint_names'] != names:
        raise ValueError('规划输入快照的关节顺序与模型不一致')
    qpos = np.asarray(payload['initial_qpos'], dtype=float)
    if qpos.shape != (model.nq,):
        raise ValueError('规划输入快照的起始关节维度无效')
    check_limits(qpos[None], model.jnt_range, '规划输入快照', joint_names=names)
    scene = dict(qpos=qpos[None], joint_names=np.array(names))
    for key in ('target', 'calibration'):
        pose = np.asarray(payload[key], dtype=float)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-6)):
            raise ValueError(f'规划输入快照的 {key} 不是有效刚体位姿')
        scene[key] = pose
    limits = np.asarray(payload['hand_limits_rad'], dtype=float)
    if limits.shape != (16, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError('规划输入快照的机械手限位无效')
    scene['hand_limits_rad'] = limits
    return model, scene, config


def load_reference_solver_settings(path):
    """Read only solver settings, never the reference's target/start/trajectory."""
    from dataclasses import asdict
    from rm65_gaia_skeleton_solver import SolverSettings

    path = Path(path).expanduser().resolve()
    with np.load(path, allow_pickle=False) as saved:
        config = json.loads(saved['config'].item())
    if not isinstance(config, dict) or config.get('retarget_method') != 'skeleton':
        raise ValueError('参考计划必须使用 skeleton 骨骼求解方法。')
    stored = config.get('skeleton_solver_settings')
    if not isinstance(stored, dict) or not stored:
        raise ValueError('参考计划没有保存有效的 skeleton_solver_settings。')
    defaults = asdict(SolverSettings())
    unknown = set(stored) - set(defaults)
    if unknown:
        raise ValueError(f'参考计划包含不支持的求解参数：{sorted(unknown)}')
    try:
        settings = asdict(SolverSettings(**stored))
    except (TypeError, ValueError) as error:
        raise ValueError(f'参考计划求解参数无效：{error}') from error
    source = dict(path=str(path), sha256=file_digest(path),
                  defaulted_fields=sorted(set(defaults) - set(stored)))
    print(f'骨骼求解参数来源：{path}', flush=True)
    if source['defaulted_fields']:
        print('旧计划未保存的参数使用当前默认值：' + json.dumps(
            {key: settings[key] for key in source['defaulted_fields']}, ensure_ascii=False), flush=True)
    print('生效的骨骼求解参数：' + json.dumps(settings, ensure_ascii=False), flush=True)
    return settings, source


def latest_replay_calibration(output=replay.ROOT / 'workflow/output/calibration'):
    return latest_calibration(output / 'four_ball_base', output / 'base_heading')


def replay_calibration(requested):
    path = (requested or latest_replay_calibration()).resolve()
    transform, record = load_calibration(path)
    unit = record.get('setup', {}).get('input_unit') or record.get('samples', {}).get('P001', {}).get('input_unit', 'mm')
    if unit not in UNIT_TO_M:
        raise ValueError(f'标定中的动捕单位无效 {unit}')
    print(f'实测标定 {path}  |  {record.get("created_utc", "时间未知")}  |  动捕单位 {unit}', flush=True)
    if 'rms_error_mm' in record and 'max_error_mm' in record:
        print(f'拟合 RMS {record["rms_error_mm"]:.3f} mm，最大误差 {record["max_error_mm"]:.3f} mm')
    validation = record.get('independent_validation') or {}
    if validation.get('performed') and validation.get('passed'):
        print('独立验证已通过。')
    else:
        print('注意：标定没有独立验证通过记录。实机回放前请核实标定精度。')
    return path, transform, unit


def check_devices(args):
    """Report independent device checks without homing, enabling or commanding motion."""
    recording = load_recording(args.recording, args.start, args.end)
    print(f'录制 {recording.start:.2f}–{recording.end:.2f} s，目标 {recording.rigid_name}，文件校验通过。')
    load_reference_solver_settings(args.skeleton_reference_plan)
    load_model()
    _, calibration, unit = replay_calibration(args.calibration)
    if args.offline:
        print('仅校验离线输入，未连接设备。')
        return
    failures = []
    try:
        with ExitStack() as stack:
            arm = connect_arm(stack, arm_settings(args), read_only=True)
            joints = stationary_joint(arm)
            enabled = '六轴已使能' if arm.is_enabled() else '六轴未全部使能，执行前需检查'
            print(f'RM65-B 已停稳，{enabled}，关节角 (°) {np.round(np.rad2deg(joints), 2)}')
    except Exception as error:
        failures.append(f'RM65-B  {error}')
    try:
        with ExitStack() as stack:
            hand = connect_hand(stack, args.hand_port, state_timeout=2.)
            states = hand.get_motor_statuses()
            faults = {i: s['error_code'] for i, s in states.items() if s['error_code']}
            if faults or len(states) != 16:
                raise ValueError(f'收到 {len(states)}/16 轴反馈，故障电机及错误码 {faults}')
            ready = sum(s['fsm_state'] == 7 for s in states.values())
            print(f'GaiaHand 已连接，16 轴无故障，{ready}/16 轴已使能。')
    except Exception as error:
        failures.append(f'GaiaHand  {error}')
    try:
        config = dict(mocap_host=args.mocap_host, mocap_port=args.mocap_port,
                      rigid_name=recording.rigid_name, unit=unit)
        with ExitStack() as stack:
            target = read_target(mocap_reader(stack, config), config, calibration, wait=5.)
            print_base_pose(f'动捕已跟踪 {recording.rigid_name}', target)
    except Exception as error:
        failures.append(f'动捕  {error}')
    if failures:
        raise RuntimeError('设备检查未通过\n' + '\n'.join(failures))


def plan(args):
    preparation_slowdown = getattr(args, 'preparation_slowdown', 3.)
    if not np.isfinite(preparation_slowdown) or preparation_slowdown < 1:
        raise ValueError('准备段减速倍率必须为至少 1 的有限数。')
    resolve_recording(args)
    args.retarget_method = getattr(args, 'retarget_method', 'skeleton')
    if args.retarget_method not in ('skeleton', 'legacy'):
        raise ValueError('重定向方法须为 skeleton 或 legacy')
    reference_plan = getattr(args, 'skeleton_reference_plan', None)
    if reference_plan is not None and args.retarget_method != 'skeleton':
        raise ValueError('--skeleton-reference-plan 仅用于 skeleton 方法。')
    if args.retarget_method == 'skeleton' and reference_plan is not None:
        args.skeleton_solver_settings, args.skeleton_reference = load_reference_solver_settings(reference_plan)
    elif args.retarget_method == 'skeleton':
        from dataclasses import asdict
        from rm65_gaia_skeleton_solver import SolverSettings
        args.skeleton_solver_settings = asdict(SolverSettings(
            initialization_mode=getattr(args, 'skeleton_initialization', 'continuous'),
            knot_interval_s=getattr(args, 'skeleton_knot_interval', .05),
            lsmr_tol=getattr(args, 'skeleton_lsmr_tol', 1e-6)))
    trajectory_mode=getattr(args,'skeleton_trajectory_mode',None)
    if args.retarget_method == 'skeleton' and trajectory_mode is not None:
        from dataclasses import asdict
        from rm65_gaia_skeleton_solver import SolverSettings
        args.skeleton_solver_settings=asdict(SolverSettings(
            **dict(args.skeleton_solver_settings,trajectory_mode=trajectory_mode)))
        print(f'显式选择轨迹求解模式：{trajectory_mode}',flush=True)
    for name in ('max_recorded_slowdown','max_total_slowdown'):
        value=getattr(args,name,None)
        if value is not None and (not np.isfinite(value) or value < 1):
            raise ValueError(f'{name} 必须为至少 1 的有限数。')
    args.arm_rate, args.hand_rate = ARM_RATE, HAND_RATE
    recording = args.recording_inputs
    nail_offsets = getattr(args, 'nail_offsets_mm', None)
    if nail_offsets is not None and np.any(nail_offsets) and recording is None:
        raise ValueError('五指指甲补偿需要指定录制清单。')
    smooth_window = getattr(args, 'recorded_smooth_window', None)
    if smooth_window is not None:
        if recording is None:
            raise ValueError('同步段局部重定时需要指定录制清单。')
        if smooth_window != 0 and (smooth_window < 3 or smooth_window % 2 == 0):
            raise ValueError('同步段滤波窗口须为 0 或至少为 3 的奇数。')
    settings = arm_settings(args)
    fixed_start = load_start_pose(args.start_pose, settings) if args.start_pose is not None else None
    path, calibration, unit = replay_calibration(args.calibration)
    if (unit not in UNIT_TO_M or not np.isfinite([args.start, args.end, args.slowdown]).all()
            or not 0 <= args.start < args.end or args.slowdown < 1):
        raise ValueError('请检查动捕单位、时间范围及录制段减速倍率（至少 1）。')
    config = dict(**settings, hand_port=args.hand_port, mocap_host=args.mocap_host, mocap_port=args.mocap_port,
                  unit=unit, calibration=str(path), auto_calibration=args.calibration is None,
                  model_sha256=file_digest(replay.MODEL))
    config['preparation_slowdown'] = preparation_slowdown
    config['recorded_slowdown'] = args.slowdown
    config['retarget_method'] = args.retarget_method
    for name in ('max_recorded_slowdown','max_total_slowdown'):
        if getattr(args,name,None) is not None:
            config[name]=getattr(args,name)
    if reference_plan is not None:
        config['skeleton_reference'] = args.skeleton_reference
    config['arm_rate_rad_s_rad_s2'] = list(ARM_RATE)
    config['hand_rate_rad_s_rad_s2'] = list(HAND_RATE)
    if nail_offsets is not None:
        config['nail_offsets_distal3_mm'] = dict(zip(replay.FINGERS, nail_offsets.tolist()))
    if recording is not None:
        config['recording'] = recording.provenance()
        config['rigid_name'] = recording.rigid_name
    if smooth_window is not None or args.retarget_method == 'skeleton':
        config['recorded_smooth_window'] = 0 if args.retarget_method == 'skeleton' else smooth_window
    if fixed_start is not None:
        config['fixed_start_rad'] = fixed_start.tolist()
    model = load_model()
    with ExitStack() as stack:
        arm = connect_arm(stack, config, read_only=not args.show_tcp_pose)
        current_arm = stationary_joint(arm)
        if fixed_start is not None:
            check_fixed_start(current_arm, fixed_start)
        reader = mocap_reader(stack, config)
        hand = connect_hand(stack, config['hand_port'])
        manifest = (recording.hand_manifest if recording is not None
                    else json.loads((replay.HAND/'manifest.json').read_text()))
        if tuple(manifest['control_names']) != hand.joint_names:
            raise ValueError('GaiaHand 的 16 个驱动关节与 AKO 清单不一致。')
        measured_hand = np.asarray(hand.get_joint_positions())
        hand_limits = hand.get_joint_limits()
        hand_start = normalize_hand_start(model, hand.joint_names, measured_hand, hand_limits)
        q0 = start_qpos(model, hand.joint_names, current_arm, hand_start)
        target = read_target(reader, config, calibration, wait=5.)
        print('RM65 起点关节角 (°)', np.round(np.rad2deg(current_arm), 2))
        print('GaiaHand 起点关节角 (°)', np.round(np.rad2deg(measured_hand), 2))
        name = config.get('rigid_name', 'Rigid1')
        world = np.linalg.inv(calibration) @ target
        print(f'{name} 动捕系 XYZ (mm)', np.round(world[:3, 3]*1000, 2),
              'RPY (°)', np.round(Rotation.from_matrix(world[:3, :3]).as_euler('xyz', degrees=True), 2))
        if args.show_tcp_pose:
            tcp = arm.get_pose()
            config['start_tcp_base_m'] = tcp.tolist()
            print_base_pose(f'RM65 末端 TCP ({config["tool"]})', tcp)
            print(f'TCP 到 {name} 原点距离 {np.linalg.norm(tcp[:3, 3]-target[:3, 3])*1000:.2f} mm')
        print_base_pose(name, target)
        if args.retarget_method == 'skeleton':
            print('正在恢复骨骼旋转并求解连续臂手轨迹，初始化模式 '
                  f'{args.skeleton_solver_settings["initialization_mode"]}，样条间隔 '
                  f'{args.skeleton_solver_settings["knot_interval_s"]:.3f} s。', flush=True)
            print(f'轨迹求解模式：{args.skeleton_solver_settings["trajectory_mode"]}',flush=True)
            action = build_action_with_diagnostics(model, target, q0, args, config, calibration, hand_limits)
        elif smooth_window is None:
            action = build_action_with_diagnostics(model, target, q0, args, config, calibration, hand_limits)
        else:
            print('正在稳定首帧并逐帧求解同步段。', flush=True)
            action = build_action_with_diagnostics(model, target, q0, args, config, calibration,
                                                   hand_limits, first_frame_warmup=8)
        current_arm = stationary_joint(arm)
        check_start(current_arm, q0[addresses(model, ARM_NAMES)], START_TOLERANCE, 'RM65')
        if fixed_start is not None:
            check_fixed_start(current_arm, fixed_start)
        check_start(hand.get_joint_positions(), measured_hand, .04, 'GaiaHand')
        assert_same_target(target, read_target(reader, config, calibration))
        output, durations = retime_action_with_diagnostics(model, action, config, manifest, hand_limits,
            target=target, calibration=calibration, initial_qpos=q0, args=args)

    closing_duration = np.count_nonzero(output['stage'] == HAND_CLOSE_STAGE) * ARM_PERIOD
    args.file.parent.mkdir(parents=True, exist_ok=True)
    with args.file.open('xb') as file:
        np.savez_compressed(file, **output)
    print(f'计划已保存 {args.file}，机械臂接近 {durations["approach_s"]:.1f} s，'
          f'机械手合拢 {closing_duration:.1f} s，录制动作与终点停顿 {durations["recorded_s"]:.1f} s，'
          f'总时长 {output["time_s"][-1]:.1f} s。', flush=True)


def load_plan(path):
    with np.load(path, allow_pickle=False) as data:
        action = dict(data)
    config = json.loads(action['config'].item())
    if file_digest(replay.MODEL) != config['model_sha256']:
        raise ValueError('URDF 已变更，请重新规划。')
    model = load_model()
    if list(action['joint_names']) != [model.joint(i).name for i in range(model.njnt)]:
        raise ValueError('计划中的关节顺序与 URDF 不一致。')
    return model, sequence_preparation(action, addresses(model, ARM_NAMES)), config


class HandTrackingError(ValueError):
    """GaiaHand 已返回有效角度，至少一个关节超出跟踪容差。"""


def check_hand_tracking(hand, target, tolerance, *, elapsed, stage):
    actual = np.asarray(hand.get_joint_positions())
    error = actual - target
    worst = int(np.argmax(np.abs(error)))
    if abs(error[worst]) > tolerance:
        raise HandTrackingError(
            f'GaiaHand 跟踪误差过大，结束回放。计划时间 {elapsed:.2f} s（{stage}），'
            f'{hand.joint_names[worst]} 目标 {np.rad2deg(target[worst]):.2f}°，'
            f'实测 {np.rad2deg(actual[worst]):.2f}°，偏差 {np.rad2deg(error[worst]):+.2f}°，'
            f'容差 {np.rad2deg(tolerance):.2f}°。')


def hand_command(hand, q, previous, verify, stopped, deadline, *, elapsed, stage, timing=None,
                 use_broadcast=True):
    if timing is not None:
        timing['hand_start'] = time.monotonic()
    try:
        if verify:
            check_hand_tracking(hand, previous, .18, elapsed=elapsed, stage=stage)
        if timing is not None:
            timing['hand_feedback_end'] = time.monotonic()
        if stopped.is_set():
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError('GaiaHand 指令已超过发送时限。')
        hand.move_joints(q, use_broadcast=use_broadcast)
        hand.wait_commands(timeout=min(remaining, .06))
    finally:
        if timing is not None:
            timing['hand_end'] = time.monotonic()


def report_servo_timing(history):
    if not history:
        return
    recent = list(history)
    print('回放分段计时（主机实测，控制周期 5 ms）', flush=True)
    for row in recent[-3:]:
        segments = [f'{label} {(row[end] - row[start]) * 1000:.3f} ms'
                    for label, start, end in SERVO_TIMING_SEGMENTS
                    if start in row and end in row]
        print(f'  帧 {row["frame"]}，计划 {row["plan_s"]:.3f} s | ' + ' | '.join(segments), flush=True)

    current = recent[-1]
    previous = next((row for row in reversed(recent[:-1]) if 'send_mark' in row), None)
    observed = current.get('send_mark', current.get('deadline_check', current.get('first_check')))
    if previous is not None and observed is not None:
        gap = (observed - previous['send_mark']) * 1000
        endpoint = '本帧发送' if 'send_mark' in current else '本帧发送前检查'
        print(f'  指令间隔 {gap:.3f} ms（上一帧发送至{endpoint}）', flush=True)
        sdk_end = previous.get('sdk_end', previous['sdk_start'])
        if sdk_end > current['scheduled']:
            overlap = (sdk_end - current['scheduled']) * 1000
            print(f'  上一帧 SDK 调用跨过本帧计划时刻 {overlap:.3f} ms。', flush=True)
        elif previous.get('cycle_end', float('inf')) <= current['scheduled'] and gap > 10.:
            delay = (current['wake'] - current['scheduled']) * 1000
            print(f'  上一帧按时结束，本帧唤醒延迟 {delay:.3f} ms。', flush=True)
        if 'send_mark' not in current and 'first_check' in current and 'deadline_check' in current:
            duration = (observed - current['first_check']) * 1000
            print(f'  本帧通过首次时序检查，之后到第二次检查耗时 {duration:.3f} ms。', flush=True)

    hand = next((row for row in reversed(recent) if 'hand_end' in row), None)
    if hand is not None:
        total = (hand['hand_end'] - hand['hand_start']) * 1000
        detail = ''
        if 'hand_feedback_end' in hand:
            read = (hand['hand_feedback_end'] - hand['hand_start']) * 1000
            detail = f'，其中反馈检查 {read:.3f} ms'
        print(f'  最近一次 GaiaHand 工作线程任务（帧 {hand["frame"]}）耗时 {total:.3f} ms{detail}。', flush=True)


def follow(arm, hand, config, action, joint_columns, feedback_port, *, use_broadcast=True,
           command_only=False, arm_only=False, before_servo=None, hand_start_tolerance=.04,
           verify_hand_midway=True):
    t = action['time_s']
    arm_columns, hand_columns = joint_columns
    q_arm = action['qpos'][:, arm_columns]
    q_hand = action['qpos'][:, hand_columns]
    stopped = Event()
    history = deque(maxlen=64)
    with ExitStack() as stack:
        stack.callback(report_servo_timing, history)
        worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        pending = None
        try:
            if command_only:
                arm.start_servo(period=ARM_PERIOD, command_only=True)
            else:
                arm.start_servo(period=ARM_PERIOD, realtime=True, feedback_port=feedback_port)
            current_arm = arm.get_joint()
            check_start(current_arm, q_arm[0], START_TOLERANCE, 'RM65')
            if 'fixed_start_rad' in config:
                check_fixed_start(current_arm, np.asarray(config['fixed_start_rad']))
            check_start(hand.get_joint_positions(), q_hand[0], hand_start_tolerance, 'GaiaHand')
            arm_mode = '直接发送' if command_only else 'UDP 反馈'
            if arm_only:
                print(f'准备 1/2：RM65 以{arm_mode}模式接近，GaiaHand 保持起点。', flush=True)
            else:
                print(f'开始同步回放。RM65 使用{arm_mode}模式，'
                      f'GaiaHand 位置指令使用{"广播" if use_broadcast else "逐轴"}方式。', flush=True)
            start = time.monotonic() + .03
            for i, elapsed in enumerate(t):
                when = start + elapsed
                remaining = when - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                timing = dict(frame=i, plan_s=elapsed, scheduled=when, wake=time.monotonic())
                history.append(timing)
                if pending is not None:
                    if pending.done():
                        pending.result()
                        pending = None
                    elif i % HAND_STRIDE == 0:
                        raise RuntimeError('GaiaHand 指令或实测反馈超时，结束回放。')
                timing['hand_check_end'] = time.monotonic()
                if not command_only and i % 4 == 0:
                    check_error(arm.get_joint(), q_arm[max(0, i-1)], .07, 'RM65 跟踪误差过大，结束回放。')
                timing['arm_feedback_end'] = time.monotonic()
                if before_servo is not None:
                    before_servo(i, elapsed)
                arm.servo_joint(q_arm[i], deadline=when+ARM_PERIOD, timing=timing)
                if not arm_only and i % HAND_STRIDE == 0 and i < len(t)-1:
                    pending = worker.submit(hand_command, hand, q_hand[i],
                                            q_hand[max(0, i-HAND_STRIDE)],
                                            verify_hand_midway and i % (3*HAND_STRIDE) == 0,
                                            stopped, when+ARM_PERIOD*HAND_STRIDE,
                                            elapsed=elapsed, stage=action['stage'][i], timing=timing,
                                            use_broadcast=use_broadcast)
                timing['cycle_end'] = time.monotonic()
            if not command_only and not arm_only:
                check_error(arm.get_joint(), q_arm[-1], .035, 'RM65 终点误差过大。')
        finally:
            stopped.set()
            if pending is not None:
                pending.cancel()
            primary = sys.exception()
            try:
                if primary is None:
                    arm.end_servo(graceful=True)
                else:
                    arm.end_servo()
            except Exception as stop_error:
                if primary is None:
                    raise
                primary.add_note(f'回放退出后同时遇到停止确认错误：{stop_error}')
    if arm_only or command_only:
        tolerance = START_TOLERANCE if arm_only else .035
        check_error(arm.get_joint(), q_arm[-1], tolerance, 'RM65 终点误差过大。')
    check_hand_tracking(hand, q_hand[-1], .04 if arm_only else .12, elapsed=t[-1], stage='终点')
    if not arm_only:
        print('回放结束，机械臂已停止，臂和手的终点关节反馈在容差内。', flush=True)


def follow_prepared(arm, hand, config, action, columns, feedback_port, *, use_broadcast,
                    command_only):
    stage = action['stage']
    close_frames = np.flatnonzero(stage == HAND_CLOSE_STAGE)
    recorded_frames = np.flatnonzero(stage == RECORDED_STAGE)
    if not close_frames.size or not recorded_frames.size:
        raise ValueError('计划文件缺少机械手合拢段或录制段。')
    close, recorded = int(close_frames[0]), int(recorded_frames[0])
    if not 0 < close < recorded or close % HAND_STRIDE or recorded % HAND_STRIDE:
        raise ValueError('计划文件的准备段边界无效。')

    approach = dict(action, time_s=action['time_s'][:close + 1], qpos=action['qpos'][:close + 1],
                    stage=stage[:close + 1])
    follow(arm, hand, config, approach, columns, feedback_port,
           use_broadcast=use_broadcast, command_only=command_only, arm_only=True)

    print('准备 2/2：RM65 已停稳到位，GaiaHand 开始合拢。', flush=True)
    period = ARM_PERIOD * HAND_STRIDE
    for frame in range(close + HAND_STRIDE, recorded + 1, HAND_STRIDE):
        started = time.monotonic()
        hand.move_joints(action['qpos'][frame, columns[1]], use_broadcast=use_broadcast)
        hand.wait_commands(timeout=.06)
        time.sleep(max(0., started + period - time.monotonic()))
    check_hand_tracking(hand, action['qpos'][recorded, columns[1]], HAND_CLOSE_TRACKING_TOLERANCE,
                        elapsed=action['time_s'][recorded], stage='合拢终点')

    replay_config = dict(config)
    replay_config.pop('fixed_start_rad', None)
    recorded_action = dict(action, time_s=np.arange(len(stage) - recorded) * ARM_PERIOD,
                           qpos=action['qpos'][recorded:], stage=stage[recorded:])
    follow(arm, hand, replay_config, recorded_action, columns, feedback_port,
           use_broadcast=use_broadcast, command_only=command_only,
           hand_start_tolerance=HAND_CLOSE_TRACKING_TOLERANCE)


def undo_hand_enable(hand, motors, error):
    if len(motors) == 16:
        try:
            hand.disable()
        except Exception as cleanup:
            error.add_note(f'无法确认 GaiaHand 全手下使能：{cleanup}')
        return
    for motor_id in reversed(motors):
        try:
            hand.enable_motor(motor_id, False)
        except Exception as cleanup:
            error.add_note(f'无法确认 GaiaHand {motor_id} 号电机已下使能：{cleanup}')


def prepare_hand(hand, *, allow_enable):
    statuses = hand.get_motor_statuses()
    faults = [f'{motor_id} 号（错误码 {s["error_code"]}）'
              for motor_id, s in statuses.items() if s['error_code'] != 0]
    if faults:
        raise ValueError('GaiaHand 电机报告故障：' + '、'.join(faults))
    pending = [motor_id for motor_id, status in statuses.items() if status['fsm_state'] != 7]
    if not pending:
        return []
    axes = '、'.join(f'{motor_id} 号（状态 {statuses[motor_id]["fsm_state"]}）'
                     for motor_id in pending)
    if not allow_enable:
        raise ValueError(f'GaiaHand 电机未就绪：{axes}。请完成使能，或在确认现场净空后使用 --enable-hand。')
    print(f'GaiaHand 待使能电机：{axes}。设置低通滤波等级 3。', flush=True)
    hand.set_position_filter(3)
    hand.wait_commands()
    time.sleep(.5)
    try:
        hand.enable_broadcast()
        hand.wait_commands()
        time.sleep(3.)
        remaining = [f'{i} 号（状态 {s["fsm_state"]}，错误码 {s["error_code"]}）'
                     for i, s in hand.get_motor_statuses().items()
                     if s['fsm_state'] != 7 or s['error_code'] != 0]
        if remaining:
            raise RuntimeError('GaiaHand 广播使能后仍有电机未就绪：' + '、'.join(remaining))
    except BaseException as error:
        undo_hand_enable(hand, pending, error)
        raise
    print('GaiaHand 16 个电机已确认使能。', flush=True)
    return pending


def wait_for_hand_to_settle(hand, timeout, *, phase):
    deadline = time.monotonic() + timeout
    reference = None
    max_change = None
    last_missing = None
    while time.monotonic() < deadline:
        try:
            joints = np.asarray(hand.get_joint_positions())
        except HandError as error:
            last_missing = error
            reference = None
            time.sleep(.15)
            continue
        now = time.monotonic()
        if now >= deadline:
            break
        if reference is not None:
            max_change = float(np.max(np.abs(joints - reference)))
            if max_change <= .02 and now - stable_since >= .3:
                return joints
        if reference is None or max_change > .02:
            reference, stable_since = joints, now
        time.sleep(.15)
    details = []
    if last_missing is not None:
        details.append(f'最近一次读取异常：{last_missing}')
    if max_change is not None:
        details.append(f'最近有效样本的最大关节变化 {np.rad2deg(max_change):.2f}°。')
    raise TimeoutError(f'GaiaHand {phase} {timeout:g} s 内未能用关节反馈确认停稳。'
                       + ''.join(details))


def send_hand_home(hand, wait):
    print(f'发送 GaiaHand 硬件回零指令，等待 {wait:g} s。', flush=True)
    hand.mechanical_zero()
    time.sleep(wait)


def home_hand_and_wait(hand, wait, settle_timeout):
    send_hand_home(hand, wait)
    print(f'检查回零后的关节反馈是否停稳，最多等待 {settle_timeout:g} s。', flush=True)
    wait_for_hand_to_settle(hand, settle_timeout, phase='硬件回零后')
    print('已确认关节反馈停稳，开始检查使能状态。', flush=True)


def check_hand_init_pose(args):
    """When requested, verify live RM65 joints before hand initialization. Never move the arm here."""
    path = getattr(args, 'hand_init_pose', None)
    if path is None:
        return
    settings = arm_settings(args)
    target = load_start_pose(path, settings)
    with ExitStack() as stack:
        arm = connect_arm(stack, settings, read_only=True)
        actual = stationary_joint(arm)
        check_fixed_start(actual, target)
    print(f'已核对机械手初始化姿态，六轴最大偏差 {np.rad2deg(np.abs(actual-target).max()):.3f}°。', flush=True)


def home_hand(args):
    if not np.isfinite(args.home_wait) or args.home_wait <= 0:
        raise ValueError('硬件回零等待时间须为有限正数。')
    check_hand_init_pose(args)
    with ExitStack() as stack:
        hand = connect_hand(stack, args.hand_port, state_timeout=2.)
        send_hand_home(hand, args.home_wait)
    print('硬件回零指令已发送。现场确认手指停稳后，再运行机械手使能。', flush=True)


def initialize_hand(args):
    timing = np.array([args.home_wait, args.home_settle_timeout])
    if not np.isfinite(timing).all() or np.any(timing <= 0):
        raise ValueError('硬件回零等待及停稳超时时间须为有限正数。')
    check_hand_init_pose(args)
    with ExitStack() as stack:
        hand = connect_hand(stack, args.hand_port, state_timeout=2.)
        if args.enable_only:
            print('已由现场确认硬件回零结束，检查电机状态后执行使能。', flush=True)
        else:
            home_hand_and_wait(hand, args.home_wait, args.home_settle_timeout)
            check_hand_init_pose(args)
        enabled_here = prepare_hand(hand, allow_enable=True)
        try:
            joints = wait_for_hand_to_settle(hand, args.home_settle_timeout, phase='使能后')
        except BaseException as error:
            undo_hand_enable(hand, enabled_here, error)
            raise
        print('GaiaHand 初始化完成，16 轴已确认使能。', flush=True)
        print('主动关节角 (°)，按拇指、食指、中指、无名指、小指排列',
              np.round(np.rad2deg(joints), 3).tolist(), flush=True)


def shutdown_hand(args):
    if not np.isfinite(args.zero_timeout) or args.zero_timeout <= 0:
        raise ValueError('软件回零超时时间须为有限正数。')
    with ExitStack() as stack:
        hand = connect_hand(stack, args.hand_port, state_timeout=2.)
        statuses = hand.get_motor_statuses()
        faults = [i for i, status in statuses.items() if status['error_code'] != 0]
        if faults:
            raise ValueError(f'GaiaHand 电机报告故障，电机编号 {faults}，请检查设备。')
        enabled = [i for i, status in statuses.items() if status['fsm_state'] == 7]
        if not enabled:
            print('GaiaHand 16 轴已处于非使能状态。', flush=True)
            return
        if len(enabled) != len(statuses):
            raise ValueError(f'GaiaHand 仅以下电机已使能 {enabled}，请检查全手状态后再执行软件回零。')

        print('发送 GaiaHand 软件回零指令，等待关节反馈。', flush=True)
        hand.software_zero()
        deadline = time.monotonic() + args.zero_timeout
        previous_near_zero = False
        while time.monotonic() < deadline:
            near_zero = np.max(np.abs(hand.get_joint_positions())) <= HAND_ZERO_TOLERANCE
            if near_zero and previous_near_zero:
                break
            previous_near_zero = near_zero
            time.sleep(.15)
        else:
            raise TimeoutError('GaiaHand 软件零位反馈超时，请检查实际手指姿态和使能状态。')
        hand.disable()
        print('GaiaHand 软件零位和 16 轴下使能均已确认。', flush=True)


def wait_hand_probe(hand, seconds, observe):
    if observe is None:
        time.sleep(seconds)
        return
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        observe(hand.get_joint_positions())
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(.1, remaining))


def move_hand_probe(hand, start, probe, joint, *, use_broadcast, hold_s=0., observe=None):
    print(f'食指 J3 小幅测试（{"广播" if use_broadcast else "逐轴"}），'
          f'从 {np.rad2deg(start[joint]):.2f}° 运动到 {np.rad2deg(probe[joint]):.2f}°。', flush=True)
    previous = start
    steps = max(10, int(np.ceil(abs(probe[joint] - start[joint]) / np.deg2rad(.5))))
    for stage, target, hold in (('去程', probe, hold_s), ('回程', start, 0.)):
        for q in np.linspace(previous, target, steps + 1)[1:]:
            hand.move_joints(q, use_broadcast=use_broadcast)
            hand.wait_commands(timeout=.15)
            wait_hand_probe(hand, .1, observe)
        deadline = time.monotonic() + HAND_PROBE_TARGET_TIMEOUT
        wait_hand_probe(hand, .5, observe)
        while True:
            actual = np.asarray(hand.get_joint_positions())
            if observe is not None:
                observe(actual)
            error = actual - target
            worst = int(np.argmax(np.abs(error)))
            if abs(error[worst]) <= HAND_PROBE_TOLERANCE:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(.15, remaining))
        print(f'{stage}食指 J3 目标 {np.rad2deg(target[joint]):.2f}°，'
              f'实测 {np.rad2deg(actual[joint]):.2f}°。', flush=True)
        if abs(error[worst]) > HAND_PROBE_TOLERANCE:
            raise ValueError(f'小幅测试{stage}未达到目标。偏差最大的关节 {hand.joint_names[worst]}，'
                             f'目标 {np.rad2deg(target[worst]):.2f}°，实测 {np.rad2deg(actual[worst]):.2f}°，'
                             f'偏差 {np.rad2deg(error[worst]):+.2f}°，容差 {np.rad2deg(HAND_PROBE_TOLERANCE):g}°。')
        if hold > 0:
            print(f'已到位，停留 {hold:g} 秒后返回起点。', flush=True)
            wait_hand_probe(hand, hold, observe)
        previous = target
    print('小幅测试通过，已确认机械手返回测试起点。', flush=True)


def probe_hand_from_current(args, *, view_factory=None):
    if not np.isfinite(args.step_deg) or args.step_deg <= 0:
        raise ValueError('测试幅度须为有限正数。')
    if not np.isfinite(args.hold_s) or args.hold_s < 0:
        raise ValueError('到位停留时间须为有限非负数。')
    step = np.deg2rad(args.step_deg)
    with ExitStack() as stack:
        hand = connect_hand(stack, args.hand_port, state_timeout=2.)
        settle_timeout = 3.
        if args.mechanical_zero:
            home_hand_and_wait(hand, HAND_HOME_WAIT, HAND_HOME_SETTLE_TIMEOUT)
            settle_timeout = HAND_HOME_SETTLE_TIMEOUT
        enabled_here = prepare_hand(hand, allow_enable=True)
        try:
            measured = wait_for_hand_to_settle(hand, settle_timeout, phase='测试前')
            limits = np.asarray(hand.get_joint_limits())
            start = normalize_hand_readback(hand.joint_names, measured, limits, label='测试起点',
                                           tolerance=HAND_PROBE_READBACK_TOLERANCE)
            joint = hand.joint_names.index('right_index_joint_3')
            probe = start.copy()
            if start[joint] + step <= limits[joint, 1]:
                probe[joint] += step
            elif start[joint] - step >= limits[joint, 0]:
                probe[joint] -= step
            else:
                raise ValueError(f'食指 J3 当前限位内没有可用的 {args.step_deg:g}° 测试行程。')
            with ExitStack() as display:
                observe = None
                if view_factory is not None:
                    observe = display.enter_context(view_factory(hand.joint_names, measured))
                move_hand_probe(hand, start, probe, joint, use_broadcast=not args.hand_unicast,
                                hold_s=args.hold_s, observe=observe)
        except BaseException as error:
            undo_hand_enable(hand, enabled_here, error)
            raise


def probe_hand(args):
    """用计划中的食指屈伸方向做小幅运动，并用实测反馈校验。"""
    model, action, config = load_plan(args.file)
    with ExitStack() as stack:
        hand = connect_hand(stack, config['hand_port'], state_timeout=2.)
        _, columns = check_trajectory(action['time_s'], action['qpos'], model, hand.joint_names,
                                      hand.get_joint_limits())
        first_recorded = int(np.flatnonzero(action['stage'] == RECORDED_STAGE)[0])
        start = action['qpos'][0, columns]
        approach_end = action['qpos'][first_recorded, columns]
        joint = hand.joint_names.index('right_index_joint_3')
        step = np.clip(approach_end[joint] - start[joint], -HAND_PROBE_STEP, HAND_PROBE_STEP)
        if abs(step) < np.deg2rad(3):
            raise ValueError('当前计划的食指 J3 接近段变化小于 3°，无法用这份计划做小幅测试。')
        probe = start.copy()
        probe[joint] += step
        check_start(hand.get_joint_positions(), start, HAND_PROBE_TOLERANCE, 'GaiaHand')
        prepare_hand(hand, allow_enable=True)
        check_start(hand.get_joint_positions(), start, HAND_PROBE_TOLERANCE, 'GaiaHand')
        move_hand_probe(hand, start, probe, joint, use_broadcast=not args.hand_unicast)


def execute(args, *, check_target=True):
    """Execute a plan; check_target=False is for fixed joint-trajectory replay only."""
    model, action, config = load_plan(args.file)
    if check_target:
        if config.get('auto_calibration') and latest_replay_calibration().resolve() != Path(config['calibration']):
            raise ValueError('有新的实测标定或原标定已失效，请重新规划并预览。')
        calibration, _ = load_calibration(Path(config['calibration']))
        if not np.array_equal(calibration, action['calibration']):
            raise ValueError('标定矩阵已变更，请重新规划。')
    with ExitStack() as stack:
        arm, hand = devices(stack, config, read_only=False)
        columns = check_trajectory(action['time_s'], action['qpos'], model, hand.joint_names,
                                   hand.get_joint_limits())
        if not arm.is_enabled():
            raise ValueError('RM65 六轴未全部使能，请检查控制器。')
        current_arm = stationary_joint(arm)
        check_start(current_arm, action['qpos'][0, columns[0]], START_TOLERANCE, 'RM65')
        if 'fixed_start_rad' in config:
            check_fixed_start(current_arm, np.asarray(config['fixed_start_rad']))
        check_start(hand.get_joint_positions(), action['qpos'][0, columns[1]], .04, 'GaiaHand')
        if check_target:
            with ExitStack() as startup_mocap:
                reader = mocap_reader(startup_mocap, config)
                assert_same_target(action['target'], read_target(reader, config, calibration, wait=5.))
        prepare_hand(hand, allow_enable=args.enable_hand)
        try:
            follow_prepared(arm, hand, config, action, columns, args.feedback_port,
                            use_broadcast=not getattr(args, 'hand_unicast', False),
                            command_only=getattr(args, 'command_only', False))
        except HandTrackingError as error:
            try:
                statuses = hand.get_motor_statuses()
            except Exception as status_error:
                error.add_note(f'机械臂停止后读取 GaiaHand 电机状态失败：{status_error}')
            else:
                not_ready = [f'{i} 号（状态 {s["fsm_state"]}，错误码 {s["error_code"]}）'
                             for i, s in statuses.items()
                             if s['fsm_state'] != 7 or s['error_code'] != 0]
                if not_ready:
                    error.add_note('机械臂停止后检测到未就绪的电机：' + '、'.join(not_ready))
                else:
                    error.add_note('机械臂停止后复查：GaiaHand 16 个电机均就绪，错误码为 0。')
            raise


def add_arm_options(parser):
    parser.add_argument('--robot-host', default='192.168.1.19')
    parser.add_argument('--robot-port', type=int, default=8080)
    parser.add_argument('--tool', default='Arm_Tip')


def add_plan_options(parser, *, standalone=False):
    parser.add_argument('--file', type=Path, required=not standalone,
                        help='计划输出文件，独立规划时默认按时间命名')
    parser.add_argument('--hand-port', required=not standalone,
                        default=DEFAULT_HAND_PORT if standalone else None)
    parser.add_argument('--start-pose', type=Path,
                        default=DEFAULT_PLAN_DIR / 'arm_start_pose.json' if standalone else None)
    parser.add_argument('--mocap-host', default='169.254.51.77')
    parser.add_argument('--mocap-port', type=int, default=6868)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--show-tcp-pose', action='store_true', help='读取并打印机械臂当前工具 TCP 的基座系位姿')
    parser.add_argument('--recording', type=Path, help='离线准备的录制清单 recording.json')
    parser.add_argument('--retarget-method', choices=('skeleton', 'legacy'), default='skeleton',
                        help='骨骼与时间联合求解（默认），或旧版逐帧向量求解')
    parser.add_argument('--skeleton-initialization', choices=('continuous', 'bounded_rescue'),
                        default='continuous', help='continuous 沿用已验证的连续初始化（默认）；bounded_rescue 显式启用分支重试')
    parser.add_argument('--skeleton-knot-interval', type=float, default=.05,
                        help='样条控制间隔（秒），默认 0.05；增大可减少变量，原始帧和执行采样仍完整验收')
    parser.add_argument('--skeleton-lsmr-tol', type=float, default=1e-6,
                        help='内层线性求解容差，默认 1e-6；1e-4 可提速，外层收敛与几何/姿态/限速验收不变')
    parser.add_argument('--skeleton-reference-plan', type=Path,
                        help='从旧 NPZ 读取骨骼求解参数（优先于上述求解选项）；未保存的字段用当前默认值，现场位姿仍实时采集')
    parser.add_argument('--skeleton-trajectory-mode',choices=('global','sequential'),default=None,
                        help='显式覆盖参考计划的求解模式；sequential 连续逐帧求解后直接验收，global 整段样条优化')
    parser.add_argument('--max-recorded-slowdown',type=float,
                        help='录制动作含终点停顿的最大时长/示教时长；超限拒绝保存')
    parser.add_argument('--max-total-slowdown',type=float,
                        help='准备和录制全部时间/示教时长的上限；超限拒绝保存')
    parser.add_argument('--start', type=float, help='原始录制起点（秒）')
    parser.add_argument('--end', type=float, help='原始录制终点（秒）')
    parser.add_argument('--slowdown', type=float, default=3., help='录制段最小减速倍率（至少 1）')
    parser.add_argument('--preparation-slowdown', type=float, default=3.,
                        help='机械臂接近及机械手合拢的最小减速倍率（默认 3，独立于录制段）')
    parser.add_argument('--nail-offsets-mm', type=replay.parse_nail_offsets_mm,
                        help='JSON 对象，五指 M3 球心到目标点在厂家第 3 节骨段 XYZ 下的偏移 (mm)')
    parser.add_argument('--recorded-smooth-window', type=int,
                        help='稳定首帧并局部重定时，滤波窗口须为奇数（0 关闭滤波）')


def recover_mocap_tips(action, provenance):
    recording = load_recording(provenance['path'], provenance['start_s'], provenance['end_s'])
    if recording.provenance() != provenance:
        raise ValueError('录制文件与计划保存的来源不一致。')
    with np.load(recording.wrist, allow_pickle=False) as wrist, \
            np.load(recording.hand_dir/'trajectory.npz', allow_pickle=False) as hand:
        indices = hand['source_indices']
        _, samples = replay.recording_samples(wrist['time_s'][indices], recording.start, recording.end)
        frames = np.unique(samples)
        sources = indices[frames]
        positions = wrist['position_mm'][sources] / 1000
        rotations = wrist['rotation_object_hand'][sources]
        local_tips = hand['human_points'][frames][:, replay.TIP_LANDMARKS]
    raw_p, raw_r, markers, _ = replay.rigid_recording(
        recording.source, sources, rigid_id=recording.rigid_id,
        marker_ids=recording.marker_ids, unit=recording.unit)

    # Older plans stored the markers selected by the retiming map. Match those
    # exact markers to source rows instead of guessing from elapsed plan time.
    target = action['target']
    marker_rows = replay.markers_in_target_pose(raw_p, raw_r, markers, target)
    source_by_markers = {row.tobytes(): i for i, row in enumerate(marker_rows)}
    if len(source_by_markers) != len(marker_rows):
        raise ValueError('源帧的刚体标记重复，无法唯一对齐旧计划。')
    recorded = action['stage'] == RECORDED_STAGE
    matched = np.fromiter((source_by_markers.get(row.tobytes(), -1)
                           for row in action['marker_pos'][recorded]), dtype=np.intp)
    if np.any(matched < 0) or np.any(np.diff(matched) < 0):
        raise ValueError('旧计划的刚体标记与录制帧无法一一对应。')

    object_rotation = target[:3, :3]
    wrist_positions = positions @ object_rotation.T + target[:3, 3]
    wrist_rotations = object_rotation @ rotations
    fingertips = np.einsum('nij,nkj->nki', wrist_rotations, local_tips) + wrist_positions[:, None]
    display = np.full((len(recorded), len(replay.TIP_LANDMARKS), 3), np.nan, dtype=np.float32)
    display[recorded] = fingertips[matched]
    return display


def preview_plan(args):
    model, action, config = load_plan(args.file)
    if 'mocap_tip_pos' not in action and 'recording' in config:
        try:
            action['mocap_tip_pos'] = recover_mocap_tips(action, config['recording'])
        except (OSError, ValueError, KeyError, StopIteration) as error:
            print(f'动捕指尖无法从旧计划恢复：{error} 重新规划可保存指尖数据。', flush=True)
    preparation_speed = args.speed if args.preparation_speed is None else args.preparation_speed
    time_s = action['time_s']
    preview_time = time_s / args.speed
    if preparation_speed != args.speed:
        first_recorded = np.flatnonzero(action['stage'] == RECORDED_STAGE)[0]
        recorded_start = time_s[first_recorded]
        preview_time[:first_recorded] = time_s[:first_recorded] / preparation_speed
        preview_time[first_recorded:] = (
            recorded_start / preparation_speed + (time_s[first_recorded:] - recorded_start) / args.speed)
    preview = dict(action, time_s=preview_time)
    print(f'预览准备段 {preparation_speed:g}×，录制段 {args.speed:g}×，'
          f'每轮 {preview_time[-1]:.1f} 秒。', flush=True)
    replay.play(model, preview)


def run_standalone(action, args, *, needs_serial=True):
    """与 Notebook 使用相同的本机 pyserial 回退路径。"""
    try:
        with ExitStack() as stack:
            previous = signal.signal(signal.SIGTERM, interrupt)
            stack.callback(signal.signal, signal.SIGTERM, previous)
            if needs_serial and find_spec('serial') is None:
                package = Path.home() / '.local/lib/python3.10/site-packages/serial'
                if not (package / '__init__.py').is_file():
                    raise RuntimeError('当前 Python 找不到 pyserial，请安装项目 requirements.txt 中的 pyserial。')
                directory = stack.enter_context(TemporaryDirectory(prefix='rm65-gaia-'))
                (Path(directory) / 'serial').symlink_to(package, target_is_directory=True)
                sys.path.insert(0, directory)
                stack.callback(sys.path.remove, directory)
            action(args)
    except KeyboardInterrupt:
        print('进程已中断。', file=sys.stderr)
        return 130
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    arm_parser = argparse.ArgumentParser(add_help=False)
    add_arm_options(arm_parser)
    check = commands.add_parser('check', parents=[arm_parser], help='核对录制、标定和设备反馈，不执行运动')
    check.add_argument('--recording', required=True, type=Path)
    check.add_argument('--start', type=float)
    check.add_argument('--end', type=float)
    check.add_argument('--skeleton-reference-plan', required=True, type=Path)
    check.add_argument('--calibration', type=Path)
    check.add_argument('--hand-port', required=True)
    check.add_argument('--mocap-host', required=True)
    check.add_argument('--mocap-port', required=True, type=int)
    check.add_argument('--offline', action='store_true', help='只校验文件，不连接设备')
    save = commands.add_parser('save-start', parents=[arm_parser], help='保存当前实测六轴关节角为固定起点')
    save.add_argument('--start-pose', type=Path, required=True)
    hand_init = argparse.ArgumentParser(add_help=False, parents=[arm_parser])
    hand_init.add_argument('--hand-port', required=True)
    hand_init.add_argument('--hand-init-pose', type=Path, help='执行前核对机械臂已停在指定六轴姿态')
    hand_home = commands.add_parser('home-hand', parents=[hand_init], help='单独发送右手 GaiaHand20 硬件回零')
    hand_home.add_argument('--confirm-home', required=True, choices=['GaiaHand'])
    hand_home.add_argument('--home-wait', type=float, default=HAND_HOME_WAIT)
    hand_ready = commands.add_parser('initialize-hand', parents=[hand_init], help='右手 GaiaHand20 硬件回零并使能')
    hand_ready.add_argument('--confirm-enable', required=True, choices=['GaiaHand'])
    hand_ready.add_argument('--home-wait', type=float, default=HAND_HOME_WAIT)
    hand_ready.add_argument('--home-settle-timeout', type=float, default=HAND_HOME_SETTLE_TIMEOUT,
                            help='硬件回零等待后，观察关节反馈停稳的最长时间（秒）')
    hand_ready.add_argument('--enable-only', action='store_true',
                            help='仅在现场确认回零已结束且手指停稳时直接使能')
    hand_off = commands.add_parser('shutdown-hand', help='右手 GaiaHand20 软件回零并下使能')
    hand_off.add_argument('--hand-port', required=True)
    hand_off.add_argument('--confirm-disable', required=True, choices=['GaiaHand'])
    hand_off.add_argument('--zero-timeout', type=float, default=HAND_SOFTWARE_ZERO_TIMEOUT)
    ready = commands.add_parser('initialize', parents=[arm_parser], help='低速返回固定起点并确认到位')
    ready.add_argument('--start-pose', type=Path, required=True)
    ready.add_argument('--confirm-motion', required=True, choices=['RM65'])
    prepare = commands.add_parser('plan', parents=[arm_parser], help='读取实机姿态与动捕，保存计划')
    add_plan_options(prepare)
    preview = commands.add_parser('preview', help='在 MuJoCo 中检查已保存的计划')
    preview.add_argument('--file', type=Path, required=True)
    preview.add_argument('--speed', type=float, default=1., help='录制段播放倍速（默认 1）')
    preview.add_argument('--preparation-speed', type=float,
                         help='接近和手指就位的播放倍速（默认与录制段相同）')
    run = commands.add_parser('execute', help='核对现场状态后仅执行一次实机计划')
    run.add_argument('--file', type=Path, required=True)
    run.add_argument('--feedback-port', type=int, default=8089)
    run.add_argument('--command-only', action='store_true', help='RM65 直接发送，机械臂反馈用于起点和停稳后的终点检查')
    run.add_argument('--enable-hand', action='store_true', help='执行前对未就绪且无故障的 GaiaHand 电机发出使能')
    run.add_argument('--hand-unicast', action='store_true', help='使用逐轴方式发送手指位置指令')
    run.add_argument('--confirm-motion', required=True, choices=['RM65'])
    args = parser.parse_args()
    if args.command == 'check':
        check_devices(args)
    elif args.command == 'save-start':
        save_start(args)
    elif args.command == 'home-hand':
        signal.signal(signal.SIGTERM, interrupt)
        home_hand(args)
    elif args.command == 'initialize-hand':
        signal.signal(signal.SIGTERM, interrupt)
        initialize_hand(args)
    elif args.command == 'shutdown-hand':
        signal.signal(signal.SIGTERM, interrupt)
        shutdown_hand(args)
    elif args.command == 'initialize':
        signal.signal(signal.SIGTERM, interrupt)
        initialize(args)
    elif args.command == 'plan':
        plan(args)
    elif args.command == 'preview':
        if not np.isfinite(args.speed) or args.speed <= 0:
            preview.error('--speed 必须是有限正数。')
        if args.preparation_speed is not None and (
                not np.isfinite(args.preparation_speed) or args.preparation_speed <= 0):
            preview.error('--preparation-speed 必须是有限正数。')
        preview_plan(args)
    else:
        signal.signal(signal.SIGTERM, interrupt)
        execute(args)


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('实机回放进程已中断。', file=sys.stderr)
        raise SystemExit(130)
