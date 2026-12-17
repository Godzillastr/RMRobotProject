"""四阶段柔顺按摩控制：肩面任务坐标系各向异性导纳 + 坤维六维力重力补偿。

复用已有模块：
- modules.algorithm.admittance_controller.AdmittanceController（任务系对角 M/D/K）
- modules.algorithm.force_compensation.ForceCompensator（静态重力与零偏补偿）
- modules.forcesensor.KunweiForceSensor（245 Hz 后台采样）
- scripts.massage_bench / scripts.replay_rm65_gaia_hardware（四阶段计划与 RM65/GaiaHand 接口）
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
from threading import Event
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from modules.algorithm.admittance import AdmittanceModel
from modules.algorithm.force_compensation import ForceCompensator
from modules.algorithm.geometry import check_SE3, check_SO3
from modules.algorithm.kinematics import RM65Kinematics
import massage_bench as bench
import replay_rm65_gaia_hardware as hw


DEFAULT_GRAVITY_CAL = (
    ROOT / "workflow/output/calibration/tool_gravity/tool_gravity_calibration_20261215.json"
)


@dataclass
class CompliantConfig:
    """四阶段柔顺导纳控制参数（所有 M/D/K 均在肩面任务坐标系 {S} 下定义，Z 为外法向）。"""

    serial_port: str = "/dev/ttyUSB0"
    sensor_baudrate: int = 460800
    sensor_timeout: float = 0.05
    sensor_frequency: float = 245.0
    zero_samples: int = 100
    dt: float = hw.ARM_PERIOD
    servo_deadline_s: float = 0.015  # 单帧透传截止宽限 (s)，吸收非实时 Linux 偶发调度抖动

    # 惯量与阻尼（已按 1 kg 末端负载实测调稳，旋转通道过阻尼抑制延迟震荡）
    mass: tuple = (8.0, 8.0, 8.0, 0.5, 0.5, 0.5)
    damping: tuple = (180.0, 180.0, 180.0, 10.0, 10.0, 10.0)

    # 各阶段任务系刚度 [切向X, 切向Y, 外法向Z, Rx, Ry, Rz]
    stiffness_hover: tuple = (600.0, 600.0, 600.0, 40.0, 40.0, 40.0)
    stiffness_descend: tuple = (500.0, 500.0, 150.0, 40.0, 40.0, 40.0)
    stiffness_close: tuple = (400.0, 400.0, 150.0, 40.0, 40.0, 40.0)
    stiffness_massage: tuple = (500.0, 500.0, 150.0, 40.0, 40.0, 40.0)

    # 阶段 4 法向期望力 F_n（N，>0 表示主动向下压肩，0 表示一期纯柔顺限力）
    desired_normal_force_n: float = 0.0
    desired_force_max_n: float | None = None
    # 阶段 3 合拢后及阶段 4 沿垂直肩轴水平向后的期望反力 F_b（N）
    desired_back_force_n: float = 0.0
    # 阶段 2/3/4 沿「悬停 → 按摩起点」斜向直线的期望反力 F_h（N，>0 在下降/合拢后/按摩均生效）
    desired_hover_force_n: float = 0.0
    # 阶段 4 示教动态力基元（路径非空时启用，从阶段 3 恒定力平滑切入按相位变化的 Fd(φ)）
    force_primitive_path: str | None = None
    force_primitive_normal_range_n: tuple[float, float] = (2.0, 4.0)
    force_primitive_back_range_n: tuple[float, float] = (2.5, 4.5)
    force_ramp_s: float = 0.5

    # 四指实时触觉抓取贴合微调（需连接 TG629-L 指套，在合拢到位后及按摩期生效）
    tactile_four_finger_adapt: bool = False
    tactile_contact_low_adc: float = 30.0     # 低于此 ΔADC 认为悬空，缓慢向皮肤/拇指方向收拢弯曲
    tactile_contact_high_adc: float = 350.0   # 高于此 ΔADC 认为压得过重，缓慢回退卸力
    tactile_flex_rate_deg_s: float = 12.0     # 收拢/回退速率 (deg/s)
    tactile_flex_max_deg: float = 25.0        # 单指最大额外弯曲量 (deg)
    tactile_flex_min_deg: float = -10.0       # 单指最大额外伸展量 (deg)

    # 阶段 2 轻触判停阈值（N）；达到后停止继续下压并锁存高度偏置，None 表示关闭
    touch_stop_force_n: float | None = 4.0
    touch_stop_hold_frames: int = 6
    # 阶段 3 拇指贴背方向反作用力判停阈值（N）；手合拢到位后，沿 back_normal 出现反力持续 N 帧即切入按摩，None 关闭
    back_stop_force_n: float | None = None
    back_stop_hold_frames: int = 6

    # 仅对平移 3 轴做外力柔顺（屏蔽手指压点力臂产生的腕部力矩扰动），仍保留力矩硬上限保护
    translation_admittance_only: bool = True
    # 合拢阶段是否在高跟随透传期间并发轮询 GaiaHand 16 轴反馈（实测耗时 ~230 ms 易导致 GIL 抢占超 10 ms 透传间隔）
    verify_hand_at_close: bool = False

    deadband: tuple = (0.6, 0.6, 0.6, 0.05, 0.05, 0.05)
    lpf_alpha: float = 0.25

    # 安全护栏
    force_limit: tuple = (25.0, 25.0, 25.0, 2.5, 2.5, 2.5)
    start_force_limit: tuple = (2.5, 2.5, 2.5, 0.3, 0.3, 0.3)
    hover_collision_force_n: float = 10.0
    velocity_limits: tuple = (0.20, 0.20, 0.20, 0.80, 0.80, 0.80)
    max_joint_speed: float = 1.5
    max_deviation_m: float | None = 0.04
    max_rot_deviation_deg: float = 15.0
    normal_follow_limit_m: float | None = 0.025


def load_gravity_calibration(cal_path):
    """读取工具重力辨识 JSON，返回 ForceCompensator 所需参数字典。"""
    cal_path = Path(cal_path)
    if not cal_path.is_file():
        raise FileNotFoundError(f"未找到工具重力标定文件：{cal_path}")
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    params = data.get("parameters", data)
    return dict(
        path=str(cal_path.resolve()),
        gravity_base=np.asarray(params["gravity_base"], float),
        com_sensor=np.asarray(params["com_sensor"], float),
        bias_sensor=np.asarray(params["bias_sensor"], float)
        if "bias_sensor" in params
        else np.zeros(6),
        sensor_to_tcp=check_SE3(data["sensor_to_tcp"]),
        tool_transform=check_SE3(data.get("tool_transform", np.eye(4))),
        mass_kg=float(params.get("mass_kg", np.linalg.norm(params["gravity_base"]) / 9.80665)),
    )


def nominal_tcp_trajectory(q_arm, kin, tool_transform, dt):
    """将 RM65 关节轨迹转换为 5 ms TCP 位姿序列 (N,4,4) 与基座系 6D 速度序列 (N,6)。"""
    q_arm = np.asarray(q_arm, float)
    tool = check_SE3(tool_transform)
    n = len(q_arm)
    poses = np.empty((n, 4, 4), float)
    for i, qi in enumerate(q_arm):
        poses[i] = kin.forward(qi) @ tool
    vels = np.zeros((n, 6), float)
    if n >= 2:
        vels[:-1, :3] = np.diff(poses[:, :3, 3], axis=0) / dt
        rel = poses[1:, :3, :3] @ poses[:-1, :3, :3].transpose(0, 2, 1)
        vels[:-1, 3:] = Rotation.from_matrix(rel).as_rotvec() / dt
        vels[-1] = vels[-2]
    return poses, vels


def _pose_deviation(current_pose, target_pose):
    pos_err = float(np.linalg.norm(current_pose[:3, 3] - target_pose[:3, 3]))
    rot_err = float(
        Rotation.from_matrix(
            target_pose[:3, :3] @ current_pose[:3, :3].T
        ).magnitude()
    )
    return pos_err, rot_err


def _filter_and_deadband(
    raw_wrench,
    actual_pose,
    compensator,
    prev_filtered,
    cfg: CompliantConfig,
    *,
    raw_offset=None,
):
    zeroed = np.asarray(raw_wrench, float)
    if raw_offset is not None:
        zeroed = zeroed - np.asarray(raw_offset, float)
    comp = compensator.compensate(zeroed, actual_pose)
    limit = np.asarray(cfg.force_limit, float)
    if np.any(np.abs(comp) > limit):
        raise RuntimeError(
            f"补偿后六维外力超限：{np.round(comp, 3).tolist()}，上限 {limit.tolist()}"
        )
    alpha = float(cfg.lpf_alpha)
    filtered = comp.copy() if prev_filtered is None else (alpha * comp + (1.0 - alpha) * prev_filtered)
    deadband = np.asarray(cfg.deadband, float)
    applied = np.sign(filtered) * np.maximum(np.abs(filtered) - deadband, 0.0)
    if cfg.translation_admittance_only:
        applied[3:] = 0.0
    return comp, filtered, applied


def _send_hand_broadcast(hand, q_hand, stopped):
    if stopped.is_set():
        return
    hand.move_joints(q_hand, use_broadcast=True)
    hand.wait_commands(timeout=0.06)


class _FourFingerTactileAdapter:
    """四指 20 Hz 实时触觉抓取贴合微调：未碰到皮肤时向掌心/拇指方向缓慢收拢，碰到即停并维持。"""

    def __init__(self, read_top2_fn, hand_limits, cfg: CompliantConfig):
        self._read_top2 = read_top2_fn
        self._limits = np.asarray(hand_limits, float)
        self._low = float(cfg.tactile_contact_low_adc)
        self._high = float(cfg.tactile_contact_high_adc)
        self._step = np.deg2rad(float(cfg.tactile_flex_rate_deg_s)) * (float(cfg.dt) * hw.HAND_STRIDE)
        self._min = np.deg2rad(float(cfg.tactile_flex_min_deg))
        self._max = np.deg2rad(float(cfg.tactile_flex_max_deg))
        self.bias = np.zeros(4, dtype=float)  # [食, 中, 无名, 小] 额外弯曲总量 (rad)

    def adjust(self, q_hand_nom, *, active: bool):
        if active:
            loads = np.asarray(self._read_top2(), float)
            if loads.shape == (5,) and np.isfinite(loads).all():
                for f in range(4):
                    val = float(loads[f + 1])
                    if val < self._low:
                        self.bias[f] += self._step
                    elif val > self._high:
                        self.bias[f] -= self._step
                self.bias = np.clip(self.bias, self._min, self._max)
        q_out = np.asarray(q_hand_nom, float).copy()
        for f in range(4):
            base_idx = 4 + 3 * f
            # 60% MCP + 40% PIP：呈抓取状向皮肤和拇指收拢，用指腹而非指尖找受力面
            q_out[base_idx + 1] += 0.6 * self.bias[f]
            q_out[base_idx + 2] += 0.4 * self.bias[f]
        return np.clip(q_out, self._limits[:, 0], self._limits[:, 1])


class _ServoStream:
    """One clock, one hand worker and one trace for a complete Servo session."""

    def __init__(self, stack, logs, capacity, dt, realtime):
        self.logs = logs
        self.dt = dt
        self.realtime = realtime
        self.epoch = None
        self.count = 0
        self.stopped = Event()
        self.worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.worker.submit(lambda: None).result()  # start thread before Servo
        self.pending = None
        self.pending_tick = -1
        self.hand_task = np.full(capacity, "", dtype="U10")
        self.hand_submit_s = np.full(capacity, np.nan)
        self.hand_finish_s = np.full(capacity, np.nan)
        self.timing = np.full((capacity, 6), np.nan)
        self.stage = np.empty(capacity, dtype="U24")

    def submit_hand(self, task, fn, *args, **kwargs):
        if self.pending is not None:
            raise RuntimeError("GaiaHand 上一项任务尚未结束")
        tick = self.count - 1
        self.pending_tick = tick
        self.hand_task[tick] = task
        self.hand_submit_s[tick] = time.monotonic()

        def run():
            try:
                return fn(*args, **kwargs)
            finally:
                self.hand_finish_s[tick] = time.monotonic()

        self.pending = self.worker.submit(run)

    def poll_hand(self, at_close_end):
        if self.pending is None:
            return
        if self.pending.done() or not self.realtime:
            self.pending.result(timeout=0.2)
            self.pending = None
            return
        start = self.pending_tick
        feedback = self.hand_task[start] == "feedback"
        # A read can span redundant hold ticks. A broadcast must finish before
        # the next hand command slot, even when the latter is reserved for a read.
        if at_close_end or (not feedback and self.count - 1 - start >= hw.HAND_STRIDE):
            elapsed_ms = (time.monotonic() - self.hand_submit_s[start]) * 1000
            label = "合拢终点反馈" if feedback else "广播"
            raise RuntimeError(f"GaiaHand {label}超时，已等待 {elapsed_ms:.1f} ms，结束柔顺回放。")

    def tick(self, stage):
        now = time.monotonic()
        if self.epoch is None:
            self.epoch = now
        due = self.epoch
        self.epoch += self.dt
        if self.realtime and due > now:
            time.sleep(due - now)
        row = self.timing[self.count]
        self.stage[self.count] = stage
        self.count += 1
        row[0], row[1], row[5] = due, time.monotonic(), now
        return row

    def trace(self):
        rows = self.timing[:self.count]
        return dict(tick_stage=self.stage[:self.count], scheduled_s=rows[:, 0],
                    wake_s=rows[:, 1], force_ready_s=rows[:, 2],
                    servo_call_s=rows[:, 3], servo_return_s=rows[:, 4],
                    wait_start_s=rows[:, 5], hand_task=self.hand_task[:self.count],
                    hand_submit_s=self.hand_submit_s[:self.count],
                    hand_finish_s=self.hand_finish_s[:self.count])


def _run_compliant_segment(
    *,
    stage_id: int,
    stage_name: str,
    q_nom_seq: np.ndarray,
    target_poses: np.ndarray,
    stiffness,
    normal_base: np.ndarray,
    kin: RM65Kinematics,
    tool_tf: np.ndarray,
    admittance: AdmittanceModel,
    compensator: ForceCompensator,
    command_joint: np.ndarray,
    cfg: CompliantConfig,
    read_wrench_fn,
    send_joint_fn,
    filtered_state=None,
    raw_offset=None,
    q_hand_seq=None,
    close_feedback_lead=hw.HAND_STRIDE,
    hand=None,
    hand_adapter=None,
    stream=None,
    desired_normal_seq=None,
    desired_base_seq=None,
    pad_feedback=None,
    touch_stop_force_n=None,
    back_stop_force_n=None,
    back_stop_dir=None,
    collision_force_n=None,
    realtime_sleep=True,
    t_offset_s=0.0,
    dls_lambda: float = 0.02,
):
    """执行单阶段 5 ms 柔顺控制循环：偏差形式导纳 M·Δẍ + D·Δẋ + K·Δx = F_e - F_d + 阻尼最小二乘雅可比。"""
    n = len(target_poses)
    dt = float(cfg.dt)
    normal = np.asarray(normal_base, float)
    normal /= float(np.linalg.norm(normal))
    admittance.set_parameters(stiffness=np.asarray(stiffness, float))

    joint_limits = kin.joint_limits
    max_rot_rad = float(np.deg2rad(cfg.max_rot_deviation_deg))
    touch_count = 0
    touch_triggered = False
    touch_force_n = 0.0
    back_count = 0
    back_triggered = False
    back_force_n = 0.0
    back_dir = None if back_stop_dir is None else (
        np.asarray(back_stop_dir, float) / float(np.linalg.norm(back_stop_dir))
    )
    q_cmd = np.asarray(command_joint, float).copy()
    q_nom = np.asarray(q_nom_seq, float)
    filtered = None if filtered_state is None else np.asarray(filtered_state, float).copy()
    eye4 = np.eye(4)
    lam2_eye = (float(dls_lambda) ** 2) * np.eye(6)

    log_time = []
    log_stage = []
    log_raw = []
    log_comp = []
    log_applied = []
    log_desired = []
    log_fn = []
    log_target_pos = []
    log_cmd_pos = []
    log_dev_m = []
    log_q = []

    # Keep partial frames even if a later send fails. Convert to arrays only
    # after Servo stops, never during a stage transition.
    record = dict(time_s=log_time, stage=log_stage, raw_wrench=log_raw,
                  compensated_wrench=log_comp, applied_wrench=log_applied,
                  desired_wrench=log_desired, normal_force_n=log_fn,
                  target_pos_m=log_target_pos, command_pos_m=log_cmd_pos,
                  deviation_m=log_dev_m, command_joint=log_q)
    if stream is not None:
        stream.logs.append(record)
    elif realtime_sleep or hand is not None:
        raise ValueError("实机控制需要共享 Servo 时钟")

    for i in range(n):
        elapsed = i * dt
        # 预测只依赖上一条指令和名义轨迹，利用等待下一次采样前的余量。
        # 首帧仍在 tick 后计算，保留原有计时起点。
        if i:
            q_pred = q_cmd + (q_nom[i] - q_nom[i - 1])
            pose_pred, jac = kin.forward_and_jacobian(q_pred, tool_transform=tool_tf)
        deadline = None
        if stream is not None:
            timing = stream.tick(stage_id)
            deadline = timing[0] + max(dt, float(cfg.servo_deadline_s))
            stream.poll_hand(at_close_end=stage_id == bench.STAGE_CLOSE and i == n - 1)

        if i == 0:
            q_pred = q_cmd
            pose_pred, jac = kin.forward_and_jacobian(q_pred, tool_transform=tool_tf)
            current_pose = pose_pred
        raw = np.asarray(read_wrench_fn(current_pose, i), float)
        comp, filtered, applied = _filter_and_deadband(
            raw, current_pose, compensator, filtered, cfg, raw_offset=raw_offset
        )
        fn_meas = float(filtered[:3] @ normal)
        if stream is not None:
            timing[2] = time.monotonic()

        if collision_force_n is not None and float(np.linalg.norm(filtered[:3])) >= float(collision_force_n):
            raise RuntimeError(
                f"{stage_name} 检测到意外碰撞外力 {np.linalg.norm(filtered[:3]):.2f} N "
                f">= {collision_force_n:.1f} N，已安全中止。"
            )

        if touch_stop_force_n is not None:
            if fn_meas >= float(touch_stop_force_n):
                touch_count += 1
            else:
                touch_count = 0
            if touch_count >= int(cfg.touch_stop_hold_frames):
                touch_triggered = True
                touch_force_n = fn_meas
                log_time.append(t_offset_s + elapsed)
                log_stage.append(stage_id)
                log_raw.append(raw)
                log_comp.append(comp)
                log_applied.append(applied)
                log_desired.append(np.zeros(6))
                log_fn.append(fn_meas)
                log_target_pos.append(target_poses[i, :3, 3].copy())
                log_cmd_pos.append(current_pose[:3, 3].copy())
                log_dev_m.append(float(np.linalg.norm(current_pose[:3, 3] - target_poses[i, :3, 3])))
                log_q.append(q_cmd.copy())
                if stream is not None:
                    timing[3] = time.monotonic()
                    send_joint_fn(q_cmd, i, deadline)
                    timing[4] = time.monotonic()
                break

        if back_stop_force_n is not None and back_dir is not None:
            hand_ready = q_hand_seq is None or float(np.max(np.abs(q_hand_seq[i] - q_hand_seq[-1]))) <= 1e-6
            fb_meas = float(filtered[:3] @ back_dir)
            if hand_ready and fb_meas >= float(back_stop_force_n):
                back_count += 1
            else:
                back_count = 0
            if back_count >= int(cfg.back_stop_hold_frames):
                back_triggered = True
                back_force_n = fb_meas
                print(
                    f"{stage_name} 拇指贴背方向反力达 {fb_meas:.2f} N (>= {float(back_stop_force_n):.1f} N)，"
                    "接触已建立，切入下一阶段。",
                    flush=True,
                )
                log_time.append(t_offset_s + elapsed)
                log_stage.append(stage_id)
                log_raw.append(raw)
                log_comp.append(comp)
                log_applied.append(applied)
                log_desired.append(np.zeros(6))
                log_fn.append(fn_meas)
                log_target_pos.append(target_poses[i, :3, 3].copy())
                log_cmd_pos.append(current_pose[:3, 3].copy())
                log_dev_m.append(float(np.linalg.norm(current_pose[:3, 3] - target_poses[i, :3, 3])))
                log_q.append(q_cmd.copy())
                if stream is not None:
                    timing[3] = time.monotonic()
                    send_joint_fn(q_cmd, i, deadline)
                    timing[4] = time.monotonic()
                break

        desired_wrench = np.zeros(6)
        if desired_base_seq is not None:
            fd = desired_base_seq[i]
            if pad_feedback is not None:
                inward = target_poses[i, :3, 3] - current_pose[:3, 3]
                fd = pad_feedback.step(fd, inward, t_offset_s + elapsed)
            magnitude = np.linalg.norm(fd)
            if magnitude > 0:
                direction = fd / magnitude
                if cfg.normal_follow_limit_m is not None:
                    chase_m = (target_poses[i, :3, 3] - current_pose[:3, 3]) @ direction
                    if chase_m >= float(cfg.normal_follow_limit_m):
                        magnitude = np.clip(filtered[:3] @ direction, 0., magnitude)
                desired_wrench[:3] = magnitude * direction
        elif desired_normal_seq is not None:
            fn_des = float(desired_normal_seq[i])
            if fn_des != 0.0:
                # 防止人突然躲开时机械臂沿 -normal 无限下追
                if cfg.normal_follow_limit_m is not None:
                    chase_m = float((target_poses[i, :3, 3] - current_pose[:3, 3]) @ normal)
                    if chase_m >= float(cfg.normal_follow_limit_m) and fn_meas < fn_des:
                        fn_des = max(0.0, fn_meas)
                desired_wrench[:3] = fn_des * normal

        # 在任务系下求解偏差导纳：M·Δẍ + D·Δẋ + K·Δx = F_e - F_d
        deflection = admittance.step(applied, eye4, desired_wrench=desired_wrench)
        pos_dev = float(np.linalg.norm(deflection.pose[:3, 3]))
        tr_rot = float(np.trace(deflection.pose[:3, :3]))
        rot_dev = float(np.arccos(np.clip(0.5 * (tr_rot - 1.0), -1.0, 1.0)))
        if cfg.max_deviation_m is not None and pos_dev > float(cfg.max_deviation_m):
            raise RuntimeError(
                f"{stage_name} 柔顺位置偏离 {pos_dev * 1000:.1f} mm 超过上限 {cfg.max_deviation_m * 1000:.1f} mm，已安全中止。"
            )
        if rot_dev > max_rot_rad:
            raise RuntimeError(
                f"{stage_name} 柔顺姿态偏离 {np.degrees(rot_dev):.1f}° 超过上限 {cfg.max_rot_deviation_deg:.1f}°，已安全中止。"
            )

        cmd_pose = np.eye(4)
        cmd_pose[:3, 3] = target_poses[i, :3, 3] + deflection.pose[:3, 3]
        cmd_pose[:3, :3] = deflection.pose[:3, :3] @ target_poses[i, :3, :3]

        # 名义关节前馈 + 阻尼最小二乘雅可比闭合（空载无外力时精确沿名义关节角运行，不惧腕部奇异）
        ik_err = np.empty(6)
        ik_err[:3] = cmd_pose[:3, 3] - pose_pred[:3, 3]
        rel_rot = cmd_pose[:3, :3] @ pose_pred[:3, :3].T
        if float(np.max(np.abs(rel_rot - eye4[:3, :3]))) <= 1e-10:
            ik_err[3:] = 0.0
        else:
            ik_err[3:] = Rotation.from_matrix(rel_rot).as_rotvec()
        if float(np.max(np.abs(ik_err))) > 1e-10:
            dq = jac.T @ np.linalg.solve(jac @ jac.T + lam2_eye, ik_err)
        else:
            dq = np.zeros(6)
        q_next = q_pred + dq

        j_vel = (q_next - q_cmd) / dt
        if np.any(np.abs(j_vel) > float(cfg.max_joint_speed)):
            raise RuntimeError(
                f"{stage_name} 关节速度超限：{np.round(j_vel, 3).tolist()} rad/s（上限 ±{cfg.max_joint_speed}）"
            )
        if np.any(q_next < joint_limits[:, 0]) or np.any(q_next > joint_limits[:, 1]):
            raise RuntimeError(f"{stage_name} 关节角超出 RM65 限位：{np.round(np.rad2deg(q_next), 2).tolist()}°")

        if stream is not None:
            timing[3] = time.monotonic()
        send_joint_fn(q_next, i, deadline)
        if stream is not None:
            timing[4] = time.monotonic()
        q_cmd = q_next.copy()
        # 日志和下一帧重力补偿共用同一条已发送指令的 TCP 位姿。
        current_pose = kin.forward(q_cmd) @ tool_tf

        if hand is not None and i % hw.HAND_STRIDE == 0:
            q_hand_cmd = q_hand_seq[i]
            if hand_adapter is not None:
                adapt_active = (stage_id == bench.STAGE_MASSAGE) or (
                    stage_id == bench.STAGE_CLOSE
                    and float(np.max(np.abs(q_hand_seq[i] - q_hand_seq[-1]))) <= 1e-6
                )
                q_hand_cmd = hand_adapter.adjust(q_hand_cmd, active=adapt_active)
            feedback_at = n - 1 - close_feedback_lead
            if stage_id != bench.STAGE_CLOSE or not getattr(cfg, "verify_hand_at_close", False):
                if not (stage_id == bench.STAGE_CLOSE and i == n - 1):
                    stream.submit_hand("broadcast", _send_hand_broadcast, hand, q_hand_cmd, stream.stopped)
            elif i < feedback_at:
                stream.submit_hand("broadcast", _send_hand_broadcast, hand, q_hand_cmd, stream.stopped)
            elif i == feedback_at:
                stream.submit_hand(
                    "feedback", hw.check_hand_tracking, hand, q_hand_seq[-1],
                    hw.HAND_CLOSE_TRACKING_TOLERANCE, elapsed=t_offset_s + elapsed,
                    stage="柔顺合拢终点",
                )
            # The target stays fixed until the first massage tick. Never enqueue
            # a duplicate command over a pending feedback read.

        log_time.append(t_offset_s + elapsed)
        log_stage.append(stage_id)
        log_raw.append(raw)
        log_comp.append(comp)
        log_applied.append(applied)
        log_desired.append(desired_wrench)
        log_fn.append(fn_meas)
        log_target_pos.append(target_poses[i, :3, 3].copy())
        log_cmd_pos.append(current_pose[:3, 3].copy())
        log_dev_m.append(pos_dev)
        log_q.append(q_cmd.copy())

    record.update(q_end=q_cmd, filtered_end=filtered,
                  touch_triggered=touch_triggered, touch_force_n=touch_force_n,
                  back_triggered=back_triggered, back_force_n=back_force_n)
    return record


def _concat_logs(logs):
    keys = (
        "time_s",
        "stage",
        "raw_wrench",
        "compensated_wrench",
        "applied_wrench",
        "desired_wrench",
        "normal_force_n",
        "target_pos_m",
        "command_pos_m",
        "deviation_m",
        "command_joint",
    )
    out = {}
    for k in keys:
        parts = [seg[k] for seg in logs if len(seg["time_s"]) > 0]
        out[k] = np.concatenate(parts, axis=0) if parts else np.zeros((0,))
    return out


def _build_desired_normal_seq(n_frames, cfg: CompliantConfig, phases=None, phase_activation=None):
    fn_base = float(cfg.desired_normal_force_n)
    fn_max = cfg.desired_force_max_n
    if fn_base == 0.0 and (fn_max is None or float(fn_max) == 0.0):
        return np.zeros(n_frames, float)

    if fn_max is not None and phases is not None and phase_activation is not None:
        act = np.asarray(phase_activation, float)
        act_idx = np.clip((np.asarray(phases, float) % 1.0) * len(act), 0, len(act) - 1e-6).astype(int)
        seq = fn_base + (float(fn_max) - fn_base) * act[act_idx]
    else:
        seq = np.full(n_frames, fn_base, float)

    ramp_frames = max(1, int(round(float(cfg.force_ramp_s) / float(cfg.dt))))
    ramp = np.minimum(1.0, (np.arange(n_frames) + 1) / ramp_frames)
    return seq * ramp


def _resolve_back_and_hover_dirs(action, surface_frame, R_task, normal):
    """返回 (严格水平垂直肩轴的肩背外法向, 悬停斜向单位向量)。"""
    sh = action.get("shoulders_base_m")
    if sh is None:
        sh = surface_frame.get("shoulders_base_m")
    if sh is not None:
        sh = np.asarray(sh, float)
        back = np.cross(sh[1] - sh[0], np.array([0.0, 0.0, 1.0]))
    else:
        back = -np.asarray(R_task[:, 1], float)
        back[2] = 0.0
    bn = float(np.linalg.norm(back))
    back_normal = back / bn if bn > 1e-6 else -np.asarray(R_task[:, 1], float)

    hover_off = action.get("hover_offset_base_m")
    if hover_off is not None and float(np.linalg.norm(hover_off)) > 1e-6:
        hover_dir = np.asarray(hover_off, float).reshape(3)
        hover_dir = hover_dir / float(np.linalg.norm(hover_dir))
    else:
        hover_dir = np.asarray(normal, float).copy()
    return back_normal, hover_dir


def load_force_primitive(primitive_path):
    """从示教 primitive.npz 读取归一化双面力基元曲线 (四指肩顶 a_top, 拇指肩背 a_back)。"""
    path = Path(primitive_path)
    if not path.is_file():
        raise FileNotFoundError(f"未找到示教力基元文件：{path}")
    with np.load(path, allow_pickle=True) as data:
        if "activation" not in data.files:
            raise ValueError(f"力基元文件缺少 activation 字段：{path}")
        act = np.asarray(data["activation"], float)
    if act.ndim != 2 or act.shape[1] != 5 or len(act) < 2 or not np.isfinite(act).all():
        raise ValueError(f"力基元 activation 形状无效：{act.shape}")
    a_top = np.clip(act[:, 1:].mean(axis=1), 0.0, 1.0)
    a_back = np.clip(act[:, 0], 0.0, 1.0)
    return a_top, a_back


def _build_force_primitive_seq(phases, normal, back_normal, start_vec, cfg: CompliantConfig):
    """按相位生成阶段 4 动态力基元期望反力序列（Base 系），并与阶段 3 恒定力平滑衔接。"""
    ph = np.asarray(phases, float)
    if ph.ndim != 1 or len(ph) == 0 or not np.isfinite(ph).all():
        raise ValueError("启用示教力基元需要有效的阶段 4 相位序列 phase")
    fz_min, fz_max = (float(v) for v in cfg.force_primitive_normal_range_n)
    fy_min, fy_max = (float(v) for v in cfg.force_primitive_back_range_n)
    if min(fz_min, fz_max, fy_min, fy_max) < 0.0 or fz_max < fz_min or fy_max < fy_min:
        raise ValueError("力基元期望力范围无效，须满足 0 <= f_min <= f_max")

    a_top, a_back = load_force_primitive(cfg.force_primitive_path)
    x = (ph % 1.0) * len(a_top)
    i0 = x.astype(int) % len(a_top)
    i1 = (i0 + 1) % len(a_top)
    frac = x - np.floor(x)
    top_seq = a_top[i0] + frac * (a_top[i1] - a_top[i0])
    back_seq = a_back[i0] + frac * (a_back[i1] - a_back[i0])

    fz = fz_min + (fz_max - fz_min) * top_seq
    fy = fy_min + (fy_max - fy_min) * back_seq
    fd = fz[:, None] * np.asarray(normal, float)[None, :] + fy[:, None] * np.asarray(back_normal, float)[None, :]

    ramp_n = max(1, int(round(float(cfg.force_ramp_s) / float(cfg.dt))))
    t = np.minimum(1.0, (np.arange(len(ph)) + 1) / ramp_n)
    blend = t * t * (3.0 - 2.0 * t)
    sv = np.asarray(start_vec, float).reshape(1, 3)
    return (1.0 - blend)[:, None] * sv + blend[:, None] * fd


def _build_back_approach_seqs(
    n_descend, q_hand_close, n_massage, normal, back_normal, hover_dir, fn_seq, cfg: CompliantConfig,
    *, phases4=None,
):
    """在 original 模式下生成阶段 2/3/4 期望反力序列（接触期恒定力，按摩期可选示教动态力基元）。"""
    fb = float(getattr(cfg, "desired_back_force_n", 0.0))
    fh = float(getattr(cfg, "desired_hover_force_n", 0.0))
    prim_path = getattr(cfg, "force_primitive_path", None)
    if fb < 0.0 or not np.isfinite(fb) or fh < 0.0 or not np.isfinite(fh):
        raise ValueError("desired_back_force_n 与 desired_hover_force_n 必须为非负有限值")
    if fb == 0.0 and fh == 0.0 and not prim_path:
        return None, None, None, None
    dt = float(cfg.dt)
    close_vec = fb * back_normal + fh * hover_dir
    descend_base = None
    if fh > 0.0 and n_descend > 0:
        ramp_d = max(1, int(round(float(cfg.force_ramp_s) / dt)))
        td = np.minimum(1.0, (np.arange(n_descend) + 1) / ramp_d)
        descend_base = (td * td * (3.0 - 2.0 * td))[:, None] * close_vec[None, :]
    hand = np.asarray(q_hand_close, float)
    moving = np.flatnonzero(np.max(np.abs(hand - hand[-1]), axis=1) > 1e-7)
    start = int(moving[-1]) + 1 if moving.size else 0
    duration = max(dt, min(float(cfg.force_ramp_s), max(dt, (len(hand) - 1 - start) * dt)))
    t = np.clip((np.arange(len(hand)) - start) * dt / duration, 0.0, 1.0)
    # 若阶段 2 已施加 F_h（含同时叠加的 F_b），则阶段 3 全程连续保持该合力，避免阶段切换掉力
    if fh > 0.0:
        close_base = np.broadcast_to(close_vec, (len(hand), 3)).copy()
    elif fb > 0.0:
        close_base = (t * t * (3.0 - 2.0 * t))[:, None] * (fb * back_normal)[None, :]
    else:
        close_base = None

    if prim_path:
        massage_base = _build_force_primitive_seq(phases4, normal, back_normal, close_vec, cfg)
    else:
        massage_base = fn_seq[:, None] * normal[None, :] + close_vec[None, :]

    norm_c = float(np.linalg.norm(close_vec))
    latch_dir = (-close_vec / norm_c) if norm_c > 1e-6 else None
    return descend_base, close_base, massage_base, latch_dir


def _dual_sequence(action, frame, cfg, start, phase_activation):
    """Validate the same phase reference for MuJoCo and the mannequin replay."""
    if bool(action.get("palmar")) != bool(frame.get("palmar") and "dual_budget_n" in frame):
        raise ValueError("指腹计划与反馈模式不一致")
    if "dual_budget_n" not in frame:
        return None
    from modules.massage.dual_contact import force_profile
    if ("phase" not in action or "source_sha" not in action
            or str(action["source_sha"]) != frame.get("cycle_sha")):
        raise ValueError("双面技能与当前计划不一致，请重新生成预演")
    if (phase_activation is not None or cfg.desired_normal_force_n != 0.
            or cfg.desired_force_max_n not in (None, 0.)
            or float(getattr(cfg, "desired_back_force_n", 0.0)) != 0.
            or float(getattr(cfg, "desired_hover_force_n", 0.0)) != 0.):
        raise ValueError("双面技能不能叠加单向期望力")
    normals = np.asarray(frame["normals"], float)
    if (normals.shape != (2, 3) or not np.allclose(normals[0], frame["normal_base"])
            or not -.15 < normals[0] @ normals[1] < .94
            or action["phase"].shape != action["stage"].shape):
        raise ValueError("双面技能的法向或相位无效")
    if frame.get("palmar") and not 0 < frame["dual_budget_n"] <= 2.:
        raise ValueError("指腹预演预算必须在 (0, 2] N 内")
    if frame["dual_budget_n"] >= min(cfg.force_limit[:3]):
        raise ValueError("双面期望力预算达到外力上限")
    fd = force_profile(normals, frame["activation"], action["phase"][start:],
                       frame["dual_budget_n"], cfg.dt, cfg.force_ramp_s)
    # position_plan appends a stationary tail. Release the reference during that hold.
    if "period" in action and "repeats" in action:
        elapsed = action["time_s"][start:] - action["time_s"][start]
        tail = elapsed - float(action["period"])*int(action["repeats"])
        span = min(max(cfg.dt, cfg.force_ramp_s), float(tail[-1]))
        if span < cfg.dt:
            raise ValueError("双面技能缺少末端停留段")
        fd *= np.clip(1. - tail / span, 0., 1.)[:, None]
    return fd


def _dual_log(frame):
    if "dual_budget_n" not in frame:
        return {}
    return dict(palmar=bool(frame.get("palmar")), dual_normals=frame["normals"], dual_budget_n=frame["dual_budget_n"],
                cycle_sha=frame["cycle_sha"], demo_activation=frame["activation"])


def _shift_poses(poses, offset_base_m):
    shifted = np.asarray(poses, float).copy()
    shifted[:, :3, 3] += np.asarray(offset_base_m, float).reshape(1, 3)
    return shifted


def _approach_state_path(plan_path):
    return Path(plan_path).parent / "compliant_approach_state.json"


def execute_compliant(
    plan_path,
    gravity_cal_path,
    surface_frame,
    robot_config,
    compliant_cfg: CompliantConfig | None = None,
    *,
    stages="all",
    pause_at_hover=False,
    confirm=input,
    phase_activation=None,
    sleeve_calibration=None,
    sleeve_limit=None,
    record_sleeves=False,
    sleeve_address=None,
    sensor_factory=None,
    devices_fn=None,
    realtime_sleep=True,
):
    """实机执行四阶段柔顺按摩（支持 stages='approach' | 'massage' | 'all'）。"""
    if stages not in ("all", "approach", "massage"):
        raise ValueError("stages 必须为 'all'、'approach' 或 'massage'")
    cfg = CompliantConfig() if compliant_cfg is None else compliant_cfg
    plan_path = Path(plan_path)
    grav = load_gravity_calibration(gravity_cal_path)
    normal = np.asarray(surface_frame["normal_base"], float)
    normal /= float(np.linalg.norm(normal))
    R_task = check_SO3(surface_frame["R_base_task"])

    with np.load(plan_path) as data:
        action = {k: data[k] for k in data.files}
    if "stage" not in action:
        raise ValueError("计划文件缺少四阶段标记 stage，请先用第 4 步生成四阶段计划。")

    stage = action["stage"]
    descend_idx = int(np.flatnonzero(stage == bench.STAGE_DESCEND)[0])
    close_idx = int(np.flatnonzero(stage == bench.STAGE_CLOSE)[0])
    massage_idx = int(np.flatnonzero(stage == bench.STAGE_MASSAGE)[0])

    desired_base = _dual_sequence(action, surface_frame, cfg, massage_idx, phase_activation)
    sleeves = feedback = close_base = None
    if surface_frame.get("palmar"):
        sleeves = bench.PadSleeves(sleeve_calibration, sleeve_limit)
    elif sleeve_calibration is not None or sleeve_limit is not None:
        raise ValueError("仅指腹模式支持逐指闭环")
    if desired_base is not None and (not bool(action.get("live_start")) or stages != "all"):
        raise ValueError("双面技能实机回放需要实时起点和完整四阶段计划")

    kin = RM65Kinematics("RM65-B")
    model = hw.load_model()
    tool_tf = grav["tool_transform"]

    run_dir = plan_path.parent / datetime.now().strftime("compliant_run_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=True)
    state_file = _approach_state_path(plan_path)

    if devices_fn is None:
        devices_fn = hw.devices
    if sensor_factory is None:
        from modules.forcesensor import KunweiForceSensor
        sensor_factory = lambda c: KunweiForceSensor(
            c.serial_port, baudrate=c.sensor_baudrate, timeout=c.sensor_timeout, frequency=c.sensor_frequency
        )

    logs = []
    status = "completed"
    t_offset = 0.0
    filtered_state = None
    contact_offset_base = np.zeros(3)
    back_offset_base = np.zeros(3)
    zero_pose = None
    raw_offset = None
    touch_triggered = False
    touch_force_n = 0.0
    sleeve_recorder = None
    sleeve_rec_baseline = None
    servo_start_ns = None

    with ExitStack() as stack:
        if sleeves is not None:
            sleeves.connect(stack)
        elif record_sleeves:
            sleeve_recorder = bench.Sleeves(address=sleeve_address)
            sleeve_recorder.connect(stack)
            sleeve_rec_baseline = np.median(sleeve_recorder.collect(0.5), axis=0)
            print("TG629-L 指套只读录制已连接，起点空载基线采样完成。", flush=True)
        arm, hand = devices_fn(stack, robot_config, read_only=False)
        if not arm.is_enabled() or tuple(hand.joint_names) != bench.HAND_NAMES:
            raise ValueError("RM65 或 GaiaHand 未就绪")
        hw.prepare_hand(hand, allow_enable=False)
        hand_limits = np.asarray(hand.get_joint_limits(), float)
        cols = hw.check_trajectory(
            action["time_s"], action["qpos"], model, bench.HAND_NAMES, hand_limits
        )
        q_arm_all = action["qpos"][:, cols[0]]
        q_hand_all = action["qpos"][:, cols[1]]

        hand_adapter = None
        if getattr(cfg, "tactile_four_finger_adapt", False):
            if sleeve_recorder is not None and sleeve_rec_baseline is not None:
                def _read_live_top2():
                    if not sleeve_recorder.samples:
                        return np.zeros(5)
                    raw_s = sleeve_recorder.samples[-1][1]
                    return bench.top_two((raw_s - sleeve_rec_baseline)[bench.ORDER])

                hand_adapter = _FourFingerTactileAdapter(_read_live_top2, hand_limits, cfg)
                print(
                    f"已启用四指 20 Hz 实时触觉抓取贴合微调（目标 ΔADC {cfg.tactile_contact_low_adc:g}~{cfg.tactile_contact_high_adc:g}，"
                    f"速率 {cfg.tactile_flex_rate_deg_s:g}°/s，限幅 [{cfg.tactile_flex_min_deg:g}°, +{cfg.tactile_flex_max_deg:g}°]）。",
                    flush=True,
                )
            else:
                print("提示：已开启 tactile_four_finger_adapt，但未连接 TG629-L 指套，本次仅按名义手部轨迹运行。", flush=True)

        if not np.isclose(cfg.dt, hw.ARM_PERIOD):
            raise ValueError("控制周期与实机轨迹时钟不一致")
        if stages in ("all", "massage"):
            # Leave at least one complete hand interval after sending the final target.
            last_hold = q_hand_all[massage_idx - 2 * hw.HAND_STRIDE:massage_idx + 1]
            if (massage_idx - close_idx < 2 * hw.HAND_STRIDE
                    or (massage_idx - close_idx) % hw.HAND_STRIDE
                    or not np.allclose(last_hold, q_hand_all[massage_idx], atol=1e-8)):
                raise ValueError("合拢末端必须保留至少两个静止手部周期用于跟踪检查")
            close_feedback_lead = hw.HAND_STRIDE
            # Reading all 16 axes can take over 100 ms. Start one slot earlier only
            # when the previously transmitted target is already the final hand pose.
            earlier = massage_idx - 3 * hw.HAND_STRIDE
            if earlier >= close_idx and np.allclose(
                    q_hand_all[earlier:massage_idx+1], q_hand_all[massage_idx], atol=1e-8, rtol=0):
                close_feedback_lead = 2 * hw.HAND_STRIDE
        poses, _ = nominal_tcp_trajectory(q_arm_all, kin, tool_tf, cfg.dt)
        phases4 = action["phase"][massage_idx:] if "phase" in action else None
        fn_seq = _build_desired_normal_seq(
            len(poses) - massage_idx, cfg, phases=phases4, phase_activation=phase_activation
        )

        back_normal, hover_dir = _resolve_back_and_hover_dirs(action, surface_frame, R_task, normal)
        descend_base = latch_dir = None
        if sleeves is not None:
            from modules.massage.palmar import Feedback
            feedback = Feedback(surface_frame, sleeves.read)
            close_base = feedback.approach(q_hand_all[close_idx:massage_idx+1], desired_base,
                                           cfg.dt, cfg.force_ramp_s)
        elif desired_base is None:
            descend_base, close_base, desired_base, latch_dir = _build_back_approach_seqs(
                close_idx - descend_idx + 1, q_hand_all[close_idx:massage_idx+1],
                len(poses) - massage_idx, normal, back_normal, hover_dir, fn_seq, cfg,
                phases4=phases4,
            )

        # A full collection can outlast the KWR57 response deadline. Finish
        # before opening the sensor, and restore GC only after sensor cleanup.
        if realtime_sleep and gc.isenabled():
            gc.collect()
            stack.callback(gc.enable)
            gc.disable()

        sensor = sensor_factory(cfg)
        stack.callback(sensor.disconnect)
        sensor.initialize()

        q_actual_arm = np.asarray(hw.stationary_joint(arm), float)
        q_actual_hand = np.asarray(hand.get_joint_positions(), float)

        if stages in ("all", "approach"):
            hw.check_start(q_actual_arm, q_arm_all[0], hw.START_TOLERANCE, "RM65")
            hw.check_start(q_actual_hand, q_hand_all[0], 0.04, "GaiaHand")
            # 空载起点软件置零，并保存 raw_offset + zero_pose 供分格 5.2 无接触重连复用
            zero_pose = kin.forward(q_actual_arm) @ tool_tf
            raw_samples = np.asarray([sensor.read() for _ in range(int(cfg.zero_samples))], float)
            raw_offset = raw_samples.mean(axis=0)
            compensator = ForceCompensator(
                grav["gravity_base"], grav["com_sensor"],
                sensor_to_tcp=grav["sensor_to_tcp"], zero_pose=zero_pose,
            )
            sensor.start_sampling()
            stack.callback(sensor.stop_sampling)
            start_comp = compensator.compensate(sensor.read_async() - raw_offset, zero_pose)
            if np.any(np.abs(start_comp) > np.asarray(cfg.start_force_limit, float)):
                raise RuntimeError(f"置零后启动残余外力超限：{np.round(start_comp, 3).tolist()}")
            print(
                f"六维力空载置零完成（残余外力 {np.round(start_comp[:3], 2).tolist()} N），"
                f"外法向 n̂ = {np.round(normal, 3).tolist()}",
                flush=True,
            )
        else:
            # stages == "massage"：绝不在接触状态下重新置零，直接继承 5.1 空载零点（或退回标定零偏）
            if state_file.is_file():
                saved = json.loads(state_file.read_text(encoding="utf-8"))
                zero_pose = check_SE3(saved["zero_pose"])
                raw_offset = np.asarray(saved["raw_offset"], float)
                contact_offset_base = np.asarray(saved["contact_offset_base"], float)
                print(
                    f"已继承第 5.1 步空载零点与接触高度偏置（法向偏置 "
                    f"{float(contact_offset_base @ normal) * 1000:+.1f} mm）。",
                    flush=True,
                )
            else:
                zero_pose = None
                raw_offset = grav["bias_sensor"].copy()
                contact_offset_base = np.zeros(3)
                print("提示：未找到 5.1 空载零点记录，本次使用重力标定文件中的固定零偏。", flush=True)
            compensator = ForceCompensator(
                grav["gravity_base"], grav["com_sensor"],
                sensor_to_tcp=grav["sensor_to_tcp"], zero_pose=zero_pose,
            )
            sensor.start_sampling()
            stack.callback(sensor.stop_sampling)

        admittance = AdmittanceModel(
            np.eye(4),
            cfg.mass,
            cfg.damping,
            cfg.stiffness_hover,
            cfg.dt,
            velocity_limits=cfg.velocity_limits,
            task_rotation=R_task,
        )

        def read_sensor(_pose, _i):
            if sleeves is not None:
                sleeves.reader.check()
            return sensor.read_async()

        q_cmd = q_actual_arm.copy()

        stream = _ServoStream(stack, logs, len(stage) + 3, cfg.dt, realtime_sleep)

        def send_arm(q_next, _i, deadline):
            arm.servo_joint(q_next, deadline=deadline)

        def segment(stage_id, name, joints, targets, stiffness, **options):
            nonlocal q_cmd, filtered_state, t_offset
            seg = _run_compliant_segment(
                stage_id=stage_id, stage_name=name, q_nom_seq=joints, target_poses=targets,
                stiffness=stiffness, normal_base=normal, kin=kin, tool_tf=tool_tf,
                admittance=admittance, compensator=compensator, command_joint=q_cmd,
                cfg=cfg, read_wrench_fn=read_sensor, send_joint_fn=send_arm,
                filtered_state=filtered_state, raw_offset=raw_offset, stream=stream,
                realtime_sleep=realtime_sleep, t_offset_s=t_offset, **options,
            )
            q_cmd, filtered_state = seg["q_end"], seg["filtered_end"]
            t_offset = stream.count * cfg.dt
            return seg

        print(f"开始柔顺回放 {stages}，共用 {cfg.dt * 1000:g} ms 透传时钟（单帧截止宽限 {max(cfg.dt, float(cfg.servo_deadline_s)) * 1000:g} ms）。", flush=True)
        try:
            servo_start_ns = time.monotonic_ns()
            arm.start_servo(period=cfg.dt, command_only=True)
            servo_active = True
            try:
                if stages in ("all", "approach"):
                    segment(bench.STAGE_HOVER, "过程 1/4 悬停", q_arm_all[:descend_idx+1],
                            poses[:descend_idx+1], cfg.stiffness_hover,
                            collision_force_n=cfg.hover_collision_force_n)
                    if pause_at_hover:
                        arm.end_servo(graceful=True)
                        servo_active = False
                        if confirm("确认净空后按回车继续下降，输入其他中止：").strip():
                            raise RuntimeError("用户在上方悬停处中止执行")
                        q_cmd = np.asarray(hw.stationary_joint(arm), float)
                        hw.check_start(q_cmd, q_arm_all[descend_idx], hw.START_TOLERANCE, "RM65")
                        admittance.reset(np.eye(4))
                        stream.epoch = None
                        arm.start_servo(period=cfg.dt, command_only=True)
                        servo_active = True

                    descent = slice(descend_idx, close_idx+1)
                    seg2 = segment(bench.STAGE_DESCEND, "过程 2/4 柔顺下降", q_arm_all[descent],
                                   poses[descent], cfg.stiffness_descend,
                                   desired_base_seq=descend_base,
                                   touch_stop_force_n=cfg.touch_stop_force_n)
                    touch_triggered = seg2["touch_triggered"]
                    touch_force_n = seg2["touch_force_n"]
                    end_pose = kin.forward(q_cmd) @ tool_tf
                    latch_axis = hover_dir if descend_base is not None else normal
                    delta_n = float((end_pose[:3, 3] - poses[close_idx, :3, 3]) @ latch_axis)
                    if touch_triggered or descend_base is not None:
                        contact_offset_base = delta_n * latch_axis

                if stages in ("all", "massage"):
                    n_close = massage_idx - close_idx + 1
                    hold_pose = kin.forward(q_cmd) @ tool_tf
                    admittance.reset(np.eye(4))
                    segment(bench.STAGE_CLOSE, "过程 3/4 柔顺合拢",
                            np.broadcast_to(q_cmd, (n_close, 6)),
                            np.broadcast_to(hold_pose, (n_close, 4, 4)), cfg.stiffness_close,
                            q_hand_seq=q_hand_all[close_idx:massage_idx+1], hand=hand,
                            hand_adapter=hand_adapter,
                            desired_base_seq=close_base, pad_feedback=feedback,
                            back_stop_force_n=cfg.back_stop_force_n, back_stop_dir=back_normal,
                            close_feedback_lead=close_feedback_lead)
                    poses4 = poses[massage_idx:].copy()
                    if sleeves is not None:
                        sleeves.require_contact()
                        poses4[:, :3, 3] += contact_offset_base
                    elif "dual_budget_n" not in surface_frame:
                        # original 模式：按摩阶段 x_d 直接以合拢结束时的实际位姿为起点叠加名义相对位移 Δx
                        end_p3 = kin.forward(q_cmd) @ tool_tf
                        back_offset_base = end_p3[:3, 3] - hold_pose[:3, 3]
                        total_offset = end_p3[:3, 3] - poses4[0, :3, 3]
                        poses4[:, :3, 3] += total_offset
                        print(f"过程 3/4 结束锚定按摩起点：相对原基元平移 {np.round(total_offset * 1000, 1).tolist()} mm", flush=True)
                    else:
                        poses4[:, :3, 3] += contact_offset_base
                    cur_p4 = kin.forward(q_cmd) @ tool_tf
                    init_def = np.eye(4)
                    init_def[:3, 3] = cur_p4[:3, 3] - poses4[0, :3, 3]
                    init_def[:3, :3] = cur_p4[:3, :3] @ poses4[0, :3, :3].T
                    admittance.reset(init_def)
                    segment(bench.STAGE_MASSAGE, "过程 4/4 柔顺按摩", q_arm_all[massage_idx:],
                            poses4, cfg.stiffness_massage, q_hand_seq=q_hand_all[massage_idx:],
                            hand=hand, hand_adapter=hand_adapter,
                            desired_normal_seq=fn_seq, desired_base_seq=desired_base,
                            pad_feedback=feedback)
                    if stream.pending is not None:
                        stream.pending.result(timeout=0.2)
            finally:
                stream.stopped.set()
                if stream.pending is not None:
                    stream.pending.cancel()
                if servo_active:
                    arm.end_servo(graceful=(sys.exception() is None))

            if stages in ("all", "massage"):
                hw.check_hand_tracking(
                    hand, q_hand_all[-1], 0.12, elapsed=float(action["time_s"][-1]), stage="柔顺按摩终点"
                )
            # Only split runs need disk handoff, after stop confirmation.
            if stages == "approach":
                state_payload = dict(
                    saved_at=datetime.now().isoformat(timespec="seconds"),
                    zero_pose=zero_pose.tolist(), raw_offset=raw_offset.tolist(),
                    contact_offset_base=contact_offset_base.tolist(), delta_normal_mm=delta_n * 1000,
                    touch_triggered=bool(touch_triggered), touch_force_n=float(touch_force_n),
                    arm_end_joint=q_cmd.tolist(), normal_base=normal.tolist(), R_base_task=R_task.tolist(),
                )
                state_file.write_text(json.dumps(state_payload, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
        except BaseException as exc:
            status = repr(exc)
            raise
        finally:
            merged = _concat_logs(logs)
            merged.update(stream.trace())
            if feedback is not None:
                merged.update(feedback.result())
                samples = list(sleeves.reader.samples)
                merged.update(sleeve_received_ns=np.array([s[0] for s in samples]),
                              sleeve_raw_adc=np.array([s[1] for s in samples]),
                              sleeve_baseline=sleeves.zero, sleeve_limit=sleeves.limit,
                              sleeve_order=bench.ORDER, sleeve_floor=sleeves.floor, sleeve_scale=sleeves.scale)
            elif sleeve_recorder is not None and sleeve_recorder.samples:
                samples = list(sleeve_recorder.samples)
                merged.update(
                    sleeve_received_ns=np.array([s[0] for s in samples], dtype=np.int64),
                    sleeve_raw_adc=np.array([s[1] for s in samples]),
                    sleeve_baseline=sleeve_rec_baseline,
                    sleeve_order=bench.ORDER,
                )
            if servo_start_ns is not None:
                merged["sleeve_servo_start_ns"] = np.int64(servo_start_ns)
            np.savez_compressed(
                run_dir / "compliant_run.npz",
                **merged,
                **_dual_log(surface_frame),
                normal_base=normal,
                R_base_task=R_task,
                contact_offset_base=contact_offset_base,
                back_offset_base=back_offset_base,
                touch_triggered=touch_triggered,
                touch_force_n=touch_force_n,
                status=status,
                stages=stages,
                config_json=json.dumps(asdict(cfg), ensure_ascii=False),
            )
            print(f"柔顺执行记录已保存：{run_dir / 'compliant_run.npz'}（状态：{status}）", flush=True)

    return run_dir


def simulate_compliant_dry_run(
    plan_path,
    surface_frame,
    compliant_cfg: CompliantConfig | None = None,
    *,
    vision_z_error_mm: float = 12.0,
    surface_stiffness_n_m: float = 2000.0,
    surface_damping_n_s_m: float = 20.0,
    phase_activation=None,
    mujoco_contact=False,
):
    """离线肩面仿真预演（可选 MuJoCo 全关节接触）：对比纯位置硬压 vs 四阶段导纳柔顺控制（不连接任何硬件）。"""
    cfg = CompliantConfig() if compliant_cfg is None else compliant_cfg
    normal = np.asarray(surface_frame["normal_base"], float)
    normal /= float(np.linalg.norm(normal))
    R_task = check_SO3(surface_frame["R_base_task"])

    with np.load(plan_path) as data:
        action = {k: data[k] for k in data.files}
    stage = action["stage"]
    descend_idx = int(np.flatnonzero(stage == bench.STAGE_DESCEND)[0])
    close_idx = int(np.flatnonzero(stage == bench.STAGE_CLOSE)[0])
    massage_idx = int(np.flatnonzero(stage == bench.STAGE_MASSAGE)[0])

    desired_base = _dual_sequence(action, surface_frame, cfg, massage_idx, phase_activation)
    if desired_base is not None and not mujoco_contact:
        raise ValueError("双面技能需要 MuJoCo 接触仿真")
    model = hw.load_model()
    arm_cols = hw.addresses(model, hw.ARM_NAMES)
    q_arm_all = action["qpos"][:, arm_cols]
    hand = action["qpos"][:, hw.addresses(model, bench.HAND_NAMES)]
    kin = RM65Kinematics("RM65-B")
    tool_tf = np.eye(4)

    # 2) 四阶段导纳柔顺仿真（使用同一个偏差形式 AdmittanceModel 与 _run_compliant_segment）
    compensator = ForceCompensator(np.zeros(3), np.zeros(3))
    admittance = AdmittanceModel(
        np.eye(4),
        cfg.mass,
        cfg.damping,
        cfg.stiffness_hover,
        cfg.dt,
        velocity_limits=cfg.velocity_limits,
        task_rotation=R_task,
    )

    if mujoco_contact:
        from modules.massage.contact_sim import ContactPlant, make_scene

        if not np.allclose(np.diff(action["time_s"]), cfg.dt):
            raise ValueError("计划与导纳控制周期不一致")
        sim_model, _, xml = make_scene(surface_frame, vision_z_error_mm)
        q = action["qpos"]
        if sim_model.nq != model.nq or any(
            sim_model.joint(i).name != model.joint(i).name for i in range(model.njnt)
        ):
            raise ValueError("仿真模型与轨迹关节顺序不一致")
        hand = q[:, hw.addresses(model, bench.HAND_NAMES)]
        plant = ContactPlant(sim_model, q[0], cfg.dt, surface_frame.get("normals"))
        virtual_sensor = plant.read

        def sender(start, move_hand=False):
            def send(arm, i, _deadline):
                cmd = hand[start + i] if move_hand and i % hw.HAND_STRIDE == 0 else None
                plant.advance(arm, cmd)
            return send
    else:
        poses_all, _ = nominal_tcp_trajectory(q_arm_all, kin, tool_tf, cfg.dt)
        # 模拟视觉高度偏差：真实肩面比规划基元起点沿外法向高出 vision_z_error_mm
        nominal_contact_p = poses_all[close_idx, :3, 3]
        true_surface_p = nominal_contact_p + (float(vision_z_error_mm) / 1000.0) * normal

        # 1) 纯位置回放的理论硬压接触力
        penetration_pos = np.maximum(0.0, (true_surface_p[None] - poses_all[:, :3, 3]) @ normal)
        rigid_normal_force_n = penetration_pos * float(surface_stiffness_n_m)

        prev_pos = [poses_all[0, :3, 3].copy()]

        def virtual_sensor(pose, _i):
            pen = float((true_surface_p - pose[:3, 3]) @ normal)
            vel_n = float(((pose[:3, 3] - prev_pos[0]) / cfg.dt) @ normal)
            prev_pos[0] = pose[:3, 3].copy()
            if pen <= 0.0:
                return np.zeros(6)
            fn = max(0.0, pen * float(surface_stiffness_n_m) - vel_n * float(surface_damping_n_s_m))
            f_base = fn * normal
            # 转回传感器/TCP 局部表达，让 ForceCompensator.compensate 再转回 Base（完整走通补偿管线）
            f_local = pose[:3, :3].T @ f_base
            return np.r_[f_local, np.zeros(3)]

        def sender(start, move_hand=False):
            return lambda *_: None

    logs = []
    q_cmd = q_arm_all[0].copy()
    filtered = None
    t_off = 0.0

    # Stage 1: Hover
    q1 = q_arm_all[: descend_idx + 1]
    p1, _ = nominal_tcp_trajectory(q1, kin, tool_tf, cfg.dt)
    s1 = _run_compliant_segment(
        stage_id=bench.STAGE_HOVER, stage_name="仿真 1/4 悬停",
        q_nom_seq=q1, target_poses=p1, stiffness=cfg.stiffness_hover,
        normal_base=normal, kin=kin, tool_tf=tool_tf,
        admittance=admittance, compensator=compensator,
        command_joint=q_cmd, cfg=cfg, read_wrench_fn=virtual_sensor, send_joint_fn=sender(0),
        filtered_state=filtered, collision_force_n=cfg.hover_collision_force_n,
        realtime_sleep=False, t_offset_s=t_off,
    )
    logs.append(s1)
    q_cmd, filtered, t_off = s1["q_end"], s1["filtered_end"], float(s1["time_s"][-1] + cfg.dt)

    feedback = descend_base = close_base = latch_dir = None
    back_normal, hover_dir = _resolve_back_and_hover_dirs(action, surface_frame, R_task, normal)
    back_offset_base = np.zeros(3)
    phases4 = action["phase"][massage_idx:] if "phase" in action else None
    fn_seq = _build_desired_normal_seq(len(q_arm_all) - massage_idx, cfg, phases=phases4, phase_activation=phase_activation)
    if desired_base is not None and surface_frame.get("palmar"):
        from modules.massage.palmar import Feedback
        # Normalize actual per-digit loads, including any unintended link loads.
        feedback = Feedback(surface_frame, lambda: plant.loads / surface_frame["dual_budget_n"])
        close_base = feedback.approach(hand[close_idx:massage_idx+1], desired_base, cfg.dt, cfg.force_ramp_s)
    elif desired_base is None:
        descend_base, close_base, desired_base, latch_dir = _build_back_approach_seqs(
            close_idx - descend_idx + 1, hand[close_idx:massage_idx+1],
            len(q_arm_all) - massage_idx, normal, back_normal, hover_dir, fn_seq, cfg,
            phases4=phases4,
        )

    # Stage 2: Descend with touch-stop
    q2 = q_arm_all[descend_idx : close_idx + 1]
    p2, _ = nominal_tcp_trajectory(q2, kin, tool_tf, cfg.dt)
    s2 = _run_compliant_segment(
        stage_id=bench.STAGE_DESCEND, stage_name="仿真 2/4 柔顺下降",
        q_nom_seq=q2, target_poses=p2, stiffness=cfg.stiffness_descend,
        normal_base=normal, kin=kin, tool_tf=tool_tf,
        admittance=admittance, compensator=compensator,
        command_joint=q_cmd, cfg=cfg, read_wrench_fn=virtual_sensor, send_joint_fn=sender(descend_idx),
        desired_base_seq=descend_base,
        filtered_state=filtered, touch_stop_force_n=cfg.touch_stop_force_n,
        realtime_sleep=False, t_offset_s=t_off,
    )
    if mujoco_contact and s2["touch_triggered"]:
        # Touch ends the segment before send_joint_fn. Simulate a hold tick.
        plant.advance(s2["q_end"], None)
    logs.append(s2)
    q_cmd, filtered, t_off = s2["q_end"], s2["filtered_end"], float(s2["time_s"][-1] + cfg.dt)
    latch_axis = hover_dir if descend_base is not None else normal
    delta_n = float(((kin.forward(q_cmd) @ tool_tf)[:3, 3] - p2[-1, :3, 3]) @ latch_axis)
    contact_offset_base = delta_n * latch_axis if (s2["touch_triggered"] or descend_base is not None) else np.zeros(3)

    # Stage 3: Close
    n3 = massage_idx - close_idx + 1
    p3 = np.repeat((kin.forward(q_cmd) @ tool_tf)[None], n3, axis=0)
    q3 = np.repeat(q_cmd[None], n3, axis=0)
    admittance.reset(np.eye(4))
    s3 = _run_compliant_segment(
        stage_id=bench.STAGE_CLOSE, stage_name="仿真 3/4 柔顺合拢",
        q_nom_seq=q3, target_poses=p3, stiffness=cfg.stiffness_close,
        normal_base=normal, kin=kin, tool_tf=tool_tf,
        admittance=admittance, compensator=compensator,
        command_joint=q_cmd, cfg=cfg, read_wrench_fn=virtual_sensor, send_joint_fn=sender(close_idx, True),
        desired_base_seq=close_base, pad_feedback=feedback,
        q_hand_seq=hand[close_idx:massage_idx+1],
        back_stop_force_n=cfg.back_stop_force_n, back_stop_dir=back_normal,
        filtered_state=filtered, realtime_sleep=False, t_offset_s=t_off,
    )
    if mujoco_contact and s3.get("back_triggered"):
        plant.advance(s3["q_end"], None)
    logs.append(s3)
    q_cmd, filtered, t_off = s3["q_end"], s3["filtered_end"], float(s3["time_s"][-1] + cfg.dt)
    # Stage 4: Massage
    q4 = q_arm_all[massage_idx:]
    p4_raw, _ = nominal_tcp_trajectory(q4, kin, tool_tf, cfg.dt)
    if feedback is None and "dual_budget_n" not in surface_frame:
        end_p3 = kin.forward(q_cmd) @ tool_tf
        back_offset_base = end_p3[:3, 3] - p3[0, :3, 3]
        p4 = _shift_poses(p4_raw, end_p3[:3, 3] - p4_raw[0, :3, 3])
    else:
        p4 = _shift_poses(p4_raw, contact_offset_base)
    cur_p4 = kin.forward(q_cmd) @ tool_tf
    init_def = np.eye(4)
    init_def[:3, 3] = cur_p4[:3, 3] - p4[0, :3, 3]
    init_def[:3, :3] = cur_p4[:3, :3] @ p4[0, :3, :3].T
    admittance.reset(init_def)
    s4 = _run_compliant_segment(
        stage_id=bench.STAGE_MASSAGE, stage_name="仿真 4/4 柔顺按摩",
        q_nom_seq=q4, target_poses=p4, stiffness=cfg.stiffness_massage,
        normal_base=normal, kin=kin, tool_tf=tool_tf,
        admittance=admittance, compensator=compensator,
        command_joint=q_cmd, cfg=cfg, read_wrench_fn=virtual_sensor, send_joint_fn=sender(massage_idx, True),
        pad_feedback=feedback,
        filtered_state=filtered, desired_normal_seq=fn_seq, desired_base_seq=desired_base,
        realtime_sleep=False, t_offset_s=t_off,
    )
    logs.append(s4)

    merged = _concat_logs(logs)
    merged.update(
        **_dual_log(surface_frame),
        normal_base=normal,
        R_base_task=R_task,
        contact_offset_base=contact_offset_base,
        back_offset_base=back_offset_base,
        touch_triggered=s2["touch_triggered"],
        touch_force_n=s2["touch_force_n"],
        vision_z_error_mm=float(vision_z_error_mm),
        compliant_peak_force_n=float(merged["normal_force_n"].max()),
    )
    if mujoco_contact:
        if feedback is not None:
            merged.update(feedback.result())
        merged.update(plant.result())
        merged["scene_xml"] = xml
        merged["contact_normal_n"] = merged["contact_wrench"][:, :3] @ normal
        merged["compliant_peak_force_n"] = float(merged["contact_normal_n"].max())
        baseline = ContactPlant(sim_model, q[0], cfg.dt)
        loads = []
        for i, arm in enumerate(q_arm_all):
            baseline.advance(arm, hand[i] if i % hw.HAND_STRIDE == 0 else None)
            loads.append(baseline.wrench[:3] @ normal)
        merged["rigid_normal_force_n"] = np.asarray(loads)
        merged["rigid_peak_force_n"] = float(np.max(loads))
    else:
        merged["rigid_peak_force_n"] = float(rigid_normal_force_n.max())
    return merged


def plot_compliant_run(log, *, title="柔顺按摩六维力与轨迹退让监控"):
    """绘制法向接触力、三轴外力、任务系法向/切向柔顺偏移。"""
    import matplotlib.pyplot as plt

    t = np.asarray(log["time_s"], float)
    if len(t) == 0:
        print("无可绘制的记录帧。")
        return None
    st = np.asarray(log["stage"], str)
    comp = np.asarray(log["compensated_wrench"], float)
    des = np.asarray(log["desired_wrench"], float)
    fn = np.asarray(log["normal_force_n"], float)
    normal = np.asarray(log["normal_base"], float)
    R_task = np.asarray(log["R_base_task"], float)
    des_fn = des[:, :3] @ normal
    delta_base = np.asarray(log["command_pos_m"], float) - np.asarray(log["target_pos_m"], float)
    delta_task_mm = (delta_base @ R_task) * 1000.0

    stage_colors = {
        bench.STAGE_HOVER: ("#80aadb", "1.悬停"),
        bench.STAGE_DESCEND: ("#6ec2a7", "2.下降"),
        bench.STAGE_CLOSE: ("#eeb951", "3.合拢"),
        bench.STAGE_MASSAGE: ("#f4a261", "4.按摩"),
    }

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.0), sharex=True, layout="constrained")
    for ax in axes:
        for sid, (color, _) in stage_colors.items():
            mask = st == sid
            if mask.any():
                idx = np.flatnonzero(mask)
                ax.axvspan(t[idx[0]], t[idx[-1]], color=color, alpha=0.14)

    if "contact_normal_n" in log:
        axes[0].plot(t, log["contact_normal_n"], color="#64748b", lw=1, label="仿真接触力")
    axes[0].plot(t, fn, lw=2.0, color="#dc2626", label="滤波后法向力 Fe,n")
    axes[0].plot(t, des_fn, "--", lw=1.6, color="#16a34a", label="期望法向力 Fd,n")
    axes[0].set(ylabel="Normal Force (N)", title=title)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right")

    axes[1].plot(t, comp[:, 0], label="Fx (Base)")
    axes[1].plot(t, comp[:, 1], label="Fy (Base)")
    axes[1].plot(t, comp[:, 2], label="Fz (Base)")
    axes[1].set(ylabel="Base Force (N)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(ncol=3, loc="upper right")

    axes[2].plot(t, delta_task_mm[:, 0], label="切向 X 退让 (mm)")
    axes[2].plot(t, delta_task_mm[:, 1], label="切向 Y 退让 (mm)")
    axes[2].plot(t, delta_task_mm[:, 2], lw=2.0, label="法向 Z 退让 (mm)")
    axes[2].set(xlabel="Time (s)", ylabel="Compliant Offset (mm)")
    axes[2].grid(alpha=0.25)
    axes[2].legend(ncol=3, loc="upper right")
    plt.show()
    return fig
