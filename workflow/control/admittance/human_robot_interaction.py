"""固定 M/D、K=0 的六自由度导纳拖动；运行参数直接在 main() 开头修改。

流程：按需使能 -> MoveJ 到初始关节位置 -> 等待到位后软件置零 -> 200Hz 导纳透传。
退出时安全停止、断开连接并原子保存 NPZ 实验记录（含完整的五阶段周期耗时拆解）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# 必须在导入 numpy/scipy 之前锁定底层数学库为单线程，防止小矩阵多线程同步引发偶发卡顿
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from dataclasses import dataclass
from datetime import datetime
import gc
import json
import logging
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

from modules.algorithm.admittance_controller import AdmittanceController
from modules.algorithm.force_compensation import ForceCompensator
from modules.algorithm.geometry import check_SE3, euler_to_SO3
from modules.algorithm.kinematics import RM65Kinematics
from modules.forcesensor import KunweiForceSensor
from modules.robot_arm import RealManRobotArm
from workflow.control.admittance.interaction_config import DEFAULT_CONFIG, ROOT, InteractionConfig, load_config

logger = logging.getLogger(__name__)

# NPZ 数据字段定义：stage1 ~ stage5 五个阶段耗时首尾相接，相加等于 cycle_total_s (目标约 5 ms)
RECORD_SHAPES = {
    'time': (),
    'sample_time': (),
    'interval': (),
    'actual_joint': (6,),
    'actual_pose': (4, 4),
    'command_joint': (6,),
    'command_pose': (4, 4),
    'raw_wrench': (6,),
    'compensated_wrench': (6,),
    'applied_wrench': (6,),
    'velocity': (6,),
    'joint_velocity': (6,),
    'command_sent': (),
    # 完整周期五阶段耗时拆解（单位：秒）
    'stage1_read_s': (),         # ① 读力缓存 + 读关节角 + 正运动学
    'stage2_force_check_s': (),  # ② 重力/坐标力补偿 + 安全范围与跟踪检查
    'stage3_admittance_s': (),   # ③ 导纳方程 + 雅可比求解（经过时间）
    'admittance_cpu_s': (),      #    └─ 导纳阶段纯线程 CPU 时间（对比排查系统抢占）
    'admittance_gc': (),         #    └─ 导纳阶段是否触发了 GC (1.0/0.0)
    'stage4_servo_s': (),        # ④ 传感器健康检查 + CANFD 下发 + 日志节流
    'stage5_sleep_s': (),        # ⑤ 周期剩余时间休眠 (sleep)
    'cycle_work_s': (),          # 工作总耗时 = stage1 + stage2 + stage3 + stage4
    'cycle_total_s': (),         # 完整周期总耗时 = cycle_work_s + stage5 (目标 ≈ dt = 0.005 s)
}


@dataclass
class LoopState:
    """主循环运行时状态上下文。"""
    actual_joint: np.ndarray
    command_joint: np.ndarray
    command_pose: np.ndarray
    start_pose: np.ndarray
    start_time: float
    due_time: float
    previous_sample_time: float
    last_report_time: float


# ==================== 运动学与安全检查工具函数 ====================

def pose_difference(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    first, second = check_SE3(first), check_SE3(second)
    pos_err = float(np.linalg.norm(first[:3, 3] - second[:3, 3]))
    rot_err = float(Rotation.from_matrix(first[:3, :3] @ second[:3, :3].T).magnitude())
    return pos_err, rot_err


def build_controller(config: InteractionConfig, joint: np.ndarray) -> AdmittanceController:
    model = RM65Kinematics(config.model)
    initial_pose = model.forward(joint) @ config.tool_transform
    controller = AdmittanceController(
        model, initial_pose, config.mass, config.damping, np.zeros(6), config.dt,
        tool_transform=config.tool_transform,
        velocity_limits=config.velocity_limit,
        max_joint_speed=config.max_joint_speed,
    )
    # 启动前预检：验证目标关节限位、雅可比条件数与求解器
    controller.step(joint, np.zeros(6), initial_pose)
    return controller


def check_motion_range(config: InteractionConfig, pose: np.ndarray, start_pose: np.ndarray) -> None:
    position, rotation = pose_difference(pose, start_pose)
    if position > config.max_translation or rotation > config.max_rotation:
        raise RuntimeError(f'相对起点的位移/转角超限：{position:.6f} m，{rotation:.6f} rad')


def check_tracking(config: InteractionConfig, actual_joint: np.ndarray, command_joint: np.ndarray,
                   actual_pose: np.ndarray, command_pose: np.ndarray) -> None:
    position, rotation = pose_difference(actual_pose, command_pose)
    if (np.any(np.abs(actual_joint - command_joint) > config.tracking_joint)
            or position > config.tracking_position
            or rotation > config.tracking_rotation):
        raise RuntimeError('实际关节/TCP 与上一条已下发指令的跟踪偏差超限')


def prepare_wrench(config: InteractionConfig, compensator: ForceCompensator,
                   raw: np.ndarray, actual_pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wrench = compensator.compensate(raw, actual_pose)
    if np.any(np.abs(wrench) > config.force_limit):
        raise RuntimeError(f'补偿后的六维外力超限：{wrench}')
    applied = np.sign(wrench) * np.maximum(np.abs(wrench) - config.deadband, 0.)
    if config.mode == 'translation':
        applied[3:] = 0.
    return wrench, applied


# ==================== 设备初始化、单步循环与退出清理 ====================

def _setup_hardware_and_zero(config: InteractionConfig, controller: AdmittanceController,
                             initial_joint: np.ndarray, initial_pose: np.ndarray,
                             use_command_joint: bool) -> tuple[RealManRobotArm, KunweiForceSensor, ForceCompensator, np.ndarray]:
    """连接设备、校验运动学一致性、MoveJ 到初始位并完成力传感器置零。"""
    robot = RealManRobotArm(
        config.robot_ip, model=config.model, tool_name=config.tool_name,
        work_frame_name=config.work_frame_name, port=config.robot_port,
    )
    sensor = KunweiForceSensor(
        config.serial_port, baudrate=config.sensor_baudrate,
        timeout=config.sensor_timeout, frequency=config.sensor_frequency,
    )
    robot.connect()

    # 1. 校验当前实体工具位姿与运动学模型是否一致
    current_joint = np.array(robot.get_joint())
    model_pos_err, model_rot_err = pose_difference(controller.forward(current_joint), robot.get_pose())
    if model_pos_err > config.model_position_tolerance or model_rot_err > config.model_rotation_tolerance:
        raise RuntimeError('当前控制器 TCP 与模型/工具变换不一致，未使能或进入 Servo')

    # 2. 按需使能并 MoveJ 到实验起点
    if not robot.is_enabled():
        robot.enable()
    logger.info('MoveJ 初始定位：速度 %d%%，目标关节角(deg)=%s',
                config.initial_move_velocity, np.rad2deg(initial_joint))
    robot.move_joint(initial_joint, tcp_pose=initial_pose, move_velocity=config.initial_move_velocity)

    logger.info('MoveJ 返回，等待 %.1f s 后检查到位；请保持无额外接触', config.settle_time)
    time.sleep(config.settle_time)

    # 3. 校验到位精度
    joint_before_zero = np.array(robot.get_joint())
    actual_pose = robot.get_pose()
    pos_err, rot_err = pose_difference(initial_pose, actual_pose)
    joint_err_deg = np.abs(np.rad2deg(joint_before_zero - initial_joint))
    if (np.any(joint_err_deg > config.initial_joint_tolerance_deg)
            or pos_err > config.model_position_tolerance
            or rot_err > config.model_rotation_tolerance):
        raise RuntimeError(
            f'初始 MoveJ 未到位：关节最大偏差 {joint_err_deg.max():.6f} deg，'
            f'TCP 偏差 {pos_err:.6f} m / {rot_err:.6f} rad'
        )

    # 4. 传感器软件置零并检查静止期间是否发生位移
    logger.info('初始位置校验通过，正在采集 %d 帧软件置零', config.zero_samples)
    zero_pose = controller.forward(joint_before_zero)
    sensor.initialize()
    sensor.zero(sample_count=config.zero_samples)
    joint_after_zero = np.array(robot.get_joint())
    if np.any(np.abs(joint_after_zero - joint_before_zero) > config.zero_joint_tolerance):
        raise RuntimeError('传感器置零期间关节发生移动，未进入 Servo')

    # 5. 启动力采样与零点残余外力检查
    compensator = ForceCompensator(
        config.gravity_base, config.com_sensor,
        sensor_to_tcp=config.sensor_to_tcp, zero_pose=zero_pose,
    )
    sensor.start_sampling()
    wrench, _ = prepare_wrench(config, compensator, sensor.read_async(), zero_pose)
    if np.any(np.abs(wrench) > config.start_force_limit):
        raise RuntimeError(f'置零后启动残余外力超限：{wrench}')
    sensor.check_health()

    # 6. 开启 CANFD 透传会话
    robot.start_servo(
        period=config.dt,
        realtime=config.robot_realtime_feedback,
        tcp_feedback=not config.robot_realtime_feedback and not use_command_joint,
        command_only=use_command_joint,
        feedback_ip=config.robot_feedback_ip,
        feedback_port=config.robot_feedback_port,
        feedback_max_age=config.robot_feedback_max_age,
        feedback_timeout=config.robot_feedback_timeout,
        position_tolerance=config.model_position_tolerance,
        rotation_tolerance=config.model_rotation_tolerance,
    )
    return robot, sensor, compensator, zero_pose


def _execute_control_cycle(config: InteractionConfig, robot: RealManRobotArm,
                           sensor: KunweiForceSensor, controller: AdmittanceController,
                           compensator: ForceCompensator, state: LoopState,
                           use_command_joint: bool) -> dict:
    """执行单个控制周期（5 个首尾相接的计时阶段，总和 ≈ dt）。"""
    t0 = time.perf_counter()

    # 周期间隔超限保护
    if t0 - state.previous_sample_time > config.max_cycle_time:
        raise RuntimeError(f'控制采样间隔超过 max_cycle_time ({(t0 - state.previous_sample_time)*1000:.2f} ms)')

    # -------------------- 阶段 1：读取力缓存 + 获取关节角 + 正运动学 --------------------
    raw_wrench = sensor.read_async()
    actual_joint = state.command_joint.copy() if use_command_joint else np.array(robot.get_joint())
    actual_pose = controller.forward(actual_joint)
    t1 = time.perf_counter()

    # 预创建记录行，即使后续阶段抛出异常也能保留已测得的耗时
    row = dict(
        time=t0 - state.start_time,
        sample_time=t0,
        interval=t0 - state.previous_sample_time,
        actual_joint=actual_joint.copy(),
        actual_pose=actual_pose.copy(),
        command_joint=state.command_joint.copy(),
        command_pose=state.command_pose.copy(),
        raw_wrench=raw_wrench.copy(),
        compensated_wrench=np.full(6, np.nan),
        applied_wrench=np.full(6, np.nan),
        velocity=np.full(6, np.nan),
        joint_velocity=np.full(6, np.nan),
        command_sent=False,
        stage1_read_s=t1 - t0,
        stage2_force_check_s=np.nan,
        stage3_admittance_s=np.nan,
        admittance_cpu_s=np.nan,
        admittance_gc=0.0,
        stage4_servo_s=np.nan,
        stage5_sleep_s=0.0,
        cycle_work_s=np.nan,
        cycle_total_s=np.nan,
    )
    state.previous_sample_time = t0

    try:
        # -------------------- 阶段 2：安全范围/跟踪检查 + 力坐标变换与补偿 --------------------
        check_motion_range(config, actual_pose, state.start_pose)
        if not use_command_joint:
            check_tracking(config, actual_joint, state.command_joint, actual_pose, state.command_pose)
        compensated_wrench, applied_wrench = prepare_wrench(config, compensator, raw_wrench, actual_pose)
        row['compensated_wrench'] = compensated_wrench.copy()
        row['applied_wrench'] = applied_wrench.copy()
        t2 = time.perf_counter()
        row['stage2_force_check_s'] = t2 - t1

        # -------------------- 阶段 3：导纳方程求解 + 雅可比求关节速度 --------------------
        gc_before = gc.get_count()
        cpu_started = time.thread_time()
        result = controller.step(state.command_joint, applied_wrench, state.start_pose)
        t3 = time.perf_counter()
        row['admittance_cpu_s'] = time.thread_time() - cpu_started
        row['stage3_admittance_s'] = t3 - t2
        row['admittance_gc'] = float(any(a < b for a, b in zip(gc.get_count(), gc_before)))

        # 目标位姿安全检查并更新记录
        check_motion_range(config, result.command_pose, state.start_pose)
        row.update(
            command_joint=result.joint.copy(),
            command_pose=result.command_pose.copy(),
            velocity=result.velocity.copy(),
            joint_velocity=result.joint_velocity.copy(),
        )

        # -------------------- 阶段 4：健康检查 + 下发 CANFD 透传指令 --------------------
        sensor.check_health()
        if time.perf_counter() - t0 > config.max_cycle_time:
            raise RuntimeError('下发前读取/计算耗时超过 max_cycle_time，本步未下发')

        robot.servo_joint(result.joint, deadline=t0 + config.max_cycle_time)
        row['command_sent'] = True
        state.actual_joint = actual_joint
        state.command_joint = result.joint.copy()
        state.command_pose = result.command_pose.copy()

        t4 = time.perf_counter()
        row['stage4_servo_s'] = t4 - t3
        row['cycle_work_s'] = t4 - t0

        if t4 - t0 > config.max_cycle_time:
            raise RuntimeError('下发后周期工作耗时超过 max_cycle_time')

        # -------------------- 阶段 5：休眠补齐至目标周期 dt (5 ms) --------------------
        state.due_time = max(state.due_time + config.dt, t4)
        sleep_target = min(state.due_time, state.start_time + config.duration)
        remaining = sleep_target - time.perf_counter()
        if remaining > 0.0:
            time.sleep(remaining)

        t5 = time.perf_counter()
        row['stage5_sleep_s'] = t5 - t4
        row['cycle_total_s'] = t5 - t0

        # 每秒打印一次状态摘要
        if t5 - state.last_report_time >= 1.0:
            logger.info(
                't=%.2f s | 外力=%s | %s(m)=%s | 工作=%.2f ms + 休眠=%.2f ms = 总计=%.2f ms',
                t5 - state.start_time,
                np.array2string(applied_wrench, precision=2),
                '预计位置' if use_command_joint else '实测位置',
                np.array2string(actual_pose[:3, 3], precision=4),
                row['cycle_work_s'] * 1000,
                row['stage5_sleep_s'] * 1000,
                row['cycle_total_s'] * 1000,
            )
            state.last_report_time = t5

    except BaseException:
        # 异常中断时补记当前已消耗的工作时间
        if np.isnan(row['cycle_work_s']):
            row['cycle_work_s'] = time.perf_counter() - t0
            row['cycle_total_s'] = row['cycle_work_s']
        raise

    return row


def _print_timing_report(records: list[dict]) -> None:
    """运行结束后打印统计摘要与逐帧耗时拆解（目标周期约 5 ms）。"""
    if not records:
        return
    work_ms = np.array([r['cycle_work_s'] * 1000 for r in records if not np.isnan(r['cycle_work_s'])])
    total_ms = np.array([r['cycle_total_s'] * 1000 for r in records if not np.isnan(r['cycle_total_s'])])
    adm_ms = np.array([r['stage3_admittance_s'] * 1000 for r in records if not np.isnan(r['stage3_admittance_s'])])

    if len(total_ms) > 0:
        logger.info(
            '=== 周期耗时统计（共 %d 帧）===\n'
            '总周期 (工作+休眠): 中位数=%.3f ms | P99=%.3f ms | 最大=%.3f ms\n'
            '工作耗时 (stage1~4): 中位数=%.3f ms | P99=%.3f ms | 最大=%.3f ms\n'
            '导纳求解 (stage3)  : 中位数=%.3f ms | P99=%.3f ms | 最大=%.3f ms',
            len(records),
            np.median(total_ms), np.percentile(total_ms, 99), np.max(total_ms),
            np.median(work_ms), np.percentile(work_ms, 99), np.max(work_ms),
            np.median(adm_ms), np.percentile(adm_ms, 99), np.max(adm_ms),
        )

    logger.info('逐帧五阶段耗时明细（①读数 + ②力/检查 + ③导纳 + ④下发 + ⑤休眠 = 总计）：')
    for idx, r in enumerate(records, 1):
        logger.info(
            '[帧%04d] ①%.2f + ②%.2f + ③%.2f(CPU %.2f) + ④%.2f + ⑤%.2f = 总计 %.2f ms | %s',
            idx,
            r['stage1_read_s'] * 1000,
            r['stage2_force_check_s'] * 1000,
            r['stage3_admittance_s'] * 1000,
            r['admittance_cpu_s'] * 1000,
            r['stage4_servo_s'] * 1000,
            r['stage5_sleep_s'] * 1000,
            r['cycle_total_s'] * 1000,
            '已发送' if r['command_sent'] else '未发送',
        )


def save_run(path: str | Path, records: list[dict], config: InteractionConfig,
             zero_pose: np.ndarray | None, status: str, *, use_command_joint: bool = False) -> None:
    """校验临时 NPZ 后原子发布，不覆盖已有记录。"""
    path = Path(path)
    arrays = {
        key: np.asarray([row[key] for row in records],
                        dtype=bool if key == 'command_sent' else float).reshape((-1, *shape))
        for key, shape in RECORD_SHAPES.items()
    }
    metadata = dict(
        schema_version=2,
        execution_mode='fixed_admittance_interaction',
        status=status,
        equation='M*v_dot+D*v=F_external; K=0; desired_wrench=0; feedforward_wrench=0',
        config=config.as_dict(),
        zero_pose=None if zero_pose is None else zero_pose.tolist(),
        stiffness=[0.] * 6,
        use_command_joint=use_command_joint,
        units=dict(joint='rad', position='m', wrench='N,N*m', velocity='m/s,rad/s', time='s'),
    )
    arrays['metadata_json'] = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.stem + '.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        with np.load(temporary, allow_pickle=False) as archive:
            for key in arrays:
                archive[key]
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    logger.info('已保存 %d 帧：%s', len(records), path)


# ==================== 主流程入口 ====================

def run_interaction(config: InteractionConfig, output: str | Path, *,
                    print_stage_timing: bool = False, use_command_joint: bool = False) -> Path:
    if not isinstance(use_command_joint, bool):
        raise ValueError('use_command_joint 必须为 bool')
    if use_command_joint and config.robot_realtime_feedback:
        raise ValueError('指令角模式不能同时启用 UDP 实时反馈')
    output = Path(output)
    if output.suffix != '.npz' or output.exists():
        raise ValueError('output 必须为尚不存在的 .npz 文件')
    if config.tool_name is None:
        raise ValueError('实际控制必须指定当前工具坐标系名称 tool_name')

    robot = sensor = None
    records, zero_pose, active_error = [], None, None
    status = 'initializing'

    try:
        initial_joint = config.initial_joint_rad.copy()
        controller = build_controller(config, initial_joint)
        initial_pose = controller.forward(initial_joint)

        robot, sensor, compensator, zero_pose = _setup_hardware_and_zero(
            config, controller, initial_joint, initial_pose, use_command_joint
        )

        start_pose = controller.forward(initial_joint)
        controller.reset(start_pose)
        now = time.perf_counter()
        state = LoopState(
            actual_joint=initial_joint.copy(),
            command_joint=initial_joint.copy(),
            command_pose=start_pose.copy(),
            start_pose=start_pose.copy(),
            start_time=now,
            due_time=now,
            previous_sample_time=now,
            last_report_time=now,
        )

        logger.info(
            '固定参数导纳开始：模式=%s | 反馈=%s | 目标周期=%.1f ms (%.0f Hz) | Ctrl+C 停止',
            config.mode,
            '指令角(无实测)' if use_command_joint else ('UDP' if config.robot_realtime_feedback else 'TCP关节角'),
            config.dt * 1000,
            1.0 / config.dt,
        )
        status = 'running'

        # 控制循环期间禁用自动 GC，防止积累数千帧后突然触发全量垃圾回收导致单帧尖峰
        gc.collect()
        gc.disable()
        try:
            while time.perf_counter() - state.start_time < config.duration:
                row = _execute_control_cycle(
                    config, robot, sensor, controller, compensator, state, use_command_joint
                )
                records.append(row)
        finally:
            gc.enable()

        sensor.check_health()
        status = 'completed'

    except KeyboardInterrupt as exc:
        active_error, status = exc, 'interrupted'
        logger.info('用户中断，正在停止并保存记录')
    except BaseException as exc:
        active_error, status = exc, f'failed: {type(exc).__name__}: {exc}'
        raise
    finally:
        failures = []

        def cleanup(label: str, action) -> None:
            try:
                action()
            except Exception as exc:
                failures.append(exc)
                logger.exception('%s失败', label)

        if robot is not None:
            cleanup('停止运动', robot.stop)
            cleanup('退出 Servo', robot.end_servo)
        if sensor is not None:
            cleanup('关闭传感器', sensor.disconnect)
        if robot is not None:
            cleanup('断开机器人', robot.disconnect)

        if print_stage_timing:
            _print_timing_report(records)

        if failures:
            status += '; cleanup_failed'
        cleanup('保存记录', lambda: save_run(output, records, config, zero_pose, status,
                                            use_command_joint=use_command_joint))
        if failures and (active_error is None or isinstance(active_error, KeyboardInterrupt)):
            raise RuntimeError('退出清理或保存记录失败，详见日志') from failures[0]

    return output


def main() -> int:
    # ==================== 直接修改这里的运行参数 ====================
    hardware = True              # False：仅打印配置预览；True：连接设备并运行导纳
    print_stage_timing = True    # 停止后打印五阶段耗时统计与逐帧明细
    use_command_joint = True     # True：临时用指令角代替实测角；False：开启真实关节反馈与跟踪检查
    config_path = DEFAULT_CONFIG

    # 机械臂连接和坐标系
    robot_ip = '192.168.1.19'
    robot_port = 8080
    model = 'RM65-B'
    tool_name = 'Arm_Tip'
    work_frame_name = 'Base'
    robot_realtime_feedback = False
    robot_feedback_ip = None
    robot_feedback_port = 8089
    robot_feedback_max_age = 0.02
    robot_feedback_timeout = 2.0

    # 坤维六维力传感器
    serial_port = '/dev/ttyUSB0'
    sensor_baudrate = 460800
    sensor_frequency = 245.0
    sensor_timeout = 0.05
    sensor_z_rotation_deg = -30.0

    # 初始关节位置（rad）与运动参数
    initial_joint_rad = [
        -2.847819,
        0.222442,
        -1.105509,
        0.565434,
        -1.013408,
        -3.802950,
    ]
    initial_move_velocity = 20
    initial_joint_tolerance_deg = 0.1
    settle_time = 5.0
    zero_samples = 100
    duration = 60.0
    dt = 0.005  # 目标周期 5 ms (200 Hz)
    mode = 'six_dof'

    # 导纳参数 [X, Y, Z, Rx, Ry, Rz]
    # 末端负载约 1 kg、质心偏置 ~10 cm，旋转通道需较大虚拟惯量与阻尼以抑制惯性反作用和通信延迟震荡
    mass = [8.0, 8.0, 8.0, 0.5, 0.5, 0.5]
    damping = [180.0, 180.0, 180.0, 4.0, 4.0, 4.0]
    gravity_base = [-0.190549, -0.099403, -9.792955]
    com_sensor = [-0.001157, 0.002896, 0.096767]
    output_path = None
    # ==================== 参数区结束 ====================

    try:
        if not isinstance(hardware, bool):
            raise ValueError('hardware 必须为 True 或 False')
        config = load_config(
            config_path, robot_ip=robot_ip, robot_port=robot_port,
            model=model, tool_name=tool_name, work_frame_name=work_frame_name,
            robot_realtime_feedback=robot_realtime_feedback, robot_feedback_ip=robot_feedback_ip,
            robot_feedback_port=robot_feedback_port, robot_feedback_max_age=robot_feedback_max_age,
            robot_feedback_timeout=robot_feedback_timeout,
            serial_port=serial_port, sensor_baudrate=sensor_baudrate,
            sensor_frequency=sensor_frequency, sensor_timeout=sensor_timeout,
            initial_joint_rad=initial_joint_rad, initial_move_velocity=initial_move_velocity,
            initial_joint_tolerance_deg=initial_joint_tolerance_deg,
            settle_time=settle_time, zero_samples=zero_samples, duration=duration,
            dt=dt, mode=mode, mass=mass, damping=damping,
            gravity_base=gravity_base, com_sensor=com_sensor,
        )
        config.sensor_to_tcp[:3, :3] = euler_to_SO3([0., 0., sensor_z_rotation_deg], degrees=True)
    except (ValueError, OSError) as exc:
        logger.error('导纳配置错误：%s', exc)
        return 1

    if not hardware:
        preview = dict(
            hardware_connected=False, use_command_joint=use_command_joint,
            equation='M*v_dot+D*v=F_external; K=0', stiffness=[0.] * 6, **config.as_dict(),
        )
        print(json.dumps(preview, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    if config.tool_name is None:
        logger.error('请在 main() 的 tool_name 或 JSON 中填写上位机当前工具坐标系名称')
        return 1

    output = (
        Path(output_path) if output_path is not None else
        ROOT / 'workflow/output/control/admittance' / f'human_robot_interaction_{datetime.now():%Y%m%d_%H%M%S_%f}.npz'
    )
    try:
        path = run_interaction(
            config, output, print_stage_timing=print_stage_timing, use_command_joint=use_command_joint
        )
    except Exception:
        logger.exception('导纳运行失败')
        return 1

    print(f'运行记录：{path}')
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s', force=True)
    if len(sys.argv) > 1:
        logger.error('请在 main() 中直接修改参数，本程序不接收命令行参数')
        raise SystemExit(2)
    raise SystemExit(main())
