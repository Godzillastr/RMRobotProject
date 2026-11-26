"""固定 M/D、K=0 的六自由度导纳拖动；运行参数直接在 main() 开头修改。

按需使能，MoveJ 到初始关节位置，等待并检查到位后软件置零，再采集六维力并下发关节透传。
不计算能量、功率或自适应阻尼；Ctrl+C/异常停止、关闭连接并保存 NPZ 记录。
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datetime import datetime
import json
import logging
import os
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
from workflow.interaction_config import DEFAULT_CONFIG, ROOT, InteractionConfig, load_config

logger = logging.getLogger(__name__)

RECORD_SHAPES = {
    'time': (), 'sample_time': (), 'interval': (), 'force_joint_read_gap_s': (),
    'actual_joint': (6,), 'actual_pose': (4, 4), 'command_joint': (6,), 'command_pose': (4, 4),
    'raw_wrench': (6,), 'compensated_wrench': (6,), 'applied_wrench': (6,),
    'velocity': (6,), 'joint_velocity': (6,), 'servo_duration_s': (), 'command_sent': (),
    'joint_read_fk_s': (), 'force_read_process_s': (), 'admittance_s': (), 'cycle_work_s': (),
}


def pose_difference(first, second):
    first, second = check_SE3(first), check_SE3(second)
    return (float(np.linalg.norm(first[:3, 3] - second[:3, 3])),
            float(Rotation.from_matrix(first[:3, :3] @ second[:3, :3].T).magnitude()))


def build_controller(config, joint):
    model = RM65Kinematics(config.model)
    initial_pose = model.forward(joint) @ config.tool_transform
    controller = AdmittanceController(model, initial_pose, config.mass, config.damping,
        np.zeros(6), config.dt, tool_transform=config.tool_transform,
        velocity_limits=config.velocity_limit, max_joint_speed=config.max_joint_speed)
    # 启动前检查目标关节限位、雅可比条件和求解，不等到运动后才发现目标奇异。
    controller.step(joint, np.zeros(6), initial_pose)
    return controller


def check_motion_range(config, pose, start_pose):
    position, rotation = pose_difference(pose, start_pose)
    if position > config.max_translation or rotation > config.max_rotation:
        raise RuntimeError(f'相对起点的位移/转角超限：{position:.6f} m，{rotation:.6f} rad')


def check_tracking(config, actual_joint, command_joint, actual_pose, command_pose):
    position, rotation = pose_difference(actual_pose, command_pose)
    if (np.any(np.abs(actual_joint - command_joint) > config.tracking_joint)
            or position > config.tracking_position or rotation > config.tracking_rotation):
        raise RuntimeError('实际关节/TCP 与上一条已下发指令的跟踪偏差超限')


def prepare_wrench(config, compensator, raw, actual_pose):
    wrench = compensator.compensate(raw, actual_pose)
    if np.any(np.abs(wrench) > config.force_limit):
        raise RuntimeError(f'补偿后的六维外力超限：{wrench}')
    applied = np.sign(wrench) * np.maximum(np.abs(wrench) - config.deadband, 0.)
    if config.mode == 'translation':
        applied[3:] = 0.
    return wrench, applied


def save_run(path, records, config, zero_pose, status, *, use_command_joint=False):
    """校验临时 NPZ 后原子发布，不覆盖已有记录，包括零帧失败记录。"""
    path = Path(path)
    arrays = {key: np.asarray([row[key] for row in records],
                              dtype=bool if key == 'command_sent' else float).reshape((-1, *shape))
              for key, shape in RECORD_SHAPES.items()}
    metadata = dict(schema_version=1, execution_mode='fixed_admittance_interaction', status=status,
        equation='M*v_dot+D*v=F_external; K=0; desired_wrench=0; feedforward_wrench=0',
        integration='fixed dt; explicit velocity; semi-implicit pose; geometric Jacobian joint step',
        config=config.as_dict(), zero_pose=None if zero_pose is None else zero_pose.tolist(),
        stiffness=[0.] * 6, disable_on_exit=False, use_command_joint=use_command_joint,
        synchronization=('latest force; actual_joint/actual_pose are predictions from the previous successful command; no runtime joint feedback or actual tracking check'
                         if use_command_joint else
                         'latest force; TCP joint-only requested each cycle or optional UDP cache; full TCP/error checks at startup; TCP age from request start, UDP age from callback receipt; no device timestamps'),
        command_sent='SDK send returned successfully; does not confirm physical target arrival',
        units=dict(joint='rad', position='m', wrench='N,N*m', velocity='m/s,rad/s', time='s'))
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


def run_interaction(config: InteractionConfig, output, *, print_stage_timing=False, use_command_joint=False):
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
    connected = False
    records, zero_pose, active_error = [], None, None
    status = 'initializing'
    try:
        # 先验证初始目标；当前位置可以是奇异位形，MoveJ 到目标后才进入导纳。
        initial_joint = config.initial_joint_rad.copy()
        controller = build_controller(config, initial_joint)
        initial_pose = controller.forward(initial_joint)
        robot = RealManRobotArm(config.robot_ip, model=config.model, tool_name=config.tool_name,
                                work_frame_name=config.work_frame_name, port=config.robot_port)
        sensor = KunweiForceSensor(config.serial_port, baudrate=config.sensor_baudrate,
                                  timeout=config.sensor_timeout, frequency=config.sensor_frequency)
        robot.connect()
        connected = True
        joint = np.array(robot.get_joint())
        model_position, model_rotation = pose_difference(controller.forward(joint), robot.get_pose())
        if (model_position > config.model_position_tolerance
                or model_rotation > config.model_rotation_tolerance):
            raise RuntimeError('当前控制器 TCP 与模型/工具变换不一致，未使能或进入 Servo')
        if not robot.is_enabled():
            robot.enable()
        logger.info('MoveJ 初始定位：速度 %d%%，目标关节角(deg)=%s',
                    config.initial_move_velocity, np.rad2deg(initial_joint))
        robot.move_joint(initial_joint, tcp_pose=initial_pose, move_velocity=config.initial_move_velocity)
        logger.info('MoveJ 返回，等待 %.1f s 后检查到位；请保持无额外接触', config.settle_time)
        time.sleep(config.settle_time)
        joint_before_zero = np.array(robot.get_joint())
        actual_pose = robot.get_pose()
        position_error, rotation_error = pose_difference(initial_pose, actual_pose)
        joint_error_deg = np.abs(np.rad2deg(joint_before_zero - initial_joint))
        if (np.any(joint_error_deg > config.initial_joint_tolerance_deg)
                or position_error > config.model_position_tolerance
                or rotation_error > config.model_rotation_tolerance):
            raise RuntimeError(f'初始 MoveJ 未到位：关节最大偏差 {joint_error_deg.max():.6f} deg，'
                               f'TCP 偏差 {position_error:.6f} m / {rotation_error:.6f} rad，'
                               '未置零或进入 Servo')
        logger.info('初始位置校验通过，正在采集 %d 帧软件置零', config.zero_samples)
        zero_pose = controller.forward(joint_before_zero)
        sensor.initialize()
        sensor.zero(sample_count=config.zero_samples)
        joint_after_zero = np.array(robot.get_joint())
        if np.any(np.abs(joint_after_zero - joint_before_zero) > config.zero_joint_tolerance):
            raise RuntimeError('传感器置零期间关节发生移动，未进入 Servo')
        # 两者均从 main() 中的 initial_joint_rad 初始化，分别复制，避免相互修改。
        # 进入主循环后，actual_joint 每轮更新为实测值；command_joint 随成功下发的目标更新。
        actual_joint = initial_joint.copy()
        command_joint = initial_joint.copy()
        start_pose = controller.forward(command_joint)
        controller.reset(start_pose)
        # 保留上一条成功指令的正解；发送成功后更新，避免下一周期重复计算。
        command_pose = start_pose.copy()
        compensator = ForceCompensator(config.gravity_base, config.com_sensor,
                                       sensor_to_tcp=config.sensor_to_tcp, zero_pose=zero_pose)
        sensor.start_sampling()
        wrench, _ = prepare_wrench(config, compensator, sensor.read_async(), start_pose)
        if np.any(np.abs(wrench) > config.start_force_limit):
            raise RuntimeError(f'置零后启动残余外力超限：{wrench}')
        sensor.check_health()
        # 准备关节透传会话；真正发送运动目标的是主循环中的 robot.servo_joint()。
        robot.start_servo(period=config.dt, realtime=config.robot_realtime_feedback,
            tcp_feedback=not config.robot_realtime_feedback and not use_command_joint,
            command_only=use_command_joint,
            feedback_ip=config.robot_feedback_ip, feedback_port=config.robot_feedback_port,
            feedback_max_age=config.robot_feedback_max_age, feedback_timeout=config.robot_feedback_timeout,
            position_tolerance=config.model_position_tolerance,
            rotation_tolerance=config.model_rotation_tolerance)
        logger.info('固定参数导纳开始：模式=%s，反馈=%s，M=%s，D=%s，K=0，dt=%.4f s；Ctrl+C 停止',
                    config.mode, ('指令关节角（无实测反馈）' if use_command_joint else
                                  'UDP' if config.robot_realtime_feedback else 'TCP仅关节角'),
                    config.mass, config.damping, config.dt)
        start = due = previous_cycle = previous_sample = report_time = time.monotonic()
        status = 'running'
        # 主循环：读取力/实际关节 → 力坐标变换 → 导纳求速度 → 雅可比求 dq → 下发关节目标。
        # actual_joint：正常模式为实测角；临时指令角模式用 command_joint 代替，单位 rad。
        # command_joint：上一条成功下发的关节目标，是下一次 dq 积分的起点，单位 rad。
        # start_pose：启动参考位姿，用来限制拖动范围；K=0，不会产生拉回起点的弹簧力。
        while time.monotonic() - start < config.duration:
            # 本轮开始计时；duration 是总运行时间，max_cycle_time 是整轮耗时保护。
            cycle_started = time.monotonic()
            if cycle_started - previous_cycle > config.max_cycle_time:
                raise RuntimeError('控制采样间隔超过 max_cycle_time')
            previous_cycle = cycle_started

            # ① 取最新力值：后台线程负责串口读取，这里只取缓存，不等待新的串口数据。
            # raw 已减去启动时的软件零偏，仍在传感器坐标系；前三项 N，后三项 N·m。
            force_started = time.monotonic()
            raw = sensor.read_async()
            force_time = time.monotonic()
            force_read_duration = force_time - force_started

            # ② 取得关节角：临时模式复用指令角；正常 TCP 模式读取 rm_get_joint_degree，返回 rad。
            joint_started = time.monotonic()
            actual_joint = command_joint.copy() if use_command_joint else np.array(robot.get_joint())
            # 记录本轮采样时间，用于统计周期，不参与导纳方程。
            stamp = time.monotonic()

            # 正运动学得到基座系位姿，位置单位 m；指令角模式下只是预计位姿。
            # 这里是本地计算，不会再次向机器人查询末端位置。
            actual_pose = controller.forward(actual_joint)
            joint_read_fk_duration = time.monotonic() - joint_started

            # 限制位姿范围；指令角模式只能限制预计位姿，无法检测实际跟踪误差。
            check_motion_range(config, actual_pose, start_pose)
            if not use_command_joint:
                check_tracking(config, actual_joint, command_joint, actual_pose, command_pose)
            
            # ③ 处理六维力：安装角/力臂变换、重力补偿，再减去死区。
            # wrench 是补偿后的力，applied 是真正送入导纳模型的外力，按基座方向表达。
            force_started = time.monotonic()
            wrench, applied = prepare_wrench(config, compensator, raw, actual_pose)
            # 缓存读取在关节读取之前，计时相加，避免把关节通信算入力处理。
            force_read_process_duration = force_read_duration + (time.monotonic() - force_started)
            # 保存测量记录；这块字典不参与运动求解。后面再补上计算结果和发送状态。
            row = dict(time=stamp-start, sample_time=stamp, interval=stamp-previous_sample,
                force_joint_read_gap_s=stamp-force_time, actual_joint=actual_joint.copy(),
                actual_pose=actual_pose.copy(), command_joint=command_joint.copy(),
                command_pose=command_pose.copy(), raw_wrench=raw.copy(),
                compensated_wrench=wrench.copy(), applied_wrench=applied.copy(),
                velocity=np.full(6, np.nan), joint_velocity=np.full(6, np.nan),
                servo_duration_s=np.nan, command_sent=False,
                joint_read_fk_s=joint_read_fk_duration, force_read_process_s=force_read_process_duration,
                admittance_s=np.nan, cycle_work_s=np.nan)
            records.append(row)
            previous_sample = stamp

            # ④ 核心计算，controller.step() 内部完成：
            #    a = (applied - D*v) / M；v_next = v + a*dt          六维导纳速度
            #    q_dot = solve(J, v_next)                          雅可比求关节速度
            #    dq = q_dot*dt；q_next = command_joint + dq         积分得到关节目标
            # result.velocity：基座系线/角速度，单位 m/s、rad/s。
            # result.joint_velocity：q_dot，单位 rad/s；result.joint：q_next，单位 rad。
            admittance_started = time.monotonic()
            try:
                result = controller.step(command_joint, applied, start_pose)
            finally:
                row['admittance_s'] = time.monotonic() - admittance_started
            
            # 新目标也必须在允许的拖动范围内；超限直接停止，不把目标下发给机器人。
            check_motion_range(config, result.command_pose, start_pose)
            row.update(command_joint=result.joint.copy(), command_pose=result.command_pose.copy(),
                       velocity=result.velocity.copy(), joint_velocity=result.joint_velocity.copy())
            sensor.check_health()
            if time.monotonic() - cycle_started > config.max_cycle_time:
                raise RuntimeError('下发前读取/计算耗时超过 max_cycle_time，本步未下发')
            servo_started = time.monotonic()
            try:
                # ⑤ 执行本步运动：SDK 接收的是绝对关节目标 q_next，不是增量 dq。
                # 内部将 rad 转为度，调用 rm_movej_canfd(..., True, 0, 0, 0)，高跟随完全透传。
                # deadline 用于发送前超时检查；发送成功不等于实机已经到达目标。
                robot.servo_joint(result.joint, deadline=cycle_started + config.max_cycle_time)
                row['command_sent'] = True
            finally:
                # 失败的发送前检查也保存耗时，便于定位延迟。
                row['servo_duration_s'] = time.monotonic() - servo_started
                row['cycle_work_s'] = time.monotonic() - cycle_started
            # 只有发送成功，才将本次目标作为下一周期积分和跟踪检查的参考。
            command_joint = result.joint.copy()
            command_pose = result.command_pose.copy()
            after = time.monotonic()
            if after - cycle_started > config.max_cycle_time:
                raise RuntimeError('下发后周期耗时超过 max_cycle_time')
            if after - report_time >= 1.:
                # 每秒打印一次状态，避免逐周期打印拖慢控制循环。
                logger.info('t=%.2f s，外力=%s，%s(m)=%s，周期=%.2f ms', after-start,
                            np.array2string(applied, precision=3),
                            '预计位置' if use_command_joint else '实测位置',
                            np.array2string(actual_pose[:3, 3], precision=5),
                            row['interval'] * 1000)
                report_time = after
            # ⑥ 控制节拍：目标 dt=0.008 s，即125 Hz，只休眠本周期剩余的时间。
            # 通信/计算超出 dt 时不补发积压指令；实际周期仍受通信和系统调度影响。
            due = max(due + config.dt, after)
            time.sleep(max(0., min(due, start + config.duration) - time.monotonic()))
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
        # 下发前失败时，也保留最后一帧的处理耗时；不包含后面的停止清理。
        if records and np.isnan(records[-1]['cycle_work_s']):
            records[-1]['cycle_work_s'] = time.monotonic() - cycle_started

        def cleanup(label, action):
            try:
                action()
            except Exception as exc:
                failures.append(exc)
                logger.exception('%s失败', label)

        if robot is not None and connected:
            cleanup('停止运动', robot.stop)
            cleanup('退出 Servo', robot.end_servo)
        if sensor is not None:
            cleanup('关闭传感器', sensor.disconnect)
        if robot is not None:
            cleanup('断开机器人', robot.disconnect)
        if print_stage_timing:
            # 停止后再打印，避免诊断输出反过来拖慢125 Hz主循环。
            logger.info('逐周期计时（本轮处理含保护和记录，不含打印/休眠/停止清理；nan表示该阶段未执行）：')
            for index, row in enumerate(records, 1):
                logger.info('[周期%d] %s=%.3f ms | 力缓存+处理=%.3f ms | '
                            '导纳dq=%.3f ms | 目标下发=%.3f ms | 本轮处理=%.3f ms | %s',
                            index, '指令角+正解' if use_command_joint else '关节读取+正解',
                            row['joint_read_fk_s'] * 1000,
                            row['force_read_process_s'] * 1000, row['admittance_s'] * 1000,
                            row['servo_duration_s'] * 1000, row['cycle_work_s'] * 1000,
                            '已发送' if row['command_sent'] else '未发送/未确认')
        if failures:
            status += '; cleanup_failed'
        cleanup('保存记录', lambda: save_run(output, records, config, zero_pose, status,
                                            use_command_joint=use_command_joint))
        if failures and (active_error is None or isinstance(active_error, KeyboardInterrupt)):
            raise RuntimeError('退出清理或保存记录失败，详见日志') from failures[0]
    return output


def main():
    # ==================== 直接修改这里的运行参数 ====================
    hardware = True  # False：仅检查并打印配置；True：连接设备、按需使能并运行导纳。
    print_stage_timing = True  # 停止后逐帧打印四阶段耗时；排查结束后可改 False。
    use_command_joint = True  # 临时用指令角代替实测角；False 恢复每周期读取与实际跟踪检查。
    config_path = DEFAULT_CONFIG  # JSON 继续提供安装平移、工具变换、死区和保护限值等参数。

    # 机械臂连接和坐标系；下面这些值优先于 JSON 中的同名字段。
    robot_ip = '192.168.1.19'  # 控制器 IP。
    robot_port = 8080  # API2 网络端口，整数，范围 1–65535。
    model = 'RM65-B'  # 实机型号，用于选择正运动学、雅可比和关节限位。
    tool_name = 'Arm_Tip'  # 已查询确认的当前工具坐标系名称；None 时沿用 JSON。
    work_frame_name = 'Base'  # 当前工作坐标系名称，要求其位置和朝向与基座重合。
    robot_realtime_feedback = False  # False：不配置 UDP；是否读取 TCP 关节角由 use_command_joint 决定。
    robot_feedback_ip = None  # 仅启用 UDP 反馈时使用；TCP 模式忽略。
    robot_feedback_port = 8089  # 仅启用 UDP 反馈时使用；TCP 模式忽略。
    robot_feedback_max_age = 0.02  # 仅 UDP 模式的反馈年龄上限，s；TCP 已关闭此检查。
    robot_feedback_timeout = 2.0  # 仅 UDP 模式等待首帧的超时，s；TCP 模式不等待 UDP。

    # 坤维传感器；只配置主机连接，不修改设备的持久化参数。
    serial_port = '/dev/ttyUSB0'  # Linux 串口；Windows 例如 'COM3'。
    sensor_baudrate = 460800  # 串口波特率，bit/s。
    sensor_frequency = 245.0  # 后台采集目标上限，Hz，不是传感器内部刷新频率。
    sensor_timeout = 0.05  # 单次传感器请求超时，s。
    sensor_z_rotation_deg = 30.0  # 传感器到 TCP 的绕 Z 安装角，度，按右手定则取正。
    # 安装角覆盖 JSON 的旋转部分；JSON 中 +Z 0.05 m 等平移偏置保留。

    # 初始位置：使用已完成 MoveJ 测试的目标；单位弧度，可直接在此修改。
    initial_joint_rad = [
        0.011658799103716498,
        -0.014852752125886447,
        0.9682912173118308,
        -0.022828906066808857,
        0.6174625540084141,
        0.017767451901815574,
    ]
    initial_move_velocity = 20  # 初始 MoveJ 速度百分比，整数 1–100。
    initial_joint_tolerance_deg = 0.1  # 初始到位校验的逐轴关节偏差容差，度。
    # 启动与运行时间；duration 不包含 MoveJ、静止等待和置零时间。
    settle_time = 5.0  # 初始 MoveJ 返回后等待 5 秒，再检查到位和软件置零。
    zero_samples = 100  # 软件置零取均值的帧数，正整数。
    duration = 60.0  # 导纳控制持续时间，s；Ctrl+C 可提前结束。
    dt = 0.008  # 目标控制周期，s；8 ms 对应 125 Hz，高跟随指令间隔上限仍为 10 ms。
    mode = 'six_dof'  # 'six_dof'：平移和旋转；'translation'：只应用 XYZ 平移外力。

    # 六轴顺序 [X,Y,Z,Rx,Ry,Rz]，M/D 为固定虚拟导纳参数，不做在线阻尼自适应。
    mass = [5.0, 5.0, 5.0, 0.02, 0.02, 0.02]  # M：前三项 kg，后三项 kg·m²，不是实际工具质量。
    damping = [150.0, 150.0, 150.0, 0.8, 0.8, 0.8]  # D：前三项 N·s/m，后三项 N·m·s/rad；K=0。
    gravity_base = [0.0, 0.0, 0.0]  # 实际工具的基座系重力向量，N，已包含质量；零表示不做重力补偿。
    com_sensor = [0.0, 0.0, 0.0]  # 传感器原点到工具质心的向量，传感器坐标表达，m。
    output_path = None  # .npz 记录路径；None 自动保存到 workflow/output/，已有文件不会覆盖。
    # ==================== 参数区结束 ====================

    try:
        if not isinstance(hardware, bool):
            raise ValueError('hardware 必须为 True 或 False')
        config = load_config(config_path, robot_ip=robot_ip, robot_port=robot_port,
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
            gravity_base=gravity_base, com_sensor=com_sensor)
        config.sensor_to_tcp[:3, :3] = euler_to_SO3([0., 0., sensor_z_rotation_deg], degrees=True)
    except (ValueError, OSError) as exc:
        logger.error('导纳配置错误：%s', exc)
        return 1
    if not hardware:
        preview = dict(hardware_connected=False, use_command_joint=use_command_joint,
                       equation='M*v_dot+D*v=F_external; K=0',
                       stiffness=[0.] * 6, **config.as_dict())
        print(json.dumps(preview, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if config.tool_name is None:
        logger.error('请在 main() 的 tool_name 或 JSON 中填写上位机当前工具坐标系名称')
        return 1
    output = (Path(output_path) if output_path is not None else
              ROOT / 'workflow/output' / f'human_robot_interaction_{datetime.now():%Y%m%d_%H%M%S_%f}.npz')
    try:
        path = run_interaction(config, output, print_stage_timing=print_stage_timing,
                               use_command_joint=use_command_joint)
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
