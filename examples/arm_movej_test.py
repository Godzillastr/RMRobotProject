"""单次测试睿尔曼 SDK rm_movej；参数在 main 修改，默认只预览目标。"""
import json
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from modules.algorithm.kinematics import RM65Kinematics
from modules.robot_arm.interface import finite_vector
from vendor.realman import create_robot


def _check_code(name, code):
    if type(code) is not int or code != 0:
        raise RuntimeError(f'{name} 失败，code={code!r}')


def _data(sdk, name):
    result = getattr(sdk, name)()
    if not isinstance(result, tuple) or len(result) != 2:
        raise RuntimeError(f'{name} 返回结构错误')
    _check_code(name, result[0])
    return result[1]


def _has_valid_handle(sdk):
    try:
        handle_id = sdk.handle.contents.id
        return type(handle_id) is int and handle_id >= 0
    except (AttributeError, ValueError, TypeError):
        return False


def _flags(sdk):
    flags = _data(sdk, 'rm_get_joint_en_state')
    if (not isinstance(flags, list) or len(flags) != 6
            or any(type(value) not in (int, bool) or value not in (0, 1) for value in flags)):
        raise RuntimeError('无效的六轴使能状态')
    return flags


def _trajectory_type(sdk):
    state = sdk.rm_get_arm_current_trajectory()
    if not isinstance(state, dict) or type(state.get('trajectory_type')) is not int:
        raise RuntimeError('控制器轨迹状态结构错误')
    _check_code('rm_get_arm_current_trajectory', state.get('return_code'))
    return state['trajectory_type']


def _stop_and_wait(sdk, timeout):
    """异常运动后请求停止，再确认无规划且关节连续至少 50 ms 保持静止。"""
    _check_code('rm_set_arm_stop', sdk.rm_set_arm_stop())
    deadline = time.monotonic() + timeout
    reference = stable_since = None
    while True:
        trajectory = _trajectory_type(sdk)
        joint = np.array(finite_vector(_data(sdk, 'rm_get_joint_degree'), 6, '实际关节角'))
        now = time.monotonic()
        if now >= deadline:
            raise RuntimeError('停止状态确认超时')
        if trajectory == 0:
            if reference is None or np.any(np.abs(joint - reference) > .001):
                reference, stable_since = joint, now
            elif now - stable_since >= .05:
                return
        else:
            reference = stable_since = None
        time.sleep(min(.01, max(0., deadline - now)))


def run_test(robot_ip, robot_port, model, target_joint_rad, *, hardware=False,
             move_velocity=20, state_timeout=2., joint_tolerance_deg=.1):
    """预览或执行一次阻塞 MoveJ。目标为 rad，SDK 调用前转换为 deg。"""
    if not isinstance(hardware, bool):
        raise ValueError('hardware 必须为 True 或 False')
    if not isinstance(robot_ip, str) or not robot_ip.strip():
        raise ValueError('robot_ip 不能为空')
    if type(robot_port) is not int or not 1 <= robot_port <= 65535:
        raise ValueError('robot_port 必须为 1–65535 的整数')
    if type(move_velocity) is not int or not 1 <= move_velocity <= 100:
        raise ValueError('move_velocity 必须为 1–100 的整数百分比')
    if not math.isfinite(state_timeout) or state_timeout <= .05:
        raise ValueError('state_timeout 必须大于 0.05 秒')
    if not math.isfinite(joint_tolerance_deg) or joint_tolerance_deg <= 0:
        raise ValueError('joint_tolerance_deg 必须为有限正数')
    target_rad = np.array(finite_vector(target_joint_rad, 6, '目标关节角'))
    target_pose = RM65Kinematics(model).forward(target_rad)  # 同时检查目标关节限位。
    target_deg = np.rad2deg(target_rad)
    result = dict(hardware_connected=False, target_joint_rad=target_rad.tolist(),
                  target_joint_deg=target_deg.tolist(), move_velocity_percent=move_velocity,
                  target_flange_xyz_m=target_pose[:3, 3].tolist())
    if not hardware:
        return result

    sdk = None
    connected = motion_pending = False
    try:
        sdk = create_robot()  # 项目加载器使用三线程模式：block=1 表示阻塞等待到位。
        handle = sdk.rm_create_robot_arm(robot_ip, robot_port)
        handle_id = getattr(handle, 'id', None)
        if type(handle_id) is not int or handle_id < 0:
            raise RuntimeError('SDK 未返回有效连接句柄')
        connected = True
        info = _data(sdk, 'rm_get_robot_info')
        if (getattr(sdk, 'arm_dof', None) != 6 or not isinstance(info, dict)
                or info.get('arm_dof') != 6 or info.get('arm_model') != 'RM_65'
                or info.get('force_type') != model.removeprefix('RM65-')
                or (info.get('robot_controller_version') == 4
                    and info.get('force_type') in ('6F', '6F-V'))):
            raise RuntimeError('实机型号与所选 RM65 模型不匹配或末端版本存在歧义')
        if _trajectory_type(sdk) != 0:
            raise RuntimeError('控制器已有活动运动轨迹，未发送 MoveJ')

        before = finite_vector(_data(sdk, 'rm_get_joint_degree'), 6, '运动前实际关节角')
        flags = _flags(sdk)
        for index, enabled in enumerate(flags, start=1):
            if not enabled:
                _check_code('rm_set_joint_en_state', sdk.rm_set_joint_en_state(index, 1))
        deadline = time.monotonic() + state_timeout
        while not all(_flags(sdk)):
            if time.monotonic() >= deadline:
                raise RuntimeError('关节使能确认超时，未发送 MoveJ')
            time.sleep(.01)
        # 使能状态查询也可能耗时，运动下发前再次确认控制器没有已有轨迹。
        if _trajectory_type(sdk) != 0:
            raise RuntimeError('控制器已有活动运动轨迹，未发送 MoveJ')
        print(f'开始 MoveJ：速度 {move_velocity}%，目标角度(deg)={target_deg.tolist()}',
              file=sys.stderr, flush=True)
        motion_pending = True  # 发送失败或中断时，也先停止并确认，再释放连接。
        _check_code('rm_movej', sdk.rm_movej(target_deg.tolist(), move_velocity, 0, 0, 1))
        actual_deg = np.array(finite_vector(_data(sdk, 'rm_get_joint_degree'), 6, '到位实际关节角'))
        error_deg = actual_deg - target_deg
        if np.any(np.abs(error_deg) > joint_tolerance_deg) or _trajectory_type(sdk) != 0:
            raise RuntimeError(f'MoveJ 到位校验失败，各轴偏差(deg)={error_deg.tolist()}')
        motion_pending = False
        result.update(hardware_connected=True, arrived=True, before_joint_deg=list(before),
                      actual_joint_deg=actual_deg.tolist(), actual_joint_rad=np.deg2rad(actual_deg).tolist(),
                      error_joint_deg=error_deg.tolist(), joint_tolerance_deg=joint_tolerance_deg)
        return result
    finally:
        primary = sys.exception()
        failures = []
        # SDK 先保存句柄，再读取设备信息；创建过程中被中断也可能已有有效连接。
        connected = connected or _has_valid_handle(sdk)
        if connected and motion_pending:
            try:
                _stop_and_wait(sdk, state_timeout)
                motion_pending = False
            except Exception as exc:
                failures.append(exc)
                print(f'停止未确认，未主动释放连接：{exc}', file=sys.stderr)
        if connected and not motion_pending:
            try:
                _check_code('rm_delete_robot_arm', sdk.rm_delete_robot_arm())
            except Exception as exc:
                failures.append(exc)
        if failures:
            if primary is not None:
                for failure in failures:
                    primary.add_note(f'MoveJ 清理失败：{failure}')
            else:
                raise RuntimeError('MoveJ 清理失败') from failures[0]


def main():
    # 直接修改本参数区，再运行本文件。
    hardware = True  # False 只预览；True 连接实机、按需使能并运动到下面的目标。
    robot_ip = '192.168.1.19'
    robot_port = 8080
    model = 'RM65-B'
    move_velocity = 10  # SDK 速度百分比，1–100。
    state_timeout = 2.0  # 使能/异常停止确认的等待预算，秒；不替代 SDK 的阻塞运动超时。
    joint_tolerance_deg = 0.1  # 运动成功后，每轴允许的到位偏差，度。
    target_joint_rad = [  # 用户给定的目标关节角，单位弧度，不要填写角度值。
        0.011658799103716498,
        -0.014852752125886447,
        0.9682912173118308,
        -0.022828906066808857,
        0.6174625540084141,
        0.017767451901815574,
    ]
    try:
        result = run_test(robot_ip, robot_port, model, target_joint_rad, hardware=hardware,
                          move_velocity=move_velocity, state_timeout=state_timeout,
                          joint_tolerance_deg=joint_tolerance_deg)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except KeyboardInterrupt as exc:
        print('用户中断 MoveJ 测试。', file=sys.stderr)
        notes = getattr(exc, '__notes__', [])
        for note in notes:
            print(note, file=sys.stderr)
        return 1 if notes else 130
    except Exception as exc:
        print(f'MoveJ 测试失败：{exc}', file=sys.stderr)
        for note in getattr(exc, '__notes__', []):
            print(note, file=sys.stderr)
        return 1


if __name__ == '__main__':
    if len(sys.argv) > 1:
        print('请在 main() 中直接修改参数，本程序不接收命令行参数', file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main())
