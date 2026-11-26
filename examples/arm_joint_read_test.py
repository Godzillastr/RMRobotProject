"""在同一连接中比较三种 TCP 关节角查询的速度和抖动；不使能、不运动。"""
import math
from pathlib import Path
import sys
import time

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vendor.realman import create_robot


def extract_joint(name, result):
    """只将成功返回、且确实包含当前关节角的数据计入有效样本。"""
    if name == 'rm_get_arm_current_trajectory':
        code = result['return_code']
        if code != 0:
            raise RuntimeError(f'SDK 状态码={code}')
        if result['trajectory_type'] not in (0, 1):
            raise ValueError('当前规划类型返回的是末端位姿，不能作为关节角')
        joint = result['data']
    else:
        code, data = result
        if code != 0:
            raise RuntimeError(f'SDK 状态码={code}')
        joint = data['joint'] if name == 'rm_get_current_arm_state' else data
    if len(joint) != 6 or not all(math.isfinite(float(value)) for value in joint):
        raise ValueError('关节数据不是六个有限角度')
    return joint


def main():
    robot_ip = '192.168.1.19'  # 机械臂控制器 IP。
    robot_port = 8080
    warmup_count = 10  # 每个接口预热次数，不纳入耗时统计。
    sample_count = 500  # 每个接口正式采样次数，可直接修改。

    robot = create_robot()
    handle = robot.rm_create_robot_arm(robot_ip, robot_port)
    if handle.id < 0:
        raise RuntimeError('连接机械臂失败')
    try:
        methods = [
            ('          rm_get_joint_degree', robot.rm_get_joint_degree),
            ('     rm_get_current_arm_state', robot.rm_get_current_arm_state),
            ('rm_get_arm_current_trajectory', robot.rm_get_arm_current_trajectory),
        ]
        samples = {name: [] for name, _ in methods}
        failures = {name: 0 for name, _ in methods}
        consecutive_failures = {name: 0 for name, _ in methods}
        last_error = {}
        print(f'同一连接交替测试：每接口预热 {warmup_count} 次，正式采样 {sample_count} 次。')
        print('循环内不打印、不包含连接和额外关节校验耗时，请等待统计结果。')
        try:
            for round_index in range(warmup_count + sample_count):
                # 每轮轮换先后顺序，避免某个接口总是在相同位置被测。
                for offset in range(len(methods)):
                    name, read = methods[(round_index + offset) % len(methods)]
                    if consecutive_failures[name] >= 3:
                        continue  # 连续失败三次则跳过，避免不支持的接口反复超时。
                    try:
                        started = time.perf_counter_ns()
                        result = read()
                        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
                        extract_joint(name, result)  # 校验放在计时之外。
                        consecutive_failures[name] = 0
                        if round_index >= warmup_count:
                            samples[name].append(elapsed_ms)
                    except Exception as exc:
                        consecutive_failures[name] += 1
                        last_error[name] = str(exc)
                        if round_index >= warmup_count:
                            failures[name] += 1
        except KeyboardInterrupt:
            print('\n测试中断，汇总已取得的样本。')
    finally:
        code = robot.rm_delete_robot_arm()
        if code != 0:
            raise RuntimeError(f'释放连接失败，SDK 状态码：{code}')

    print('\n耗时单位：ms；P95表示95%的成功读取耗时不超过该数值。')
    print(f"{'接口':<30} {'样本':>5} {'失败':>4} {'中位数':>9} {'P95':>9} {'最大':>9} {'标准差':>9} {'>8ms':>6} {'>10ms':>6}")
    summary = {}
    for name, _ in methods:
        values = np.asarray(samples[name])
        if not len(values):
            print(f'{name:<30} 无有效样本，正式失败={failures[name]}：{last_error.get(name, "未完成采样")}')
            continue
        median, p95 = np.percentile(values, [50, 95])
        maximum, std = float(values.max()), float(values.std())
        print(f'{name:<30} {len(values):5d} {failures[name]:4d} {median:9.3f} {p95:9.3f} '
              f'{maximum:9.3f} {std:9.3f} {np.count_nonzero(values > 8):6d} {np.count_nonzero(values > 10):6d}')
        if name in last_error:
            print(f'  最近错误：{last_error[name]}')
        if len(values) == sample_count and not failures[name]:
            summary[name] = (median, std)
    if summary:
        print('\n最快（中位数最小）：', min(summary, key=lambda name: summary[name][0]))
        print('抖动最小（标准差最小）：', min(summary, key=lambda name: (summary[name][1], summary[name][0])))
    print('规划查询仅在类型0/1时返回关节角，不能无条件代替关节专用接口。')
    print('以上比较的是单次查询耗时，不代表能保证125 Hz完整控制周期。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
