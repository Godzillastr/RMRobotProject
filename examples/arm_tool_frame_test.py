"""查询当前工具坐标系名称和相对法兰的 TCP 位姿；不使能、不运动。

直接运行本文件，连接参数在 main() 开头修改。
工具位姿顺序为 [x, y, z, rx, ry, rz]，前三项为米，后三项为弧度。
"""
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vendor.realman import create_robot


def _has_valid_handle(sdk):
    try:
        handle_id = sdk.handle.contents.id
        return type(handle_id) is int and handle_id >= 0
    except (AttributeError, ValueError, TypeError):
        return False


def main():
    robot_ip = '192.168.1.19'  # 机械臂控制器 IP。
    robot_port = 8080  # API2 网络端口。

    sdk = None
    connected = False
    result = 0
    try:
        sdk = create_robot()
        handle = sdk.rm_create_robot_arm(robot_ip, robot_port)
        handle_id = getattr(handle, 'id', None)
        if type(handle_id) is not int or handle_id < 0:
            raise RuntimeError('SDK 未返回有效连接句柄')
        connected = True
        code, tool = sdk.rm_get_current_tool_frame()
        if type(code) is not int or code != 0:
            raise RuntimeError(f'读取当前工具坐标系失败，状态码：{code}')
        name = tool['name']
        if not isinstance(name, str) or not name.strip():
            raise ValueError('控制器返回了空的工具名称')
        pose = [float(value) for value in tool['pose']]
        if len(pose) != 6 or not all(math.isfinite(value) for value in pose):
            raise ValueError('控制器返回的工具位姿必须是六个有限数值')
        print(json.dumps({
            'tool_name': name,
            'tool_pose_m_rad': pose,
            'pose_order': ['x', 'y', 'z', 'rx', 'ry', 'rz'],
            'position_unit': 'm',
            'orientation_unit': 'rad',
        }, ensure_ascii=False, indent=2, allow_nan=False))
        print('\n将下面一行复制到 human_robot_interaction.py 的 main() 参数区：')
        print(f'tool_name = {name!r}')
        if any(abs(value) > 1e-6 for value in pose):
            print('当前工具有非零偏移：导纳配置中的 tool_transform 也需要与此位姿一致。')
    except Exception as exc:
        print(f'工具坐标系查询失败：{exc}', file=sys.stderr)
        result = 1
    finally:
        # SDK 创建过程中发生中断时，也可能已经持有有效连接。
        if sdk is not None and (connected or _has_valid_handle(sdk)):
            try:
                code = sdk.rm_delete_robot_arm()
                if type(code) is not int or code != 0:
                    raise RuntimeError(f'SDK 状态码：{code}')
            except Exception as exc:
                print(f'释放连接失败：{exc}', file=sys.stderr)
                result = 1
    return result


if __name__ == '__main__':
    raise SystemExit(main())
