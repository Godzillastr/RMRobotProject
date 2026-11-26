"""读取实际关节角，输出法兰相对基座的 XYZ（m）和位姿矩阵；不使能、不运动。"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.robot_arm.interface import RobotArm
from modules.robot_arm.realman import RealManRobotArm
from modules.algorithm.kinematics import RM65Kinematics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', default='192.168.1.19', help='机械臂实际 IP 地址，默认 192.168.1.19')
    parser.add_argument('--model', default='RM65-B', help='实际 RM65 型号，默认 RM65-B')
    parser.add_argument('--port', type=int, default=8080, help='API2 端口，默认 8080')
    args = parser.parse_args(argv)
    if not args.ip.strip():
        parser.error('--ip 不能为空')
    if not 1 <= args.port <= 65535:
        parser.error('--port 必须为 1–65535 的整数')

    robot: RobotArm | None = None
    result = 0
    try:
        kinematics = RM65Kinematics(args.model)
        robot = RealManRobotArm(args.ip, model=args.model, port=args.port, read_only=True)
        robot.connect()
        joint = robot.get_joint()
        flange_pose = kinematics.forward(joint)
        state = {
            'joint_rad': list(joint),
            'position_base_flange_m': {
                'x': float(flange_pose[0, 3]),
                'y': float(flange_pose[1, 3]),
                'z': float(flange_pose[2, 3]),
            },
            'T_base_flange': flange_pose.tolist(),
            'position_unit': 'm',
        }
        print(json.dumps(state, ensure_ascii=False, indent=2))
    except Exception as exc:
        print(f'机械臂检查失败：{exc}', file=sys.stderr)
        result = 1
    finally:
        if robot is not None:
            try:
                robot.disconnect()
            except Exception as exc:
                print(f'释放连接失败：{exc}', file=sys.stderr)
                result = 1
    return result


if __name__ == '__main__':
    raise SystemExit(main())
