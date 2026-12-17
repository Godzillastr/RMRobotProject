"""单独测试 GaiaHand20 食指 J3：以当前姿态为起点小幅运动并读回角度。"""

import argparse
from contextlib import contextmanager
from functools import partial
from math import degrees

from replay_rm65_gaia_hardware import (DEFAULT_HAND_PORT, HAND_PROBE_STEP_DEG,
                                       probe_hand_from_current, run_standalone)
from replay_rm65_gaia_demo import OUTPUT

HAND_MODEL = OUTPUT / 'assets/gaia_tool_urdf/gaiahand20_right.urdf'


@contextmanager
def view_hand_feedback(joint_names, measured):
    import mujoco
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(HAND_MODEL))
    data = mujoco.MjData(model)
    addresses = [int(model.joint(name).qposadr[0]) for name in joint_names]
    drivers = [joint_names.index(f'right_{finger}_joint_3')
               for finger in ('index', 'middle', 'ring', 'little')]
    followers = [int(model.joint(joint_names[i][:-1] + '4').qposadr[0]) for i in drivers]
    index_j3 = joint_names.index('right_index_joint_3')

    def set_pose(angles):
        data.qpos[addresses] = angles
        for address, driver in zip(followers, drivers):
            data.qpos[address] = angles[driver]
        mujoco.mj_forward(model, data)

    set_pose(measured)
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = model.stat.center
            window.cam.distance = .45
            window.cam.azimuth, window.cam.elevation = 110, -12
            window.opt.geomgroup[0] = 0

        def update(angles):
            if not window.is_running():
                raise RuntimeError('MuJoCo 窗口已关闭，测试结束。')
            with window.lock():
                set_pose(angles)
            window.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, None,
                              'GaiaHand live feedback\nIndex J3', f'\n{degrees(angles[index_j3]):.2f} deg'))
            window.sync()

        update(measured)
        yield update


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hand-port', default=DEFAULT_HAND_PORT, help='右手机械手的实际串口')
    parser.add_argument('--mechanical-zero', action='store_true', help='先执行 GaiaHand 硬件置零并确认停稳')
    parser.add_argument('--hand-unicast', action='store_true', help='逐轴发送，默认使用广播')
    parser.add_argument('--step-deg', type=float, default=HAND_PROBE_STEP_DEG,
                        help='食指 J3 移动幅度，单位度（默认 %(default)g）')
    parser.add_argument('--hold-s', type=float, default=0.,
                        help='到位后停留再返回起点，单位秒（默认 %(default)g）')
    parser.add_argument('--view', action='store_true', help='在 MuJoCo 显示 GaiaHand 的实时角度反馈')
    args = parser.parse_args(argv)
    action = partial(probe_hand_from_current, view_factory=view_hand_feedback) if args.view else probe_hand_from_current
    return run_standalone(action, args)


if __name__ == '__main__':
    raise SystemExit(main())
