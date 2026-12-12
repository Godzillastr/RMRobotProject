"""Bounded online hand/arm IK and an explicit tracking-loss pause latch."""
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scripts.rm65_gaia_skeleton_solver import ArmHandKinematics, rotation_error
from .scene import FINGERS, HAND_NAMES, TIP_OFFSETS, UNIT_TO_M
from .streams import DEFAULT_RIGID_NAME, matching_rigids

DEFAULT_BASE_ORIGIN_MOCAP = (.1, 0., .6)


def pose_matrix(position, rotation):
    p, r = np.asarray(position, float), np.asarray(rotation, float)
    if (p.shape != (3,) or r.shape != (3, 3) or not np.isfinite(np.r_[p, r.ravel()]).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1., atol=1e-5)):
        raise ValueError('位置或旋转矩阵无效')
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = r, p
    return result


def mocap_to_sim(up='y', base_origin=(0., 0., 0.)):
    """Map a right-handed mocap world to the simulation's Z-up base frame."""
    if up not in ('y', 'z'):
        raise ValueError('动捕向上轴需要 y/z')
    origin = np.asarray(base_origin, float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('基座在动捕世界中的原点需要三个有限米制坐标')
    rotation = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]) if up == 'y' else np.eye(3)
    return pose_matrix(-rotation @ origin, rotation)


def palm_basis(points):
    points = np.asarray(points, float)
    across = points[5] - points[17]
    length = np.linalg.norm(across)
    if length < 1e-5:
        raise ValueError('手掌横向基准退化')
    across /= length
    forward = points[[5, 9, 13, 17]].mean(axis=0) - points[0]
    forward -= across * np.dot(forward, across)
    length = np.linalg.norm(forward)
    if length < 1e-5:
        raise ValueError('手掌纵向基准退化')
    forward /= length
    return np.column_stack((across, forward, np.cross(across, forward)))


def rigid_pose(data, name, unit, offset):
    bodies = matching_rigids(data.get('rigid_bodies', []), name)
    if len(bodies) != 1 or bodies[0].get('is_tracked') is not True:
        raise ValueError(f'需要唯一且已跟踪的方块刚体 {name}')
    b = bodies[0]
    q = np.array([b[k] for k in ('qx', 'qy', 'qz', 'qw')], float)
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError('方块四元数无效')
    p = np.array([b[k] for k in 'xyz'], float) * UNIT_TO_M[unit]
    return pose_matrix(p, Rotation.from_quat(q).as_matrix()) @ offset


class TeleopController:
    def __init__(self, scene, *, rigid_name=DEFAULT_RIGID_NAME, unit='mm', rigid_to_cube=None,
                 hand_scale=1., max_age=.3, max_nfev=12, fixed_arm=False,
                 alignment='world', mocap_up='y', base_origin_mocap=DEFAULT_BASE_ORIGIN_MOCAP):
        if unit not in UNIT_TO_M or not np.isfinite(hand_scale) or hand_scale <= 0:
            raise ValueError('需要明确位置单位和有限正手部缩放')
        self.scene, self.unit, self.rigid_name = scene, unit, rigid_name
        self.offset = np.eye(4) if rigid_to_cube is None else np.asarray(rigid_to_cube, float)
        pose_matrix(self.offset[:3, 3], self.offset[:3, :3])
        self.hand_scale, self.max_age, self.max_nfev = hand_scale, max_age, max_nfev
        self.fixed_arm = fixed_arm
        if alignment not in ('world', 'hand'):
            raise ValueError('对齐模式需要 world/hand')
        self.alignment, self.mocap_up = alignment, mocap_up
        self.fixed_world_from_mocap = mocap_to_sim(mocap_up, base_origin_mocap)
        self.base_origin_mocap = np.asarray(base_origin_mocap, float).copy()
        self.kin = ArmHandKinematics(scene.model, dict(control_names=HAND_NAMES, tip_offsets_m=TIP_OFFSETS))
        self.velocity_limit = np.r_[np.full(6, .6), np.full(16, 1.5)]
        self.acceleration_limit = np.r_[np.full(6, 4.), np.full(16, 8.)]
        self.commanded = scene.initial_ctrl.copy()
        self.desired = self.commanded.copy()
        self.velocity = np.zeros(22)
        self.running, self.initialized_cube = False, False
        self.reason = 'WAITING: Space to engage'
        self.last_stamp = None
        self.engaged_received_ns = 0
        self.diagnostics = {}
        self.world_from_mocap = self.fixed_world_from_mocap.copy()

    def _observation(self, message, now_ns):
        if message is None or not 0 <= now_ns - message['received_ns'] <= self.max_age * 1e9:
            raise ValueError('STALE: mocap data missing or expired')
        data = message['data']
        if not data.get('valid'):
            raise ValueError('INVALID: ' + str(data.get('reason', 'hand observations missing')))
        points = np.asarray(data['points'], float)
        if points.shape != (21, 3) or not np.isfinite(points).all():
            raise ValueError('手部需要 21 个有效三维点')
        hand = pose_matrix(data['wrist_position'], data['wrist_rotation'])
        cube = rigid_pose(data, self.rigid_name, self.unit, self.offset)
        return points, hand, cube

    def robot_points(self, q):
        k = self.kin.evaluate(q)
        r, p = k['wrist_rotation'], k['wrist']
        points = [np.zeros(3)]
        for i, f in enumerate(FINGERS):
            for j in (1, 2, 3):
                points.append((self.kin.data.body(f'right_{f}_link_{j}').xpos - p) @ r)
            points.append((k['tips'][i] - p) @ r)
        return np.asarray(points)

    def engage(self, message, *, now_ns=None):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        points, hand, cube = self._observation(message, now_ns)
        q = np.clip(self.scene.data.qpos[self.scene.control_qpos], *self.kin.bounds)
        robot_points = self.robot_points(q)
        k = self.kin.evaluate(q)
        self.hand_alignment = palm_basis(robot_points) @ palm_basis(points).T
        self.world_from_mocap = self.fixed_world_from_mocap.copy()
        if self.alignment == 'hand':
            self.world_from_mocap[:3, :3] = k['wrist_rotation'] @ self.hand_alignment @ hand[:3, :3].T
            self.world_from_mocap[:3, 3] = k['wrist'] - self.world_from_mocap[:3, :3] @ hand[:3, 3]
        reference = self.world_from_mocap @ cube
        if not self.initialized_cube:
            self.scene.set_cube_pose(reference)
            self.scene.place_worktable(reference)
            self.initialized_cube = True
        self.scene.set_reference(reference)
        self.commanded, self.desired = q.copy(), q.copy()
        self.velocity[:] = 0.
        self.last_stamp = None
        self.engaged_received_ns = message['received_ns']
        self.running, self.reason = True, 'RUNNING'

    def check_stream(self, frames, *, now_ns=None):
        """Validate freshness plus every observed loss since explicit engagement."""
        if not self.running:
            return
        # Snapshot the frame before taking a real clock reading: a reader may
        # publish a newer timestamp between a caller's clock and mailbox read.
        message = frames.get('mocap', now_ns=now_ns, max_age=self.max_age)
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        fault = frames.fault_since(self.engaged_received_ns)
        if fault:
            self.pause('TRACKING LOST: ' + str(fault['reason']))
            return
        try:
            self._observation(message, now_ns)
        except (ValueError, KeyError, TypeError) as error:
            self.pause(str(error))

    def targets(self, message):
        data = message['data']
        hand = pose_matrix(data['wrist_position'], data['wrist_rotation'])
        mapped = self.world_from_mocap @ hand
        wrist_rotation = mapped[:3, :3] @ self.hand_alignment.T
        points = np.asarray(data['points'], float)
        tips = points[[4, 8, 12, 16, 20]] * self.hand_scale @ mapped[:3, :3].T + mapped[:3, 3]
        return dict(wrist=mapped[:3, 3], rotation=wrist_rotation, tips=tips)

    def pause(self, reason='PAUSED: Space to re-engage'):
        self.running, self.reason = False, reason
        self.velocity[:] = 0.

    def reset(self):
        self.scene.reset()
        self.initialized_cube = False
        self.commanded = self.scene.initial_ctrl.copy()
        self.desired = self.commanded.copy()
        self.pause('RESET: Space to engage')

    def update(self, message, *, now_ns=None):
        if not self.running:
            return False
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        try:
            _, _, cube = self._observation(message, now_ns)
        except (ValueError, KeyError, TypeError) as error:
            self.pause(str(error))
            return False
        if message['received_ns'] == self.last_stamp:
            return False
        self.last_stamp = message['received_ns']
        self.scene.set_reference(self.world_from_mocap @ cube)
        target = self.targets(message)
        previous = self.desired.copy()
        columns = np.arange(6, 22) if self.fixed_arm else np.arange(22)
        cached = {}

        def evaluate(x):
            if 'x' in cached and np.array_equal(x, cached['x']):
                return cached['residual'], cached['jac']
            q = previous.copy()
            q[columns] = x
            k = self.kin.evaluate(q, derivatives=True)
            angle, angle_jac = rotation_error(k['wrist_rotation'], target['rotation'], k['wrist_rotation_jac'])
            pinch = target['tips'][1:] - target['tips'][:1]
            residual = np.r_[(k['wrist'] - target['wrist']) / .008, angle / .3,
                              ((k['tips'] - target['tips']) / .015).ravel(),
                              ((k['tips'][1:] - k['tips'][:1] - pinch) / .012).ravel(),
                              .15 * (q - previous)]
            jac = np.vstack((k['wrist_jac'] / .008, angle_jac / .3,
                             k['tip_jac'].reshape(-1, 22) / .015,
                             (k['tip_jac'][1:] - k['tip_jac'][:1]).reshape(-1, 22) / .012,
                             .15 * np.eye(22)))[:, columns]
            cached.update(x=x.copy(), residual=residual, jac=jac)
            return residual, jac

        started = time.perf_counter()
        initial_cost = np.linalg.norm(evaluate(previous[columns])[0])
        result = least_squares(lambda x: evaluate(x)[0], previous[columns], jac=lambda x: evaluate(x)[1],
                               bounds=self.kin.bounds[:, columns], max_nfev=self.max_nfev,
                               ftol=1e-4, xtol=1e-4, gtol=1e-4)
        if (np.isfinite(result.x).all() and np.isfinite(result.fun).all()
                and np.linalg.norm(result.fun) <= initial_cost + 1e-8):
            self.desired[columns] = result.x
        k = self.kin.evaluate(self.desired)
        self.diagnostics = dict(solve_ms=(time.perf_counter() - started) * 1000,
                                tip_error_mm=(np.linalg.norm(k['tips'] - target['tips'], axis=1) * 1000).tolist(),
                                wrist_error_mm=float(np.linalg.norm(k['wrist'] - target['wrist']) * 1000),
                                converged=bool(result.success), nfev=int(result.nfev))
        return True

    def command(self, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('控制步长必须为有限正数')
        if not self.running:
            return self.commanded
        error = self.desired - self.commanded
        speed = np.minimum(self.velocity_limit, np.sqrt(2 * self.acceleration_limit * np.abs(error)))
        wanted = np.sign(error) * np.minimum(speed, np.abs(error) / dt)
        self.velocity += np.clip(wanted - self.velocity, -self.acceleration_limit * dt, self.acceleration_limit * dt)
        self.commanded = np.clip(self.commanded + self.velocity * dt, *self.kin.bounds)
        return self.commanded
