"""Build an actuated contact scene from the existing assembled URDF and STL."""
from dataclasses import dataclass
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URDF = ROOT / 'workflow/output/assets/gaia_tool_urdf/rm65b_gaia20_fitted_preview.urdf'
DEFAULT_STL = ROOT / 'workflow/output/build/distribution/RobotProject/workflow/output/gaia_tool_urdf/方块.stl'
FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
ARM_NAMES = tuple(f'joint{i}' for i in range(1, 7))
HAND_NAMES = tuple(f'right_{f}_joint_{i}' for f in FINGERS
                   for i in range(1, 5 if f == 'thumb' else 4))
TIP_OFFSETS = {f: [.0506 if f == 'thumb' else .0271, -.0051 if f == 'thumb' else -.005, 0.]
               for f in FINGERS}  # Existing mesh tip proxies, not measured pad centers.
# Initial horizontal reach: mocap -Z (Y-up), i.e. simulation +Y.
# J1 is adjusted from the original seed; the base coordinate frame stays fixed.
ARM_SEED = [-1.5637055253154035, -.0148528, .9682912, -.0228289, .6174626, .0177675]
UNIT_TO_M = {'mm': .001, 'cm': .01, 'm': 1.}
FINGERTIP_CONTACT_PRESETS = {
    'rigid': dict(
        friction=(.8, .005, .0001),
        solref=(.008, 1.),
        solimp=(.95, .99, .001),
        condim=4,
        priority=0,
        impratio=1.0,
        noslip_iterations=0,
    ),
    'silicone': dict(
        friction=(1.2, .025, .002),
        solref=(.008, 1.),
        solimp=(.95, .99, .001),
        condim=6,
        priority=1,
        impratio=10.0,
        noslip_iterations=3,
    ),
}


def resolve_fingertip_contact(spec=None):
    """Resolve preset name or override dict for distal fingertip contact physics."""
    if spec is None:
        return dict(FINGERTIP_CONTACT_PRESETS['rigid'], preset='rigid')
    if isinstance(spec, str):
        if spec not in FINGERTIP_CONTACT_PRESETS:
            raise ValueError(f'未知指腹接触预设：{spec}；可选 {tuple(FINGERTIP_CONTACT_PRESETS)}')
        return dict(FINGERTIP_CONTACT_PRESETS[spec], preset=spec)
    if not isinstance(spec, dict):
        raise ValueError('fingertip_contact 需为预设名称或参数字典')
    base_name = spec.get('preset', 'rigid')
    if base_name not in FINGERTIP_CONTACT_PRESETS:
        raise ValueError(f'未知指腹接触预设：{base_name}')
    resolved = dict(FINGERTIP_CONTACT_PRESETS[base_name], preset=base_name)
    for key in ('friction', 'solref', 'solimp', 'condim', 'priority', 'impratio', 'noslip_iterations'):
        if key in spec and spec[key] is not None:
            resolved[key] = spec[key]
    friction = np.asarray(resolved['friction'], float)
    solref = np.asarray(resolved['solref'], float)
    solimp = np.asarray(resolved['solimp'], float)
    condim = int(resolved['condim'])
    priority = int(resolved['priority'])
    impratio = float(resolved['impratio'])
    noslip = int(resolved['noslip_iterations'])
    if friction.shape != (3,) or not np.isfinite(friction).all() or np.any(friction < 0):
        raise ValueError('指腹 friction 需为三个有限非负数 (slide, torsion, roll)')
    if solref.shape != (2,) or not np.isfinite(solref).all() or solref[0] <= 0 or solref[1] <= 0:
        raise ValueError('指腹 solref 需为两个有限正数 (timeconst, dampratio)')
    if solimp.shape != (3,) or not np.isfinite(solimp).all() or np.any(solimp <= 0):
        raise ValueError('指腹 solimp 需为三个有限正数')
    if condim not in (1, 3, 4, 6):
        raise ValueError('指腹 condim 需为 1、3、4 或 6')
    if not np.isfinite(impratio) or impratio <= 0 or noslip < 0:
        raise ValueError('指腹 impratio 须为正数且 noslip_iterations 须非负')
    return dict(preset=base_name, friction=tuple(float(x) for x in friction),
                solref=tuple(float(x) for x in solref), solimp=tuple(float(x) for x in solimp),
                condim=condim, priority=priority, impratio=impratio, noslip_iterations=noslip)


def numbers(values):
    return ' '.join(format(float(v), '.12g') for v in np.ravel(values))


def stl_bounds(path, unit):
    """Read binary STL dimensions explicitly; never guess an STL length unit."""
    raw = Path(path).read_bytes()
    if len(raw) < 84 or unit not in UNIT_TO_M:
        raise ValueError('需要二进制 STL 和明确的 mm/cm/m 单位')
    count = struct.unpack_from('<I', raw, 80)[0]
    if count < 4 or len(raw) != 84 + count * 50:
        raise ValueError('STL 不是有效的二进制三角网格；请重新导出为 binary STL')
    dtype = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    points = np.frombuffer(raw, dtype, offset=84)['vertices'].reshape(-1, 3).astype(float) * UNIT_TO_M[unit]
    if not np.isfinite(points).all() or np.any(np.ptp(points, axis=0) <= 0):
        raise ValueError('STL 含非有限值或退化尺寸')
    return points.min(axis=0), points.max(axis=0)


def _distal_box(model, finger):
    """Conservative whole-distal sensing volume, replaceable by measured pads."""
    body = model.body(f'right_{finger}_link_4').id
    vertices = []
    for gid in np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0)):
        mesh = model.geom_dataid[gid]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        r = Rotation.from_quat(model.geom_quat[gid][[1, 2, 3, 0]]).as_matrix()
        vertices.append(model.mesh_vert[start:start + count] @ r.T + model.geom_pos[gid])
    if not vertices:
        raise ValueError(f'{finger} 末端没有网格碰撞几何')
    points = np.concatenate(vertices)
    low, high = points.min(axis=0), points.max(axis=0)
    return dict(pos=((low + high) / 2).tolist(), size=((high - low) / 2 + .002).tolist())


@dataclass
class SimulationScene:
    model: object
    data: object
    xml: str
    cube_halfsize: np.ndarray
    pads: dict

    def __post_init__(self):
        self.control_names = list(ARM_NAMES + HAND_NAMES)
        self.control_qpos = np.array([self.model.jnt_qposadr[self.model.joint(n).id]
                                      for n in self.control_names])
        self.initial_ctrl = np.clip(np.r_[ARM_SEED, np.full(16, .15)],
                                    self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        self.home_qpos = self.model.qpos0.copy()
        self.home_qpos[self.control_qpos] = self.initial_ctrl
        for f in FINGERS[1:]:
            self.home_qpos[self.model.joint(f'right_{f}_joint_4').qposadr[0]] = self.initial_ctrl[
                self.control_names.index(f'right_{f}_joint_3')]
        self.reset()

    def set_cube_pose(self, pose):
        pose = np.asarray(pose, float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError('方块位姿必须是有限 4x4 矩阵')
        joint = self.model.joint('cube_free')
        start = joint.qposadr[0]
        self.data.qpos[start:start + 3] = pose[:3, 3]
        self.data.qpos[start + 3:start + 7] = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
        self.data.qvel[joint.dofadr[0]:joint.dofadr[0] + 6] = 0.
        self.set_reference(pose)
        mujoco.mj_forward(self.model, self.data)

    def set_reference(self, pose):
        identity = self.model.body('cube_reference').mocapid[0]
        self.data.mocap_pos[identity] = pose[:3, 3]
        self.data.mocap_quat[identity] = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]

    def reset(self, cube_pose=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home_qpos
        self.data.ctrl[:] = self.initial_ctrl
        mujoco.mj_forward(self.model, self.data)
        if cube_pose is None:
            cube_pose = np.eye(4)
            wrist = self.data.body('right_base_link').xpos
            forward = wrist[:2] - self.data.body('base_link').xpos[:2]
            length = np.linalg.norm(forward)
            forward = forward / length if length > 1e-8 else np.array([0., 1.])
            cube_pose[:3, 3] = wrist + np.r_[.18 * forward, -.14]
        self.set_cube_pose(cube_pose)
        self.place_worktable(cube_pose)

    def place_worktable(self, cube_pose):
        # A mocap body participates in runtime broad-phase updates. Mutating a
        # world geom's pos alone leaves its compiled static BVH out of date.
        height = np.abs(cube_pose[:3, :3]) @ self.cube_halfsize
        identity = self.model.body('worktable_frame').mocapid[0]
        self.data.mocap_pos[identity] = [*cube_pose[:2, 3], cube_pose[2, 3] - height[2] - .025]
        self.data.mocap_quat[identity] = [1., 0., 0., 0.]
        mujoco.mj_forward(self.model, self.data)

    def step(self, ctrl, *, steps=1):
        ctrl = np.asarray(ctrl, float)
        if ctrl.shape != (self.model.nu,) or not np.isfinite(ctrl).all():
            raise ValueError('控制目标需要 22 个有限关节角')
        if (np.any(ctrl < self.model.actuator_ctrlrange[:, 0])
                or np.any(ctrl > self.model.actuator_ctrlrange[:, 1])):
            raise ValueError('控制目标超出关节限位')
        self.data.ctrl[:] = ctrl
        mujoco.mj_step(self.model, self.data, nstep=steps)

    def forces(self):
        return {f: float(self.data.sensor(f'{f}_touch').data[0]) for f in FINGERS}

    def save(self, path):
        """Export a reloadable MJCF; assets use absolute paths."""
        Path(path).write_text(self.xml, encoding='utf-8')


def build_scene(stl=DEFAULT_STL, *, urdf=DEFAULT_URDF, mass=.1, stl_unit='mm', pads=None,
                fingertip_contact=None):
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError('方块质量必须为有限正数，单位 kg')
    tip_contact = resolve_fingertip_contact(fingertip_contact)
    distal_names = {f'right_{f}_link_4' for f in FINGERS}
    stl, urdf = Path(stl).resolve(), Path(urdf).resolve()
    low, high = stl_bounds(stl, stl_unit)
    halfsize, center = (high - low) / 2, (high + low) / 2
    spec = mujoco.MjSpec.from_file(str(urdf))
    spec.compiler.fusestatic = False
    imported = spec.compile()
    root = ET.fromstring(spec.to_xml())
    root.set('model', 'rm65_gaia_live_simulation')
    compiler = root.find('compiler')
    compiler.set('fusestatic', 'false')
    option_attrs = dict(timestep='0.001', integrator='implicitfast',
                        solver='Newton', iterations='80', gravity='0 0 -9.81', cone='elliptic')
    if tip_contact['impratio'] != 1.0:
        option_attrs['impratio'] = numbers([tip_contact['impratio']])
    if tip_contact['noslip_iterations'] > 0:
        option_attrs['noslip_iterations'] = str(tip_contact['noslip_iterations'])
    ET.SubElement(root, 'option', **option_attrs)
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='1280', offheight='960')
    asset, world = root.find('asset'), root.find('worldbody')
    for mesh in asset.findall('mesh'):
        path = Path(mesh.get('file'))
        mesh.set('file', str(path if path.is_absolute() else urdf.parent / path))
    ET.SubElement(asset, 'mesh', name='cube_stl', file=str(stl), scale=numbers([UNIT_TO_M[stl_unit]] * 3))
    ET.SubElement(asset, 'material', name='table_material', rgba='.25 .28 .32 1')
    ET.SubElement(world, 'light', pos='0 0 2', dir='0 0 -1', diffuse='.8 .8 .8')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='2 2 .1',
                  contype='4', conaffinity='3', rgba='.15 .17 .20 1', group='1')
    resolved_pads = {}
    for body in world.iter('body'):
        body.set('gravcomp', '1')
        body_name = body.get('name', '')
        is_distal = body_name in distal_names
        for i, geom in enumerate(body.findall('geom')):
            geom.set('name', f'{body_name}_geom_{i}')
            if geom.get('contype', '1') != '0':
                if is_distal:
                    geom.attrib.update(
                        contype='1', conaffinity='6',
                        friction=numbers(tip_contact['friction']),
                        solref=numbers(tip_contact['solref']),
                        solimp=numbers(tip_contact['solimp']),
                        condim=str(tip_contact['condim']),
                        priority=str(tip_contact['priority']),
                    )
                else:
                    geom.attrib.update(contype='1', conaffinity='6', friction='.8 .005 .0001',
                                       solref='.008 1', solimp='.95 .99 .001', condim='4')
        for joint in body.findall('joint'):
            arm = joint.get('name') in ARM_NAMES
            joint.attrib.update(damping='1' if arm else '.04', armature='.05' if arm else '.001',
                                actuatorfrclimited='false')
        name = body.get('name', '')
        for f in FINGERS:
            if name != f'right_{f}_link_4':
                continue
            region = (pads or {}).get(f, _distal_box(imported, f))
            pos, size = np.asarray(region['pos'], float), np.asarray(region['size'], float)
            quat = np.asarray(region.get('quat', [1, 0, 0, 0]), float)
            if (pos.shape != (3,) or size.shape != (3,) or quat.shape != (4,)
                    or not np.isfinite(np.r_[pos, size, quat]).all() or np.any(size <= 0)
                    or np.linalg.norm(quat) < 1e-8):
                raise ValueError(f'{f} 指腹配置需要有限 pos、正 size 和非零 quat')
            quat = quat / np.linalg.norm(quat)
            resolved_pads[f] = dict(pos=pos.tolist(), size=size.tolist(), quat=quat.tolist())
            ET.SubElement(body, 'site', name=f'{f}_pad', type='box', pos=numbers(pos),
                          size=numbers(size), quat=numbers(quat), rgba='.1 .9 .4 .2', group='3')
    equality, actuators, sensors = ET.SubElement(root, 'equality'), ET.SubElement(root, 'actuator'), ET.SubElement(root, 'sensor')
    for f in FINGERS[1:]:
        ET.SubElement(equality, 'joint', name=f'{f}_coupling', joint1=f'right_{f}_joint_4',
                      joint2=f'right_{f}_joint_3', polycoef='0 1 0 0 0', solref='.004 1')
    for name in ARM_NAMES + HAND_NAMES:
        arm = name in ARM_NAMES
        lo, hi = imported.joint(name).range
        if name.endswith('_joint_3') and 'thumb' not in name:
            follower = name[:-1] + '4'
            lo, hi = max(lo, imported.joint(follower).range[0]), min(hi, imported.joint(follower).range[1])
        ET.SubElement(actuators, 'position', name=name, joint=name, kp='350' if arm else '3',
                      kv='35' if arm else '.12', ctrllimited='true', ctrlrange=numbers([lo, hi]),
                      forcelimited='true', forcerange='-60 60' if arm else '-1.2 1.2')
    for f in FINGERS:
        ET.SubElement(sensors, 'touch', name=f'{f}_touch', site=f'{f}_pad')
    cube = ET.SubElement(world, 'body', name='cube', pos='-.45 0 .5')
    ET.SubElement(cube, 'freejoint', name='cube_free')
    ET.SubElement(cube, 'geom', name='cube_surface', type='mesh', mesh='cube_stl',
                  pos=numbers(-center), mass=str(mass), contype='2', conaffinity='5',
                  friction='.8 .005 .0001', solref='.008 1', solimp='.95 .99 .001',
                  condim='4', rgba='.2 .55 .95 1', group='1')
    ghost = ET.SubElement(world, 'body', name='cube_reference', mocap='true', pos='-.45 0 .5')
    ET.SubElement(ghost, 'geom', name='cube_reference_visual', type='mesh', mesh='cube_stl',
                  pos=numbers(-center), contype='0', conaffinity='0', mass='0',
                  rgba='1 .65 .1 .18', group='2')
    table = ET.SubElement(world, 'body', name='worktable_frame', mocap='true', pos='-.45 0 .4')
    ET.SubElement(table, 'geom', name='worktable', type='box',
                  size=numbers([2 * halfsize[0], 2 * halfsize[1], .025]),
                  contype='4', conaffinity='3', material='table_material',
                  friction='.8 .005 .0001', solref='.008 1', group='1')
    ET.indent(root)
    xml = ET.tostring(root, encoding='unicode')
    model = mujoco.MjModel.from_xml_string(xml)
    return SimulationScene(model, mujoco.MjData(model), xml, halfsize, resolved_pads)
