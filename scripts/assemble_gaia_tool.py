"""Build a URDF for the RM65 flange, two plates, KWR57B and right GaiaHand20."""

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


DOCUMENTS = Path.home() / '文档'
PLATES = DOCUMENTS / 'connection_plates_urdf'
HAND = (DOCUMENTS / 'Hand_Motion/Hand_data/resources/robots/hands/gaia_hand'
        / 'gaiahand20_right.urdf')
INTERFACES = ('flange_to_plate1', 'plate1_to_sensor', 'sensor_to_plate2', 'plate2_to_hand')


def link_names(robot):
    return {link.attrib['name'] for link in robot.findall('link')}


def load_robot(path, packages):
    path = path.expanduser().resolve(strict=True)
    robot = ET.parse(path).getroot()
    if robot.tag != 'robot':
        raise ValueError(f'{path} 的根节点必须为 robot')
    for mesh in robot.iter('mesh'):
        filename = mesh.attrib['filename']
        if filename.startswith('package://'):
            package, _, asset = filename.removeprefix('package://').partition('/')
            if package not in packages:
                raise ValueError(f'请指定 --package {package}=该 ROS 包的根目录')
            resolved = packages[package] / asset
        else:
            resolved = path.parent / filename
        mesh.set('filename', str(resolved.resolve(strict=True)))
    return robot


def fixed(robot, name, parent, child, pose):
    joint = ET.SubElement(robot, 'joint', name=name, type='fixed')
    ET.SubElement(joint, 'parent', link=parent)
    ET.SubElement(joint, 'child', link=child)
    ET.SubElement(joint, 'origin', **{
        key: ' '.join(map(str, pose[key])) for key in ('xyz', 'rpy')
    })


def poses_from_file(path):
    poses = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(poses, dict) or set(poses) != set(INTERFACES):
        raise ValueError(f'位姿 JSON 必须包含这四个接口：{", ".join(INTERFACES)}')
    for joint, pose in poses.items():
        if not isinstance(pose, dict) or set(pose) != {'xyz', 'rpy'}:
            raise ValueError(f'{joint} 必须包含 xyz 和 rpy')
        for key, values in pose.items():
            if (not isinstance(values, list) or len(values) != 3
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                raise ValueError(f'{joint}.{key} 必须是三个有限数值')
    return poses


def assemble(args):
    packages = {'gaiahand20_right': args.hand.expanduser().resolve().parent}
    for entry in args.package:
        name, separator, path = entry.partition('=')
        if not separator or not name or not path:
            raise ValueError('--package 的格式为 包名=目录')
        packages[name] = Path(path).expanduser()

    robot = ET.Element('robot', name='rm65_gaia20_exploded' if args.exploded else 'rm65_gaia20')
    if args.arm:
        arm = load_robot(args.arm, packages)
        if args.flange_link not in link_names(arm):
            raise ValueError(f'机械臂 URDF 中找不到法兰 link：{args.flange_link}')
        robot.extend(arm)
    else:
        ET.SubElement(robot, 'link', name='rm65_flange')

    # Keep resolved mesh paths and fixed frames when MuJoCo reads the URDF.
    simulator = robot.find('mujoco')
    if simulator is None:
        simulator = ET.SubElement(robot, 'mujoco')
    compiler = simulator.find('compiler')
    if compiler is None:
        compiler = ET.SubElement(simulator, 'compiler')
    # Several Gaia links have zero inertia in the source export. The floor
    # allows geometric preview while leaving the source URDF tensors intact.
    compiler.attrib.update(strippath='false', discardvisual='false', fusestatic='false',
                           boundinertia='1e-9', balanceinertia='true')

    plate1 = load_robot(args.plates / 'plate_1_2.urdf', packages)
    plate2 = load_robot(args.plates / 'plate_2_2.urdf', packages)
    hand = load_robot(args.hand, packages)
    links = (args.flange_link or 'rm65_flange', 'plate_1_2', 'kwr57b_body',
             'plate_2_2', 'right_base_link')
    for part, root in ((plate1, links[1]), (plate2, links[3]), (hand, links[4])):
        roots = link_names(part) - {j.find('child').attrib['link'] for j in part.findall('joint')}
        if roots != {root}:
            raise ValueError(f'{part.attrib["name"]} 的预期根 link 为 {root}，实际为 {roots}')
        if link_names(robot) & link_names(part):
            raise ValueError(f'{part.attrib["name"]} 与总装有重复的 link 名')
        # Input models may each have a MuJoCo extension. The combined URDF
        # uses the single compiler configuration established above.
        robot.extend(element for element in part if element.tag != 'mujoco')
    if links[2] in link_names(robot):
        raise ValueError(f'重复的 link 名：{links[2]}')

    # Approximate casing, with its geometric center as the link origin.
    sensor = ET.SubElement(robot, 'link', name=links[2])
    for kind in ('visual', 'collision'):
        shape = ET.SubElement(sensor, kind)
        geometry = ET.SubElement(shape, 'geometry')
        ET.SubElement(geometry, 'cylinder', radius='0.0285', length='0.030')
        if kind == 'visual':
            material = ET.SubElement(shape, 'material', name='kwr57b_blue')
            ET.SubElement(material, 'color', rgba='0.15 0.42 0.70 1')

    poses = ({name: {'xyz': [0.22, 0, 0], 'rpy': [0, 0, 0]} for name in INTERFACES}
             if args.exploded else poses_from_file(args.poses))
    for name, parent, child in zip(INTERFACES, links, links[1:]):
        fixed(robot, name, parent, child, poses[name])
    joints = [joint.attrib['name'] for joint in robot.findall('joint')]
    if len(joints) != len(set(joints)):
        raise ValueError('总装包含重复的 joint 名')
    return robot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--exploded', action='store_true', help='按装配顺序分开展示部件')
    mode.add_argument('--poses', type=Path, help='四组安装位姿 JSON（xyz 为 m，rpy 为 rad）')
    parser.add_argument('--plates', type=Path, default=PLATES)
    parser.add_argument('--hand', type=Path, default=HAND)
    parser.add_argument('--arm', type=Path, help='可选，RM65-B 的纯 URDF')
    parser.add_argument('--flange-link', help='提供 --arm 时必填，法兰坐标系对应的 link')
    parser.add_argument('--package', action='append', default=[], metavar='NAME=DIR')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if bool(args.arm) != bool(args.flange_link):
        parser.error('--arm 和 --flange-link 必须一起提供')
    try:
        robot = assemble(args)
        output_dir = args.output.resolve().parent
        for mesh in robot.iter('mesh'):
            path = Path(mesh.attrib['filename'])
            if path.is_relative_to(output_dir):
                mesh.set('filename', path.relative_to(output_dir).as_posix())
        ET.indent(robot)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('xb') as stream:
            ET.ElementTree(robot).write(stream, encoding='utf-8', xml_declaration=True)
    except (ValueError, KeyError, OSError, ET.ParseError) as error:
        parser.error(str(error))
    print(args.output.resolve())


if __name__ == '__main__':
    main()
