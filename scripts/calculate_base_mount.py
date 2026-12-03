"""将底柱周围标记点投影到动捕 XZ 平面，计算机械臂底座安装原点。

动捕 +Y 向上。各标记球中心到竖直底柱轴线须等距；安装原点须在柱轴上。
输入默认 mm，安装原点动捕 Y 默认 -10 mm。朝向未知时只输出安装原点。
可手动输入，或用 --live 只读接收动捕散点；不连接机械臂。加 --help 查看参数。
"""

import argparse
import json
from pathlib import Path

import numpy as np


def calculate_mount(points, *, unit='mm', base_y_mm=-10., base_x_yaw_deg=None):
    """由至少三个 XYZ 标记点计算安装坐标；返回可保存为 JSON 的字典。

    base_y_mm 是基座原点在动捕中的 Y 坐标，单位始终为 mm。
    base_x_yaw_deg 是基座 +X 从动捕 +X 朝动捕 -Z 转过的角度。
    提供朝向后，T_base_mocap 满足 p_base = R @ p_mocap + t，两侧均为米。
    """
    scales = {'mm': 1., 'cm': 10., 'm': 1000.}
    if unit not in scales:
        raise ValueError('输入单位必须是 mm、cm 或 m')
    try:
        xyz = np.asarray(points, dtype=float)
        base_y_mm = float(base_y_mm)
        yaw = None if base_x_yaw_deg is None else float(base_x_yaw_deg)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError('点坐标、安装高度和朝向须为有限实数') from error
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3
            or not np.isfinite(xyz).all()):
        raise ValueError('需要至少三个有限的 XYZ 标记球中心坐标')
    if not np.isfinite(base_y_mm) or (yaw is not None and not np.isfinite(yaw)):
        raise ValueError('安装高度和朝向须为有限实数')

    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            # Centering/scaling avoids cancellation when world coordinates are large.
            xz = xyz[:, [0, 2]] * scales[unit]
            mean = xz.mean(axis=0)
            centered = xz - mean
            spread = np.max(np.abs(centered))
            if spread <= 0:
                raise ValueError('标记点在 XZ 平面投影重合，无法确定圆心')
            normalized = centered / spread
            singular = np.linalg.svd(normalized, compute_uv=False)
            axis_ratio = singular[1] / singular[0]
            if axis_ratio < 1e-3:
                raise ValueError('标记点在 XZ 平面共线或近共线，请将点沿底柱分散摆放')

            # x² + z² = 2*cx*x + 2*cz*z + k, in normalized coordinates.
            design = np.column_stack((2 * normalized, np.ones(len(xz))))
            solution, _, _, _ = np.linalg.lstsq(
                design, np.sum(normalized**2, axis=1), rcond=None)
            center = mean + solution[:2] * spread
            radius_squared = solution[2] + np.dot(solution[:2], solution[:2])
            if radius_squared <= 0:
                raise ValueError('拟合圆半径无效，请核对输入点')
            radius = np.sqrt(radius_squared) * spread
            residual = np.linalg.norm(xz - center, axis=1) - radius
            rms = np.sqrt(np.mean(residual**2))
            origin_mm = np.array([center[0], base_y_mm, center[1]])
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise ValueError('坐标数值范围无效或拟合失败，请检查单位和点分布') from error

    notes = [
        '动捕 +Y 向上，XZ 为水平面，底柱轴线须竖直。',
        '标记球中心须到柱轴等距；基座原点须位于柱轴，且高度单独实测。',
        'base_y_mm 是基座原点的动捕 Y 坐标，不是标记球的平均高度。',
    ]
    if len(xyz) == 3:
        notes.append('三点定圆无冗余，接近零的拟合残差不能证明安装坐标精度。')
    else:
        notes.append('拟合残差只描述圆的一致性，不包含安装高度和朝向的测量误差。')
    if axis_ratio < .1:
        notes.append('点分布较窄，圆心容易受测量噪声影响，建议扩大覆盖圆弧。')
    result = dict(
        input_unit=unit,
        point_count=len(xyz),
        circle_center_mocap_xz_mm=center.tolist(),
        circle_radius_mm=float(radius),
        circle_rms_error_mm=float(rms),
        circle_max_error_mm=float(np.max(np.abs(residual))),
        projected_axis_ratio=float(axis_ratio),
        base_origin_mocap_mm=origin_mm.tolist(),
        base_origin_mocap_m=(origin_mm / 1000).tolist(),
        orientation_status='unknown' if yaw is None else 'provided',
        notes=notes,
    )
    if yaw is None:
        notes.append('尚未提供基座 +X 朝向，只能确定原点，未生成完整坐标变换。')
    else:
        # Base +X in mocap: [cos(yaw), 0, -sin(yaw)]; base +Z is mocap +Y.
        angle = np.deg2rad(yaw % 360)
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.array([[cosine, 0, -sine], [-sine, 0, -cosine], [0, 1, 0]])
        to_base = np.eye(4)
        to_base[:3, :3] = rotation
        to_base[:3, 3] = -rotation @ (origin_mm / 1000)
        to_mocap = np.eye(4)
        to_mocap[:3, :3] = rotation.T
        to_mocap[:3, 3] = origin_mm / 1000
        result.update(
            base_x_yaw_deg=yaw,
            yaw_convention='基座 +X 从动捕 +X 朝动捕 -Z 转过的角度，单位 deg',
            transform_translation_unit='m',
            transform_convention='p_base = T_base_mocap @ p_mocap；齐次列向量，坐标单位 m',
            T_base_mocap=to_base.tolist(),
            T_mocap_base=to_mocap.tolist(),
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--point', nargs=3, type=float, action='append',
                        metavar=('X', 'Y', 'Z'), help='动捕标记球中心，至少重复三次')
    source.add_argument('--live', action='store_true', help='直接接收三个独立动捕散点，排除刚体标记')
    parser.add_argument('--mocap-host', default='169.254.51.77', help='动捕 SDK 主机，默认 169.254.51.77')
    parser.add_argument('--sdk-port', type=int, default=6868, help='动捕 ZeroMQ TCP 端口，默认 6868')
    parser.add_argument('--schema', type=Path, help='LuMoSDK LusterFrameStruct.desc，默认使用本机 Hand_data 资源')
    parser.add_argument('--timeout', type=float, default=10., help='实时接收最长等待秒数，默认 10')
    parser.add_argument('--marker-ids', nargs=3, type=int, help='实时模式可显式指定三个散点 ID；默认自动识别')
    parser.add_argument('--unit', choices=('mm', 'cm', 'm'), default='mm',
                        help='输入点/实时 SDK 坐标的单位，默认 mm')
    parser.add_argument('--base-y-mm', type=float, default=-10.,
                        help='基座原点在动捕中的 Y，单位始终为 mm，默认 -10')
    parser.add_argument('--base-x-yaw-deg', type=float,
                        help='基座 +X 从动捕 +X 朝动捕 -Z 转过的角度；省略则只求原点')
    parser.add_argument('--output', type=Path, help='另存 JSON 文件，拒绝覆盖已有文件')
    args = parser.parse_args(argv)
    try:
        points, capture = args.point, None
        if args.marker_ids is not None and not args.live:
            raise ValueError('--marker-ids 只能与 --live 一起使用')
        if args.live:
            from base_mount_mocap import read_live_points
            options = dict(host=args.mocap_host, port=args.sdk_port, timeout=args.timeout,
                           marker_ids=args.marker_ids)
            if args.schema is not None:
                options['schema'] = args.schema
            points, capture = read_live_points(**options)
        result = calculate_mount(points, unit=args.unit, base_y_mm=args.base_y_mm,
                                 base_x_yaw_deg=args.base_x_yaw_deg)
        if capture is not None:
            result.update(input_points=points, mocap_capture=capture)
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output is not None:
            with args.output.open('x', encoding='utf-8') as stream:
                stream.write(payload + '\n')
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
