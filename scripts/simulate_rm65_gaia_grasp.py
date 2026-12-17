"""Prepare, plan, execute and render offline grasp tests; no device connection."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import math

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SESSION='20261205_221830_136578913'
HAND_DATA=Path.home()/'文档/Hand_Motion/Hand_data'
SOURCE=HAND_DATA/'output/combined'/SESSION
CALIBRATION=ROOT/'workflow/output/rm65_gaia/cube_reconstruction'/SESSION/'calibration.json'
PREPARED=ROOT/'workflow/output/rm65_gaia/offline_grasp/inputs'/f'{SESSION}_0-7.3'/'recording.json'


def prepare(session,output, *, start=0.,end=None,allow_partial_hand=False):
    if Path(output).exists():
        raise FileExistsError(f'准备目录已存在：{output}')
    if allow_partial_hand:
        from modules.offline_grasp.partial_prepare import prepare_partial_hand
        return prepare_partial_hand(
            session, output, start=start, end=end, unit='mm',
            hand_name='RightHandSys0', rigid_name='Rigid2', fps=100.)
    resolved_end=7.3 if end is None else end
    subprocess.run([sys.executable,'-B','-u','-m','modules.retargeting.prepare_rm65_replay',
        '--session',str(Path(session).resolve()),'--output',str(Path(output).resolve()),
        '--start',str(start),'--end',str(resolved_end),'--unit','mm','--hand-name','RightHandSys0',
        '--rigid-name','Rigid2','--fps','100'],cwd=HAND_DATA,check=True)
    return Path(output)/'recording.json'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('prepare','plan','simulate','render','run'))
    p.add_argument('--session',type=Path,default=SOURCE)
    p.add_argument('--recording',type=Path,help='复用已准备的 recording.json；省略时 run 会准备指定会话')
    p.add_argument('--cube-calibration',type=Path,default=CALIBRATION)
    p.add_argument('--notebook',type=Path,default=ROOT/'workflow/rm65_gaia/hardware_replay/rm65_gaia_hardware_replay.ipynb')
    p.add_argument('--output',type=Path,help='新输出目录；render 时指定现有 simulation 目录')
    p.add_argument('--plan',type=Path,help='simulate 使用已通过几何验收的 plan.npz')
    p.add_argument('--scene-frame',choices=('mocap-world','relocated'),default='mocap-world',
                   help='默认只把动捕 Y-up 转为 MuJoCo Z-up；relocated 为旧虚拟布置')
    p.add_argument('--base-position',type=float,nargs=3,metavar=('X','Y','Z'),
                   help='MuJoCo 世界米制坐标；mocap-world 默认 -.60 -.20 -.10，旧模式默认原点')
    p.add_argument('--base-yaw-deg',type=float,help='基座绕世界 Z 轴旋转；默认面向方块，旧模式默认 0')
    p.add_argument('--cube-position',type=float,nargs=3,metavar=('X','Y','Z'),
                   help='仅 relocated：MuJoCo 世界中方块中心，单位米')
    p.add_argument('--scene-yaw-deg',type=float,help='仅 relocated：初始场景相对录制水平朝向的旋转')
    p.add_argument('--mass-kg',type=float,default=.1)
    p.add_argument('--start',type=float,default=0.)
    p.add_argument('--end',type=float,default=None)
    p.add_argument('--allow-partial-hand',action='store_true',
                   help='允许非关键指（中指/无名指/小指）局部缺帧时屏蔽未观测指骨残差，保留手腕/拇指/食指/物体完整动作')
    p.add_argument('--fps',type=float,default=10.)
    p.add_argument('--skip-render',action='store_true')
    p.add_argument('--view',action='store_true',help='物理执行时打开实时窗口；不自动渲染视频')
    p.add_argument('--speed',type=float,default=1.,help='实时窗口观看速度，不改变物理步长')
    p.add_argument('--start-paused',action='store_true',help='窗口启动后按空格开始')
    p.add_argument('--include-preparation',action='store_true',help='显式保留旧硬件准备段；默认直接从示教首帧开始')
    p.add_argument('--nail-offsets-mm',type=str,
                   help='可选覆盖五指 M3 局部偏置 (mm)，JSON 字典，如 {"thumb":[...],"index":[...],...}')
    p.add_argument('--tactile-mode',choices=('none','surface-press'),default='none',
                   help='触觉重定向开关：none 为原纯运动学基线；surface-press 为触觉门控贴面+PD刚度法向压入')
    p.add_argument('--tactile-file',type=Path,help='可选 glove_raw.jsonl 路径；默认自动读取录制同目录')
    p.add_argument('--target-force-n',type=float,default=3.0,
                   help='surface-press 模式下满激活时的单指目标法向力 (N)，经关节 PD 刚度换算偏置')
    p.add_argument('--tactile-on-adc',type=float,default=100.0,help='触觉滞回触发阈值 (去基线 Top-k ADC)')
    p.add_argument('--tactile-off-adc',type=float,default=50.0,help='触觉滞回退出阈值 (去基线 Top-k ADC)')
    p.add_argument('--tactile-top-k',type=int,default=2,help='每指 3x3 阵列正向增量取 Top-k 均值')
    p.add_argument('--pad-align-sigma-rad',type=float,default=0.12,
                   help='指腹平行于物体表面的软约束尺度 (rad)，越小权重越大；0 表示关闭')
    p.add_argument('--surface-normal-sigma-mm',type=float,default=2.0,
                   help='接触时指腹沿物体表面法向贴合的权重尺度 (mm)')
    p.add_argument('--surface-tangent-sigma-mm',type=float,default=5.0,
                   help='接触时指腹沿物体表面切向位置跟踪的权重尺度 (mm)')
    p.add_argument('--solver-settings',type=str,
                   help='可选覆盖 SolverSettings 权重/平滑参数的 JSON 字典，如 {"bone_sigma_rad":0.35,"wrist_sigma_rad":0.5}')
    p.add_argument('--fingertip-contact',choices=('rigid','silicone'),default='rigid',
                   help='指腹接触模型预设：rigid 原刚性点接触；silicone 模拟硅胶软指肚（高扭转摩擦+6维柔顺接触）')
    p.add_argument('--fingertip-friction',type=float,nargs=3,metavar=('SLIDE','TORSION','ROLL'),
                   help='可选覆盖指腹三维摩擦系数 (滑动, 扭转, 滚动)')
    p.add_argument('--fingertip-solref',type=float,nargs=2,metavar=('TIMECONST','DAMPRATIO'),
                   help='可选覆盖指腹接触柔顺参数 solref (时间常数, 阻尼比)')
    args=p.parse_args(argv)
    if args.command not in ('plan','run') and (args.base_position is not None or args.base_yaw_deg is not None
            or args.cube_position is not None or args.scene_yaw_deg is not None):
        p.error('位置/朝向修改需要使用 plan 或 run 重新规划；simulate 使用计划保存的场景位姿')
    if args.command in ('plan','run') and args.scene_frame=='mocap-world' and (
            args.cube_position is not None or args.scene_yaw_deg is not None):
        p.error('保留动捕世界位姿时不接受 --cube-position/--scene-yaw-deg；旧布置须显式使用 --scene-frame relocated')
    if not math.isfinite(args.speed) or args.speed<=0:
        p.error('--speed 必须为有限正数')
    output=args.output or ROOT/'workflow/output/rm65_gaia/offline_grasp/runs'/f'{datetime.now():%Y%m%dT%H%M%S_%f}'
    if args.view and args.command not in ('simulate','run'):
        p.error('--view 仅用于 simulate/run')
    if args.view:
        os.environ['MUJOCO_GL']='glfw'
    else:os.environ.setdefault('MUJOCO_GL','egl')
    try:
        if args.command=='prepare':
            print(prepare(args.session,output,start=args.start,end=args.end,
                          allow_partial_hand=args.allow_partial_hand))
            return 0
        if args.command in ('plan','run'):
            from modules.offline_grasp.planning import plan
            if args.command=='run' and Path(output).exists():
                raise FileExistsError(f'实验目录已存在：{output}')
            if args.command=='run' and args.recording is None:
                # Automatic preparation remains in this new experiment directory.
                args.recording=prepare(args.session,output/'inputs',start=args.start,end=args.end,
                                       allow_partial_hand=args.allow_partial_hand)
            if args.recording is None:args.recording=PREPARED
            location=output/'planning' if args.command=='run' else output
            nail_offsets=None if args.nail_offsets_mm is None else json.loads(args.nail_offsets_mm)
            solver_overrides=None if args.solver_settings is None else json.loads(args.solver_settings)
            args.plan=plan(args.recording,args.cube_calibration,location,
                           cube_position=args.cube_position,scene_yaw_deg=args.scene_yaw_deg,
                           scene_frame=args.scene_frame,base_position=args.base_position,
                           base_yaw_deg=args.base_yaw_deg,
                           notebook=args.notebook,include_preparation=args.include_preparation,
                           tactile_mode=args.tactile_mode,tactile_file=args.tactile_file,
                           target_force_n=args.target_force_n,
                           tactile_on_adc=args.tactile_on_adc,tactile_off_adc=args.tactile_off_adc,
                           tactile_top_k=args.tactile_top_k,
                           pad_align_sigma_rad=args.pad_align_sigma_rad,
                           surface_normal_sigma_mm=args.surface_normal_sigma_mm,
                           surface_tangent_sigma_mm=args.surface_tangent_sigma_mm,
                           nail_offsets_mm=nail_offsets,
                           solver_overrides=solver_overrides,
                           allow_partial_hand=True if args.allow_partial_hand else None)
            print('已保存计划',args.plan)
            if args.command=='plan':return 0
        if args.command in ('simulate','run'):
            if args.plan is None:raise ValueError('simulate 需要 --plan')
            from modules.offline_grasp.simulation import simulate
            location=output/'simulation' if args.command=='run' else output
            tip_contact=dict(preset=args.fingertip_contact)
            if args.fingertip_friction is not None:
                tip_contact['friction']=tuple(args.fingertip_friction)
            if args.fingertip_solref is not None:
                tip_contact['solref']=tuple(args.fingertip_solref)
            result=simulate(args.plan,location,mass=args.mass_kg,view=args.view,
                            speed=args.speed,start_paused=args.start_paused,
                            include_preparation=args.include_preparation,
                            fingertip_contact=tip_contact)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            if not args.skip_render and not args.view and result['status']=='completed':
                from modules.offline_grasp.render import render_result
                print('回放视频',render_result(location,fps=args.fps))
        if args.command=='render':
            if args.output is None:raise ValueError('render 需要 --output <simulation目录>')
            from modules.offline_grasp.render import render_result
            print('回放视频',render_result(output,fps=args.fps))
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as error:
        p.exit(1,f'离线仿真停止：{error}\n')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
