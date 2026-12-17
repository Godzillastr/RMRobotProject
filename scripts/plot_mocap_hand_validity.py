"""Plot wrist/AKO observation validity and tactile ADC on one receipt timeline."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HAND_DATA = Path.home() / '文档/Hand_Motion/Hand_data'
SESSION_NAME = re.compile(r'\d{8}_\d{6}_\d+')
POSE_FIELDS = ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
UNITS = ('mm', 'cm', 'm')
FINGERS = ('拇指', '食指', '中指', '无名指', '小指')


def latest_session(directory):
    recordings = [path for path in directory.iterdir()
                  if SESSION_NAME.fullmatch(path.name)
                  and (path / 'mocap_raw.jsonl').is_file()
                  and (path / 'mocap_raw.jsonl').stat().st_size > 0]
    if not recordings:
        raise ValueError(f'{directory} 下没有带时间戳的非空动捕录制')
    return max(recordings, key=lambda path: path.name)


def read_frames(source):
    with source.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def right_hand_name(source):
    for record in read_frames(source):
        names = {hand['name'] for hand in record['data'].get('custom_skeletons', ())
                 if hand.get('type') == 1 and hand.get('name', '').startswith('RightHand')}
        if len(names) > 1:
            raise ValueError(f'同一帧有多个右手资产，请用 --hand-name 指定：{sorted(names)}')
        if names:
            return names.pop()
    raise ValueError('录制里找不到右手资产，请检查录制内容或指定 --hand-name')


def wrist_valid(data, hand_name, quaternion_matrix):
    matches = [hand for hand in data.get('custom_skeletons', ())
               if hand.get('name') == hand_name and hand.get('type') == 1]
    if len(matches) != 1 or not matches[0].get('is_tracked', True):
        return False
    roots = [bone for bone in matches[0].get('bones', ())
             if bone.get('id') == 0 and bone.get('name') == 'RightHand']
    if len(roots) != 1:
        return False
    try:
        bone = roots[0]
        pose = np.asarray([bone[key] for key in POSE_FIELDS], dtype=float)
        confidence = float(bone['confidence'])
        return bool(np.isfinite(confidence) and confidence > 0 and np.isfinite(pose).all()
                    and quaternion_matrix(pose[3:]) is not None)
    except (KeyError, ValueError, TypeError):
        return False


def evaluate(source, name, unit, space, start=0., end=None):
    # Reuse the same input checks as the offline AKO fitter.
    sys.path.insert(0, str(HAND_DATA))
    from modules.mocap.geometry import quaternion_matrix
    from modules.retargeting.fzmotion_hand import extract_hand

    stamps, wrists, hands = [], [], []
    origin_ns = previous = None
    reasons = Counter()
    for record in read_frames(source):
        stamp = int(record['received_monotonic_ns'])
        if previous is not None and stamp <= previous:
            raise ValueError('动捕接收时间没有严格递增')
        previous = stamp
        if origin_ns is None:
            origin_ns = stamp
        elapsed_s = (stamp-origin_ns)/1e9
        if elapsed_s < start or (end is not None and elapsed_s > end):
            continue
        stamps.append(stamp)
        frame = record['data']
        wrists.append(wrist_valid(frame, name, quaternion_matrix))
        try:
            extract_hand(frame, unit, name, space)
        except (ValueError, KeyError, TypeError) as error:
            reasons[str(error)] += 1
            hands.append(False)
        else:
            hands.append(True)
    if not stamps:
        raise ValueError('所选时间区间内没有动捕帧')
    elapsed = (np.asarray(stamps, dtype=np.int64) - origin_ns) / 1e9
    return elapsed, np.asarray(wrists), np.asarray(hands), reasons


def export_markers(source, output, name, unit, start=0., end=None):
    from modules.mocap.geometry import quaternion_matrix

    scale = {'mm': 1, 'cm': 10, 'm': 1000}[unit]
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    origin_ns = None
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('time_s', 'frame_number', 'marker_id', 'marker_name',
                         'world_x_mm', 'world_y_mm', 'world_z_mm',
                         'wrist_x_mm', 'wrist_y_mm', 'wrist_z_mm'))
        for record in read_frames(source):
            frame = record['data']
            stamp = int(record['received_monotonic_ns'])
            if origin_ns is None:
                origin_ns = stamp
            elapsed_s = (stamp-origin_ns)/1e9
            if elapsed_s < start or (end is not None and elapsed_s > end):
                continue
            if wrist_valid(frame, name, quaternion_matrix):
                skeleton = next(s for s in frame['custom_skeletons']
                                if s.get('name') == name and s.get('type') == 1)
                root = next(bone for bone in skeleton['bones'] if bone['id'] == 0)
                origin = np.asarray([root[k] for k in POSE_FIELDS[:3]])*scale
                rotation = quaternion_matrix([root[k] for k in POSE_FIELDS[3:]])
            else:
                rotation = None
            for marker in frame.get('markers', ()):
                label = marker.get('name', '')
                if not label.startswith(name):
                    continue
                position = np.asarray([marker[key] for key in POSE_FIELDS[:3]], dtype=float)*scale
                if not np.isfinite(position).all():
                    continue
                local = (position-origin) @ rotation if rotation is not None else ('', '', '')
                writer.writerow(((stamp-origin_ns)/1e9, frame['frame_number'],
                                 marker['id'], label, *position, *local))
                counts[label] += 1
    return counts


def load_tactile(session, origin_ns):
    """Keep glove receipt offsets relative to the first mocap frame, not zero."""
    source = next((Path(session)/name for name in ('glove_raw.jsonl', 'paired.jsonl')
                   if (Path(session)/name).is_file() and (Path(session)/name).stat().st_size), None)
    if source is None:
        return None
    stamps, means = [], []
    for number, row in enumerate(read_frames(source), 1):
        try:
            sample = row['glove'] if 'glove' in row else row
            stamp = sample['received_monotonic_ns']
            if (not isinstance(stamp, int) or isinstance(stamp, bool)
                    or (stamps and stamp < stamps[-1])):
                raise ValueError('触觉接收时间必须是顺序排列的整数纳秒')
            adc = np.asarray(sample['data']['adc'], dtype=float)
            if adc.shape != (45,) or not np.isfinite(adc).all() or (adc < 0).any() or (adc > 65535).any():
                raise ValueError('需要 45 个有效的原始 ADC 值，范围 0–65535')
            stamps.append(stamp)
            means.append(adc.reshape(5, 9).mean(axis=1))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'{source.name} 第 {number} 条触觉记录：{error}') from error
    if not stamps:
        return None
    return dict(times=(np.asarray(stamps, dtype=np.int64)-origin_ns)/1e9,
                means=np.asarray(means), source=source)


def select_tactile(tactile, start, end):
    if tactile is None:
        return None
    mask = tactile['times'] >= start
    if end is not None:
        mask &= tactile['times'] <= end
    if not mask.any():
        return None
    return dict(tactile, times=tactile['times'][mask], means=tactile['means'][mask])


def plot(output, session, name, elapsed, wrists, hands, show, tactile=None, start=None, end=None):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager

    available = {font.name for font in fontManager.ttflist}
    chinese_font = next((font for font in ('Noto Sans CJK SC', 'Noto Sans CJK JP',
                         'WenQuanYi Micro Hei', 'Microsoft YaHei', 'SimHei') if font in available), None)
    chinese = chinese_font is not None
    if chinese:
        plt.rcParams['font.family'] = chinese_font
    plt.rcParams['axes.unicode_minus'] = False
    labels = (('手腕位姿', '手型观测（AKO 输入）', '无效', '有效', '时间（秒）')
              if chinese else ('Wrist pose', 'Hand observation (AKO input)', 'Invalid', 'Valid', 'Time (s)'))
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(13, 8.6), layout='constrained',
                             gridspec_kw={'height_ratios': (1, 1, 1.5)})
    for axis, title, flags in zip(axes, labels[:2], (wrists, hands)):
        axis.step(elapsed, flags.astype(int), where='post', color='#294357', lw=1.05)
        for state, color in ((False, '#efb08d'), (True, '#83cbb3')):
            axis.fill_between(elapsed, -.24, 1.24, where=flags == state,
                              step='post', color=color, alpha=.22, linewidth=0)
        if len(elapsed) == 1:
            axis.scatter(elapsed, flags.astype(int), color='#294357')
        axis.set(yticks=(0, 1), yticklabels=labels[2:4], ylim=(-.24, 1.24))
        axis.set_title(f'{title}   {int(flags.sum())}/{len(flags)} ({flags.mean():.1%})', loc='left')
        axis.grid(axis='x', alpha=.25)
    axis = axes[2]
    axis.set_title('手指触觉 · 每指 9 通道平均原始 ADC' if chinese
                   else 'Finger tactile readings · mean raw ADC over 9 channels per finger', loc='left')
    axis.set_ylabel('平均 ADC' if chinese else 'Mean ADC')
    axis.grid(alpha=.25)
    lower, upper = 0., float(elapsed[-1])
    if tactile is not None:
        fingers = FINGERS if chinese else ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
        for i, finger in enumerate(fingers):
            axis.plot(tactile['times'], tactile['means'][:, i], label=finger, linewidth=.9)
        axis.legend(ncol=5, fontsize=9, loc='upper right')
        lower = min(lower, float(tactile['times'][0]))
        upper = max(upper, float(tactile['times'][-1]))
    else:
        axis.text(.5, .5, '此会话未录到触觉数据' if chinese else 'No tactile data recorded in this session',
                  transform=axis.transAxes, ha='center', va='center', color='#52647e')
    lower = lower if start is None else start
    upper = upper if end is None else end
    axes[-1].set(xlabel=labels[4], xlim=(lower, upper if upper > lower else lower+1))
    fig.suptitle(f'{session}  ·  {name}', fontsize=15)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)

    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, help='指定动捕会话目录')
    parser.add_argument('--mocap-dir', type=Path, default=HAND_DATA / 'output/mocap',
                        help='自动选择最新会话时扫描的目录')
    parser.add_argument('--hand-name', help='默认识别第一套右手骨架')
    parser.add_argument('--unit', choices=UNITS, help='优先使用录制元数据，未知时按 mm 处理')
    parser.add_argument('--skeleton-space', choices=('local', 'world'))
    parser.add_argument('--output', type=Path, help='PNG 路径')
    parser.add_argument('--markers-csv', type=Path, help='另存右手具名散点，含动捕世界和腕部局部坐标')
    parser.add_argument('--start', type=float, help='选段起点，原录制时间秒数')
    parser.add_argument('--end', type=float, help='选段终点，保留原录制时间，不重新归零')
    parser.add_argument('--show', action=argparse.BooleanOptionalAction, default=True,
                        help='默认保存后打开绘图窗口，加 --no-show 仅保存')
    args = parser.parse_args()
    start = 0. if args.start is None else args.start
    if not np.isfinite(start) or start < 0 or (args.end is not None and
            (not np.isfinite(args.end) or args.end <= start)):
        parser.error('时间范围须满足 0 ≤ start < end，且为有限秒数')
    try:
        session = (args.session or latest_session(args.mocap_dir)).resolve()
        source = session / 'mocap_raw.jsonl'
        metadata_path = session / 'metadata.json'
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        declared_unit = metadata.get('coordinate_unit')
        unit = args.unit or (declared_unit if declared_unit in UNITS else 'mm')
        space = args.skeleton_space or metadata.get('skeleton_space')
        name = args.hand_name or right_hand_name(source)
        elapsed, wrists, hands, reasons = evaluate(source, name, unit,
            space if space in ('local', 'world') else None, start=start, end=args.end)
        origin_ns = int(next(read_frames(source))['received_monotonic_ns'])
        tactile = select_tactile(load_tactile(session, origin_ns), start, args.end)
        selected = args.start is not None or args.end is not None
        end = args.end if args.end is not None else max(float(elapsed[-1]),
            float(tactile['times'][-1]) if tactile is not None else 0.)
        suffix = f'_{start:.2f}-{end:.2f}s' if selected else ''
        output = args.output or ROOT / 'workflow/output/archive/mocap_validation' / f'mocap_validity_{session.name}{suffix}.png'
        print(f'{session.name}  {name}  {len(elapsed)} 帧，原录制时间 {elapsed[0]:.3f}–{elapsed[-1]:.3f} 秒')
        print(f'位置单位：{unit}' + ('（录制单位未知，采用默认值）'
                                      if not args.unit and declared_unit not in UNITS else ''))
        print(f'手腕有效 {wrists.sum()}/{len(wrists)}，手型有效 {hands.sum()}/{len(hands)}')
        for reason, count in reasons.most_common(3):
            print(f'  {count} 帧手型无效：{reason}')
        if tactile is None:
            print('此会话未录到触觉数据；第三个子图保留缺失提示。')
        else:
            print(f'触觉 {len(tactile["times"])} 帧，来源 {tactile["source"].name}；'
                  f'相对动捕首帧从 {tactile["times"][0]:.3f} 秒开始；'
                  '每指 9 通道平均 ADC，按本机接收时间对齐。')
        if args.markers_csv:
            counts = export_markers(source, args.markers_csv, name, unit, start=start, end=args.end)
            print(f'右手散点：{len(counts)} 个标记，{sum(counts.values())} 条观测。'
                  f' CSV：{args.markers_csv.resolve()}')
        plot(output, session.name, name, elapsed, wrists, hands, args.show, tactile=tactile,
             start=start if selected else None, end=end if selected else None)
        if selected:
            selection = dict(session=str(session), source=str(source), hand_name=name,
                unit=unit, skeleton_space=space, start_s=start, end_s=end, duration_s=end-start,
                time_basis='original mocap host receipt timeline; not rebased',
                origin_monotonic_ns=origin_ns, mocap_frames=len(elapsed),
                wrist_valid_frames=int(wrists.sum()), hand_valid_frames=int(hands.sum()),
                tactile_frames=0 if tactile is None else len(tactile['times']))
            selection_path = output.with_suffix('.selection.json')
            selection_path.write_text(json.dumps(selection,ensure_ascii=False,indent=2),encoding='utf-8')
            print(f'选段：{selection_path.resolve()}')
        print(output.resolve())
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
