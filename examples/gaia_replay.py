"""读取已有 Gaia trajectory.npz/manifest.json；默认只校验，不连接。"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples._gaia_common import add_arguments, run_hardware, validate_arguments
from modules.hand import TrajectoryPlayer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory', type=Path, help='包含 trajectory.npz/manifest.json 的目录')
    add_arguments(parser)
    args = parser.parse_args(argv)
    validate_arguments(parser, args)
    player = TrajectoryPlayer.load(args.trajectory)
    if args.side != player.side:
        parser.error('--side 与轨迹 handedness 不一致')
    if not args.hardware or args.dry_run:
        print(json.dumps(dict(**player.validate(), hardware_connected=False),
                         ensure_ascii=False, indent=2))
        return 0
    result = run_hardware(args, player.play)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['state'] == 'finished' else 1


if __name__ == '__main__':
    raise SystemExit(main())
