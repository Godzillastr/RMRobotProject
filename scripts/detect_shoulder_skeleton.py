#!/usr/bin/env python3
"""通用 2D 人体/双肩骨骼检测脚本（基于项目内 rtmpose-m.onnx）。

支持：
1. 对任意彩色视频检测 17 点 COCO 骨骼（高亮双肩连线），支持实时显示、导出叠加视频与 .npz 数据；
2. 打开实时摄像头（--camera 0）实时预览骨骼检测结果。

示例：
  python scripts/detect_shoulder_skeleton.py /path/to/color.avi --show
  python scripts/detect_shoulder_skeleton.py /path/to/color.avi --out-video out.mp4 --out-npz out.npz
  python scripts/detect_shoulder_skeleton.py --camera 0 --show
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "workflow/output/rm65_gaia/massage/shoulder_eval/rgbd/rtmpose-m.onnx"

# COCO-17 常用上半身连线（5=左肩, 6=右肩）
UPPER_EDGES = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
)


def make_crop_params(width: int, height: int, roi=None):
    """构造将整帧或 ROI 等比映射到 RTMPose (192x256) 输入的仿射矩阵。"""
    if roi is not None:
        rx, ry, rw, rh = map(float, roi)
        center = np.array([rx + rw * 0.5, ry + rh * 0.5], dtype=float)
        scale = max(rw / 192.0, rh / 256.0)
    else:
        center = np.array([width * 0.5, height * 0.5], dtype=float)
        scale = max(width / 192.0, height / 256.0)
    affine = np.c_[np.eye(2) / scale, np.array([96.0, 128.0]) - center / scale]
    return affine, center, float(scale)


def detect_pose(net, frame_bgr: np.ndarray, affine: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    """返回 shape=(17, 3) 的 [u_px, v_px, score]。"""
    crop = cv2.warpAffine(frame_bgr, affine, (192, 256))
    rgb = crop[:, :, ::-1].astype(np.float32)
    norm = (rgb - np.array([123.675, 116.28, 103.53], dtype=np.float32)) / np.array(
        [58.395, 57.12, 57.375], dtype=np.float32
    )
    net.setInput(norm.transpose(2, 0, 1)[None])
    x, y = sorted(net.forward(net.getUnconnectedOutLayersNames()), key=lambda a: a.shape[-1])
    xy = np.column_stack([x[0].argmax(1), y[0].argmax(1)]) * 0.5
    uv = (xy - np.array([96.0, 128.0])) * scale + center
    score = np.minimum(x[0].max(1), y[0].max(1))
    return np.c_[uv, score]


def draw_pose(frame_bgr: np.ndarray, pose: np.ndarray, threshold: float = 0.35, frame_idx: int | None = None):
    vis = frame_bgr.copy()
    for a, b in UPPER_EDGES:
        if pose[a, 2] >= threshold and pose[b, 2] >= threshold:
            is_shoulder = (a, b) == (5, 6)
            pa = tuple(np.rint(pose[a, :2]).astype(int))
            pb = tuple(np.rint(pose[b, :2]).astype(int))
            cv2.line(vis, pa, pb, (0, 220, 255) if is_shoulder else (255, 210, 60), 4 if is_shoulder else 2)

    for idx, label in ((5, "L_sh"), (6, "R_sh")):
        if pose[idx, 2] >= threshold:
            p = tuple(np.rint(pose[idx, :2]).astype(int))
            cv2.circle(vis, p, 6, (0, 0, 255), -1)
            cv2.putText(
                vis,
                f"{label} {pose[idx, 2]:.2f}",
                (p[0] + 6, p[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

    if frame_idx is not None:
        cv2.putText(
            vis,
            f"frame {frame_idx}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
    return vis


def main():
    parser = argparse.ArgumentParser(description="通用 2D 双肩/上半身骨骼检测（rtmpose-m.onnx）")
    parser.add_argument("video", nargs="?", type=Path, default=None, help="输入彩色视频路径（与 --camera 二选一）")
    parser.add_argument("--camera", type=int, default=None, help="实时摄像头索引，例如 0")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="ONNX 姿态模型路径")
    parser.add_argument("--threshold", type=float, default=0.35, help="关键点置信度阈值")
    parser.add_argument("--roi", type=float, nargs=4, metavar=("X", "Y", "W", "H"), default=None, help="可选裁剪区域")
    parser.add_argument("--max-frames", type=int, default=None, help="最多处理帧数（便于快速抽检）")
    parser.add_argument("--show", action="store_true", help="实时弹窗显示检测结果（按 q 或 ESC 退出）")
    parser.add_argument("--out-video", type=Path, default=None, help="输出带骨骼叠加的视频路径（如 out.mp4）")
    parser.add_argument("--out-npz", type=Path, default=None, help="输出 17 点 [u, v, score] 的 .npz 路径")
    args = parser.parse_args()

    if (args.video is None) == (args.camera is None):
        parser.error("请提供输入视频路径，或者指定 --camera <索引>（二选一）")
    if not args.model.is_file():
        raise FileNotFoundError(f"未找到姿态模型：{args.model}")

    cap = cv2.VideoCapture(args.camera if args.camera is not None else str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开输入源：{args.camera if args.camera is not None else args.video}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if args.video is not None else -1
    affine, center, scale = make_crop_params(w, h, roi=args.roi)
    net = cv2.dnn.readNetFromONNX(str(args.model))

    writer = None
    if args.out_video is not None:
        args.out_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*("mp4v" if args.out_video.suffix.lower() == ".mp4" else "XVID"))
        writer = cv2.VideoWriter(str(args.out_video), fourcc, fps, (w, h))

    poses = []
    idx = 0
    try:
        while True:
            if args.max_frames is not None and idx >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            pose = detect_pose(net, frame, affine, center, scale)
            poses.append(pose)
            if args.show or writer is not None:
                vis = draw_pose(frame, pose, threshold=args.threshold, frame_idx=idx)
                if writer is not None:
                    writer.write(vis)
                if args.show:
                    cv2.imshow("Shoulder Skeleton (q/ESC to quit)", vis)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
            idx += 1
            if total > 0 and idx % 200 == 0:
                print(f"已处理 {idx}/{total} 帧...", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if not poses:
        print("未读取到有效帧。")
        return

    arr = np.asarray(poses, dtype=np.float32)  # (N, 17, 3)
    sh = arr[:, [5, 6], :]
    valid = np.isfinite(sh).all(axis=(1, 2)) & (sh[:, :, 2].min(axis=1) >= args.threshold)
    print(f"处理完成：共 {len(arr)} 帧（{w}x{h} @ {fps:.1f} fps）")
    print(f"双肩有效帧：{int(valid.sum())}/{len(arr)} ({valid.mean() * 100:.1f}%)")
    if valid.any():
        spans = np.linalg.norm(sh[valid, 1, :2] - sh[valid, 0, :2], axis=1)
        print(
            f"左右肩置信度中位数：[{np.median(sh[valid, 0, 2]):.3f}, {np.median(sh[valid, 1, 2]):.3f}] | "
            f"双肩像素跨度中位数：{np.median(spans):.1f} px"
        )
    if args.out_npz is not None:
        args.out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out_npz,
            pose_uv_score=arr,
            shoulders_uv_score=sh,
            valid_shoulders=valid,
            fps=fps,
            threshold=float(args.threshold),
        )
        print(f"已保存骨骼数据：{args.out_npz}")
    if args.out_video is not None:
        print(f"已保存叠加视频：{args.out_video}")


if __name__ == "__main__":
    main()
