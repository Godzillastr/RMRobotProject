"""DaBai DCW worker. Run with the Python interpreter matching the Orbbec SDK."""
import argparse
import csv
from pathlib import Path
import select
import sys
import time

import cv2
import numpy as np


def camera_frames(color_only=False):
    if not Path("/dev/bus/usb").exists():
        raise RuntimeError("无法访问 USB，请在本机运行并检查相机权限")
    sys.path.append(str(Path.home() / "pyorbbecsdk/install/lib"))
    import pyorbbecsdk as ob

    pipe = ob.Pipeline()
    config = ob.Config()
    depth = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
    width, height, fps = depth.get_width(), depth.get_height(), depth.get_fps()
    color = pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(
        width, height, ob.OBFormat.RGB, fps)
    config.enable_stream(color)
    if not color_only:
        config.enable_stream(depth)
    pipe.start(config)
    try:
        while True:
            frames = pipe.wait_for_frames(200)
            received = time.perf_counter_ns()
            unix = time.time_ns()
            if frames is None:
                yield None
                continue
            streams = [("color", frames.get_color_frame())]
            if not color_only:
                streams.append(("depth", frames.get_depth_frame()))
            for kind, frame in streams:
                if frame is None:
                    continue
                # SDK host timestamps precede frame aggregation and disk I/O.
                system_us = frame.get_system_timestamp_us()
                age = unix - system_us * 1000
                if not -1_000_000 <= age <= 2_000_000_000:
                    raise RuntimeError(f"SDK 系统时间异常 {system_us} us，主机 {unix} ns")
                if kind == "color":
                    data = cv2.cvtColor(frame.get_data().reshape(height, width, 3), cv2.COLOR_RGB2BGR)
                    scale = None
                else:
                    data = np.frombuffer(frame.get_data(), np.uint16).reshape(height, width)
                    scale = frame.get_depth_scale()
                yield (kind, received - age, received, unix, frame.get_index(),
                       frame.get_timestamp_us(), system_us, scale, fps, data)
    finally:
        pipe.stop()


def demo_frames(color_only=False):
    start = time.perf_counter_ns()
    index = 0
    while True:
        time.sleep(max(0, (start - time.perf_counter_ns()) / 1e9 + index / 30))
        now, unix = time.perf_counter_ns(), time.time_ns()
        image = np.zeros((360, 640, 3), np.uint8)
        cv2.putText(image, f"DEMO {index}", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
        stamps = now, now, unix, index, None, None
        yield "color", *stamps, None, 30, image
        if not color_only:
            yield "depth", *stamps, 1., 30, np.full((360, 640), 500 + index % 500, np.uint16)
        index += 1


def record(args):
    if not args.color_only:
        Path("depth").mkdir()
    source = (demo_frames if args.demo else camera_frames)(args.color_only)
    writer = None
    latest = {}
    counts = {"color": 0} if args.color_only else {"color": 0, "depth": 0}
    window = "Video recording" if args.color_only else "RGB + Depth"
    start = time.monotonic()
    last = dict.fromkeys(counts, start)
    try:
        with open("camera.csv", "x", buffering=1, newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow("kind index monotonic_ns received_monotonic_ns received_unix_ns sdk_index device_us system_us scale_mm fps width height".split())
            for frame in source:
                now = time.monotonic()
                if args.duration and now - start >= args.duration:
                    break
                if not args.duration and select.select([sys.stdin], [], [], 0)[0]:
                    break  # parent's pipe closed
                for key, stamp in last.items():
                    if now - stamp > 5:
                        raise RuntimeError(f"相机 {key} 超过 5 秒无数据")
                if frame is None:
                    continue
                kind, *timestamps, scale, fps, image = frame
                last[kind] = now
                h, w = image.shape[:2]
                index = counts[kind]
                if kind == "color":
                    if writer is None:
                        writer = cv2.VideoWriter("color.avi", cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
                        if not writer.isOpened():
                            raise IOError("无法创建 color.avi")
                    writer.write(image)
                elif not cv2.imwrite(f"depth/{index:08d}.png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise IOError("深度图写入失败")
                rows.writerow([kind, index, *timestamps, scale, fps, w, h])
                counts[kind] += 1
                if args.preview:
                    latest[kind] = image
                    if args.color_only:
                        preview = image
                    elif kind == "depth" and "color" in latest:
                        heat = cv2.applyColorMap(cv2.convertScaleAbs(image, alpha=scale * 255 / 2000), cv2.COLORMAP_TURBO)
                        heat[image == 0] = 0
                        preview = np.hstack((latest["color"], heat))
                    else:
                        continue
                    cv2.imshow(window, preview)
                    if cv2.waitKey(1) in (27, ord("q")):
                        break
                    try:
                        # GTK does not implement WND_PROP_VISIBLE.
                        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
                        if visible < 0:
                            visible = cv2.getWindowProperty(window, cv2.WND_PROP_AUTOSIZE)
                        if visible <= 0:
                            break
                    except cv2.error:
                        # Some HighGUI backends raise after the window is closed.
                        break
    finally:
        if writer is not None:
            writer.release()
        source.close()
        if args.preview:
            cv2.destroyAllWindows()
    print(counts, flush=True)
    if not all(counts.values()):
        raise RuntimeError("未获得启用的相机数据流")
    video = cv2.VideoCapture("color.avi")
    try:
        if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != counts["color"]:
            raise IOError("视频帧数与索引不一致")
    finally:
        video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--color-only", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--duration", type=float)
    record(parser.parse_args())
