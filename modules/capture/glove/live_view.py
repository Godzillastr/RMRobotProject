# -*- coding: utf-8 -*-
"""Display live BLE fingertip arrays and rolling mean-ADC curves."""

import argparse
from collections import deque
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np


FINGERS = ("拇指", "食指", "中指", "无名指", "小指")


def find_sdk():
    from modules.capture.common.paths import SDK_ROOT
    return SDK_ROOT


def demo_frame(t=0.0):
    """Synthetic examples only; these values are not measured glove readings."""
    row, col = np.mgrid[:3, :3]
    arrays = []
    for i in range(5):
        center_row = 1 + 0.65 * np.sin(t + i * 1.1)
        center_col = 1 + 0.65 * np.cos(t * 0.8 + i)
        amplitude = 1800 + 1400 * (0.5 + 0.5 * np.sin(t + i))
        values = 25 + amplitude * np.exp(
            -((row - center_row) ** 2 + (col - center_col) ** 2) / 0.8
        )
        arrays.append(np.rint(values))
    return np.asarray(arrays).reshape(-1)


class FingertipArrays:
    def __init__(self, plt, vmax, demo=False, device_name="", history_seconds=30):
        self.history_seconds = float(history_seconds)
        if not np.isfinite(self.history_seconds) or self.history_seconds <= 0:
            raise ValueError("曲线时长必须是大于 0 的有限秒数")
        # Only retain display samples, with a second bound for very long windows.
        self.history = deque(maxlen=10000)
        from matplotlib import font_manager
        available = {font.name for font in font_manager.fontManager.ttflist}
        preferred = ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei",
                     "Microsoft YaHei", "SimHei", "DejaVu Sans")
        plt.rcParams["font.sans-serif"] = [name for name in preferred if name in available]
        plt.rcParams["axes.unicode_minus"] = False
        self.demo = demo
        self.device_name = device_name
        self.receiver = None
        self.connection_error = None
        self.connection_thread = None
        self.closed = False
        self.started = time.monotonic()
        self.last_frame_time = None
        self.images = []
        self.labels = []
        self.summaries = []
        self.figure, axes = plt.subplots(1, 5, figsize=(15.6, 8.4))
        self.figure.set_facecolor("#f5f7fb")
        self.figure.subplots_adjust(left=0.035, right=0.965, top=0.80, bottom=0.48, wspace=0.26)
        self.figure.canvas.manager.set_window_title("手套实时触觉 · 热力图与 ADC 曲线")
        self.figure.text(0.035, 0.94, "手套实时触觉 · 热力图与曲线", fontsize=23, weight="bold", color="#15243b")
        subtitle = "模拟数据预览 · 非实际测量" if demo else f"实时原始 ADC · {device_name}"
        self.figure.text(0.035, 0.89, subtitle, fontsize=12, color="#52647e")
        for i, (ax, finger) in enumerate(zip(axes, FINGERS)):
            image = ax.imshow(
                np.zeros((3, 3)), cmap="YlOrRd", vmin=0, vmax=vmax,
                origin="upper", interpolation="nearest",
            )
            self.images.append(image)
            ax.set_title(f"{finger}\n", fontsize=15, weight="bold", color="#15243b", pad=5)
            ax.text(0.5, 1.035, f"通道 {i * 9 + 1:02d}–{i * 9 + 9:02d}",
                    transform=ax.transAxes, ha="center", fontsize=9, color="#687991")
            ax.set_xticks(range(3), ("1", "2", "3"))
            ax.set_yticks(range(3), ("1", "2", "3"))
            ax.tick_params(length=0, labelsize=9, colors="#687991", pad=6)
            ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
            ax.tick_params(which="minor", length=0)
            ax.grid(which="minor", color="white", linewidth=3)
            for spine in ax.spines.values():
                spine.set_visible(False)
            self.labels.append([
                ax.text(c, r, "—", ha="center", va="center", fontsize=16, weight="bold")
                for r in range(3) for c in range(3)
            ])
            self.summaries.append(ax.text(
                0.5, -0.22, "等待数据", transform=ax.transAxes,
                ha="center", fontsize=10, color="#52647e",
            ))
        color_ax = self.figure.add_axes((0.29, 0.405, 0.42, 0.016))
        bar = self.figure.colorbar(self.images[0], cax=color_ax, orientation="horizontal")
        bar.set_label("ADC 原始读数（颜色量程统一）", fontsize=10, color="#52647e")
        bar.ax.tick_params(labelsize=9, colors="#687991")
        bar.outline.set_visible(False)
        self.trend_axes = self.figure.add_axes((0.065, 0.13, 0.90, 0.19))
        self.trend_axes.set_facecolor("#ffffff")
        self.trend_axes.set_title(f"各组平均 ADC · 最近 {self.history_seconds:g} 秒（界面采样）",
                                 loc="left", fontsize=11, color="#15243b", pad=10)
        self.trend_lines = [self.trend_axes.plot([], [], label=finger, linewidth=1.5)[0]
                            for finger in FINGERS]
        self.trend_axes.set_xlim(0, self.history_seconds)
        self.trend_axes.set_ylim(0, 1)
        self.trend_axes.set_xlabel("启动后经过时间 (s)", fontsize=9)
        self.trend_axes.set_ylabel("平均 ADC", fontsize=9)
        self.trend_axes.tick_params(labelsize=8)
        self.trend_axes.grid(alpha=0.2)
        self.trend_axes.legend(fontsize=8, ncol=5, loc="upper right", frameon=False)
        self.status = self.figure.text(0.035, 0.045, "等待连接", fontsize=10, color="#52647e")
        self.figure.text(0.965, 0.045, "手指顺序及阵列方向需实物确认", ha="right",
                         fontsize=9, color="#687991")
        self.figure.canvas.mpl_connect("close_event", lambda event: self.close())
        self.timer = self.figure.canvas.new_timer(interval=50)
        self.timer.add_callback(self.tick)

    def update_frame(self, frame, now=None):
        values = np.asarray(frame, dtype=float)
        if values.size != 45 or not np.isfinite(values).all():
            raise ValueError("需要 45 个有效 ADC 读数")
        arrays = values.reshape(5, 3, 3)
        for i, data in enumerate(arrays):
            image = self.images[i]
            image.set_data(data)
            for label, value in zip(self.labels[i], data.flat):
                label.set_text(f"{value:.0f}")
                red, green, blue, _ = image.cmap(image.norm(value))
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                label.set_color("white" if luminance < 0.48 else "#15243b")
            self.summaries[i].set_text(f"最大 {data.max():.0f}   平均 {data.mean():.0f}")

        elapsed = (time.monotonic() if now is None else now) - self.started
        self.history.append((elapsed, arrays.mean(axis=(1, 2))))
        cutoff = elapsed - self.history_seconds
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()
        stamps, means = zip(*self.history)
        means = np.asarray(means)
        for index, line in enumerate(self.trend_lines):
            line.set_data(stamps, means[:, index])
        self.trend_axes.set_xlim(max(0, cutoff), max(self.history_seconds, elapsed))
        self.trend_axes.set_ylim(0, max(1.0, float(means.max()) * 1.15))

    def start_receiver(self, receiver):
        self.receiver = receiver

        def connect():
            try:
                receiver.connect()
            except Exception as exc:
                self.connection_error = str(exc)
            finally:
                if self.closed:
                    receiver.stop()

        self.connection_thread = threading.Thread(target=connect, daemon=True)
        self.connection_thread.start()

    def tick(self):
        if self.closed:
            return False
        now = time.monotonic()
        if self.demo:
            self.update_frame(demo_frame(now - self.started), now=now)
            message = "模拟数据 · 每个格子代表一个采样点 · 终端 Ctrl+C 退出"
        elif self.connection_error:
            message = f"连接错误：{self.connection_error}"
        elif self.receiver is None or not self.receiver.connected:
            state = "等待首帧数据" if self.last_frame_time is None else "保留上次读数"
            message = f"正在连接 / 重连 {self.device_name} · {state}"
        else:
            frame = self.receiver.get_data()
            if frame is not None:
                try:
                    self.update_frame(frame, now=now)
                except (ValueError, TypeError) as exc:
                    self.status.set_text(f"数据格式错误：{exc}")
                    self.figure.canvas.draw_idle()
                    return True
                self.last_frame_time = now
            if self.last_frame_time is None:
                message = f"已连接 {self.device_name} · 等待首帧数据"
            else:
                age = now - self.last_frame_time
                state = "实时接收" if age < 1 else f"已 {age:.1f} 秒无新数据"
                message = f"{state} · {self.device_name} · 原始 ADC · 终端 Ctrl+C 退出"
        self.status.set_text(message)
        self.figure.canvas.draw_idle()
        return True

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.timer.stop()
        if self.receiver is not None:
            self.receiver.stop()


def main():
    parser = argparse.ArgumentParser(description="通过蓝牙实时显示手套五组 3×3 热力图与平均 ADC 曲线")
    parser.add_argument("--name", help="手套蓝牙名称，例如 TG629_L")
    parser.add_argument("--address", help="手套蓝牙 MAC 地址")
    parser.add_argument("--vmax", type=float, default=4095, help="颜色上限，默认 4095；读数较小时可设为 500")
    parser.add_argument("--history-seconds", type=float, default=30, help="曲线显示最近多少秒，默认 30；最多保留 10000 个界面采样点")
    parser.add_argument("--demo", action="store_true", help="使用明确标记的模拟数据，无需手套")
    parser.add_argument("--save", type=Path, help="配合 --demo 保存静态预览图，不打开浏览器")
    args = parser.parse_args()
    if not np.isfinite(args.vmax) or args.vmax <= 0:
        parser.error("--vmax 必须是大于 0 的有限数值")
    if not np.isfinite(args.history_seconds) or args.history_seconds <= 0:
        parser.error("--history-seconds 必须是大于 0 的有限数值")
    if args.save and not args.demo:
        parser.error("--save 仅用于 --demo 模拟预览")

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    else:
        matplotlib.use("WebAgg")
        matplotlib.rcParams["webagg.address"] = "127.0.0.1"
    import matplotlib.pyplot as plt

    receiver = None
    device_name = args.name or ""
    if not args.demo:
        sdk_dir = find_sdk()
        if sdk_dir and str(sdk_dir) not in sys.path:
            sys.path.insert(0, str(sdk_dir))
        from glove_api import StableBLEReceiver
        from config.config_loader import get_config
        config = get_config()
        device_name = args.name or config.ble.name
        receiver = StableBLEReceiver(
            uuid=config.ble.notify_uuid, address=args.address,
            device_name=device_name, connect_timeout=config.ble.connect_timeout,
        )

    plot = FingertipArrays(plt, args.vmax, demo=args.demo, device_name=device_name,
                          history_seconds=args.history_seconds)
    try:
        if args.save:
            # Synthetic history only: no BLE data is read in preview mode.
            for elapsed in np.linspace(0, min(args.history_seconds, 30), 151):
                plot.update_frame(demo_frame(elapsed), now=plot.started + elapsed)
            plot.status.set_text("模拟数据预览 · 非实际测量 · 曲线为模拟 ADC")
            args.save.parent.mkdir(parents=True, exist_ok=True)
            plot.figure.savefig(args.save, dpi=160, facecolor=plot.figure.get_facecolor())
            print(f"模拟预览已保存：{args.save}")
            return
        if receiver is not None:
            plot.start_receiver(receiver)
        plot.tick()
        plot.timer.start()
        print("[信息] 图表将在本机浏览器中显示，若未自动打开，请访问终端提示的地址。")
        print("[信息] 在终端按 Ctrl+C 停止接收；关闭浏览器标签页不会停止程序。")
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        plot.close()
        plt.close(plot.figure)


if __name__ == "__main__":
    main()
