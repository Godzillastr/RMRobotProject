"""Show live TG629-L taxel readings in a desktop window."""

import argparse
from collections import deque
from pathlib import Path
import sys
from threading import Lock
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.sim_teleop.streams import SubprocessSource, validate_adc

ORDER = [4, 3, 2, 1, 0]
DIGITS = ("拇指", "食指", "中指", "无名指", "小指")
MAX_AGE_NS = 100_000_000
WINDOW_SECONDS = 30
WINDOW_NS = WINDOW_SECONDS * 1_000_000_000
COLORS = ("#2166ac", "#d66b22", "#088362", "#8246ad", "#b43a63")


def chart_series(now, readings, baseline, use_peak):
    """Preserve BLE timing and break lines across missing samples."""
    if not readings:
        return np.empty(0), np.empty((0, 5)), np.empty(0)
    stamps = np.array([stamp for stamp, _ in readings], dtype=np.int64)
    raw = np.stack([raw for _, raw in readings])
    values = raw if baseline is None else raw - baseline
    sums = np.maximum(values, 0).sum(2)
    fingers = values.max(2) if use_peak else sums
    total = sums.sum(1)

    # Insert an empty point between packets after a gap without losing either packet.
    gaps = np.flatnonzero(np.diff(stamps) > MAX_AGE_NS)
    seconds = (stamps - now) * 1e-9
    seconds = np.insert(seconds, gaps + 1, (seconds[gaps] + seconds[gaps + 1]) / 2)
    fingers = np.insert(fingers, gaps + 1, np.nan, axis=0)
    total = np.insert(total, gaps + 1, np.nan)
    return seconds, fingers, total


class RollingChart:
    def __init__(self, parent):
        from matplotlib import font_manager
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        fonts = {entry.name for entry in font_manager.fontManager.ttflist}
        family = next(
            (
                name
                for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei")
                if name in fonts
            ),
            None,
        )
        self.figure = Figure(figsize=(10, 6.0), dpi=100, layout="constrained")
        self.axes = tuple(self.figure.subplots(5, 1, sharex=True))
        self.names = DIGITS if family else ("Thumb", "Index", "Middle", "Ring", "Little")
        self.family = family
        self.lines = []
        for axis, name, color in zip(self.axes, self.names, COLORS):
            self.lines.append(axis.plot([], [], color=color, lw=1.35)[0])
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(alpha=0.2)
            axis.set_ylabel(name, fontfamily=family)
        self.axes[-1].set_xlim(-WINDOW_SECONDS, 0)
        self.axes[-1].set_xlabel(
            "相对当前时间 (s)" if family else "Time relative to now (s)", fontfamily=family
        )
        self.canvas = FigureCanvasTkAgg(self.figure, parent)
        self.canvas.get_tk_widget().grid(row=3, sticky="nsew", padx=10, pady=(8, 0))

    def update(self, now, readings, baseline, use_peak):
        seconds, fingers, _ = chart_series(now, readings, baseline, use_peak)
        unit = "ADC" if baseline is None else "ΔADC"
        if self.family:
            mode_label = "单点最大" if use_peak else "9路总和"
        else:
            mode_label = "Peak" if use_peak else "Sum"
        self.figure.suptitle(f"{mode_label} ({unit})", fontfamily=self.family, fontsize=10)
        for i, (axis, line, name) in enumerate(zip(self.axes, self.lines, self.names)):
            line.set_data(seconds, fingers[:, i])
            axis.set_ylabel(f"{name}\n({unit})", fontfamily=self.family)
            axis.relim()
            axis.autoscale_view(scalex=False)
        self.canvas.draw_idle()


def view(address, calibration):
    command = [
        sys.executable,
        "-u",
        ROOT / "scripts/massage_sleeves.py",
        "--address",
        address,
    ]
    readings = deque()
    lock = Lock()

    def ingest(message):
        if message["kind"] == "glove":
            raw = validate_adc(message["data"]["adc"])[ORDER]
            stamp = message["received_ns"]
            with lock:
                readings.append((stamp, raw))
                while readings and stamp - readings[0][0] > WINDOW_NS:
                    readings.popleft()

    source = SubprocessSource(command, on_message=ingest)
    baseline = None
    if calibration:
        with np.load(calibration, allow_pickle=False) as data:
            if not np.array_equal(data["order"], ORDER):
                raise ValueError("标定文件的五指顺序与指套不一致")
            baseline = np.asarray(data["baseline"], float)[ORDER]

    window = tk.Tk()
    window.title("TG629-L 实时读数")
    window.geometry("1120x900")
    window.columnconfigure(0, weight=1)
    window.rowconfigure(3, weight=1)
    toolbar = ttk.Frame(window, padding=(10, 8))
    toolbar.grid(row=0, sticky="ew")
    show_delta = tk.BooleanVar(value=False)
    show_peak = tk.BooleanVar(value=False)
    status = tk.StringVar(value="等待指套连接…")
    baseline_status = tk.StringVar(value="已载入标定基线" if calibration else "尚未采集基线")
    ttk.Checkbutton(toolbar, text="显示带正负号的 ΔADC", variable=show_delta).pack(
        side="left", padx=(0, 12)
    )
    capture_start = None

    def capture_baseline():
        nonlocal capture_start
        capture_start = time.monotonic_ns()
        zero_button.state(["disabled"])
        baseline_status.set("正在采集 2 秒基线，请保持五指空载")

    def reset_baseline():
        nonlocal baseline, capture_start
        capture_start = None
        baseline = None
        show_delta.set(False)
        zero_button.state(["!disabled"])
        baseline_status.set("尚未采集基线")

    zero_button = ttk.Button(toolbar, text="采空载基线 · 2 秒", command=capture_baseline)
    zero_button.pack(side="left", padx=(0, 8))
    ttk.Button(toolbar, text="清除基线", command=reset_baseline).pack(side="left")
    ttk.Checkbutton(toolbar, text="曲线显示单点最大值", variable=show_peak).pack(side="left", padx=10)
    ttk.Label(toolbar, textvariable=baseline_status).pack(side="left", padx=15)
    ttk.Label(window, textvariable=status, padding=(10, 0, 10, 8)).grid(row=1, sticky="ew")

    taxels = tuple(f"ch{i}" for i in range(1, 10))
    columns = ("finger", *taxels, "peak", "drift", "sum")
    table = ttk.Treeview(window, columns=columns, show="headings", height=6)
    table.grid(row=2, sticky="nsew", padx=10, pady=(0, 8))
    headings = ("手指", *(f"测点 {i}" for i in range(1, 10)), "单点最大 Δ", "最大绝对偏差", "正增量总和")
    for key, title in zip(columns, headings):
        table.heading(key, text=title)
        table.column(key, width=65 if key in taxels else 102, anchor="center")
    for name in DIGITS:
        table.insert("", "end", iid=name, values=(name, *("—",) * 12))
    table.insert("", "end", iid="total", values=("五指总和", *("—",) * 12))
    chart = RollingChart(window)
    last_chart = 0
    ttk.Label(
        window,
        text="单位 ADC。单点最大 Δ 与停机检查使用同一口径。关窗后可运行 4.3。",
        padding=(10, 0, 10, 8),
    ).grid(row=4, sticky="ew")

    def tick():
        nonlocal baseline, capture_start, last_chart
        now = time.monotonic_ns()
        with lock:
            while readings and now - readings[0][0] > WINDOW_NS:
                readings.popleft()
            latest = readings[-1] if readings else None
            history = list(readings) if now - last_chart >= 200_000_000 else None
            capture = (
                [
                    (stamp, raw)
                    for stamp, raw in readings
                    if capture_start <= stamp <= capture_start + 2e9
                ]
                if capture_start is not None and now >= capture_start + 2e9
                else None
            )
        fresh = latest is not None and 0 <= now - latest[0] <= MAX_AGE_NS
        if capture is not None:
            if (
                len(capture) >= 20
                and np.diff([stamp for stamp, _ in capture]).max() <= MAX_AGE_NS
                and fresh
            ):
                baseline = np.median(np.stack([raw for _, raw in capture]), axis=0)
                baseline_status.set("已采空载基线 · 仅用于此窗口")
                show_delta.set(True)
            else:
                baseline_status.set("采样不连续，基线未更新")
            capture_start = None
            zero_button.state(["!disabled"])

        report = source.frames.get("status", max_age=3.0)
        worker = report["data"].get("glove", "") if report else ""
        if source.process.poll() is not None:
            status.set("采集程序已退出。请检查终端日志。")
        elif source.reader_error or source.protocol_errors:
            status.set("指套数据协议异常。")
        elif fresh:
            status.set(f"实时读数 · 最近一帧 {(now - latest[0])/1e6:.0f} ms 前 · {address}")
        else:
            status.set(f"等待有效 ADC 数据 · {worker or address}")
        if (
            not fresh
            or source.process.poll() is not None
            or source.reader_error
            or source.protocol_errors
        ):
            for name in (*DIGITS, "total"):
                table.item(name, values=(name if name != "total" else "五指总和", *("—",) * 12))
        else:
            raw = latest[1]
            delta = raw - baseline if baseline is not None else None
            visible = delta if show_delta.get() and delta is not None else raw
            for i, name in enumerate(DIGITS):
                summary = (
                    (
                        f"{delta[i].max():.1f}",
                        f"{abs(delta[i]).max():.1f}",
                        f"{np.maximum(delta[i],0).sum():.1f}",
                    )
                    if delta is not None
                    else ("—", "—", "—")
                )
                table.item(name, values=(name, *(f"{v:g}" for v in visible[i]), *summary))
            total = f"{np.maximum(delta, 0).sum():.1f}" if delta is not None else "—"
            table.item("total", values=("五指总和", *("—",) * 11, total))
        if history is not None:
            chart.update(now, history, baseline, show_peak.get())
            last_chart = now
        window.after(100, tick)

    with source:
        window.after(0, tick)
        window.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", default="0C:3D:5E:B7:D8:4F")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    view(args.address, args.calibration)
