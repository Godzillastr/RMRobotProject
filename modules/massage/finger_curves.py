"""Five-digit time series. Sleeve ADC sums and simulated forces have distinct units."""

import numpy as np

DIGITS = ("拇指", "食指", "中指", "无名指", "小指")
COLORS = ("#1D64C2", "#E26929", "#078676", "#8851B6", "#AC345D")
INK = "#152F44"


def sim_curves(log):
    t = np.asarray(log["time_s"])
    if "finger_force_xyz_n" in log:
        f = np.asarray(log["finger_force_xyz_n"])
        if f.shape != (len(t), 5, 3):
            raise ValueError("五指力向量形状无效")
        return t, np.linalg.norm(f, axis=2), np.linalg.norm(f.sum(1), axis=1)
    # Earlier archives contain scalar normal loads plus the combined wrench.
    return t, log["finger_load_n"], np.linalg.norm(log["contact_wrench"][:, :3], axis=1)


def _baseline(trace):
    for key in ("baseline", "baseline_raw", "sleeve_baseline"):
        if key in trace:
            return np.asarray(trace[key], float)
    return None


def sleeve_curves(trace):
    prefix = "sleeve_" if "sleeve_raw_adc" in trace else ""
    if prefix + "raw_adc" not in trace or prefix + "received_ns" not in trace:
        raise ValueError("此标定只含统计量，没有 ADC 时间序列。请重新采集 4.3。")
    raw = np.asarray(trace[prefix + "raw_adc"], float)
    stamps = np.asarray(trace[prefix + "received_ns"], np.int64)
    order = np.asarray(trace[prefix + "order"])
    if (
        stamps.ndim != 1
        or len(stamps) < 2
        or raw.shape != (len(stamps), 5, 9)
        or order.shape != (5,)
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), np.arange(5))
        or not np.isfinite(raw).all()
        or np.any(np.diff(stamps) < 0)
    ):
        raise ValueError("指套采样时间、ADC 或五指顺序无效")
    zero = _baseline(trace)
    if zero is not None:
        if zero.shape != (5, 9) or not np.isfinite(zero).all():
            raise ValueError("指套空载基线无效")
        raw = np.maximum(raw - zero, 0.0)
    values = raw[:, order].sum(2)
    return (stamps - stamps[0]) * 1e-9, values, values.sum(1)


def _figure(title, subtitle):
    import matplotlib.pyplot as plt
    from modules.offline_grasp.compare_view import configure_fonts

    configure_fonts(plt)
    fig, ax = plt.subplots(
        2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]}
    )
    fig.subplots_adjust(left=0.1, right=0.97, top=0.76, bottom=0.12, hspace=0.23)
    fig.text(0.1, 0.927, title, weight="bold", color=INK, fontsize=17)
    fig.text(0.1, 0.87, subtitle, color="#516A7A", fontsize=10.5)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color("#C8D3DD")
        a.grid(axis="y", alpha=0.22)
        a.tick_params(labelsize=9, colors=INK)
        a.margins(x=0, y=0.11)
    return fig, ax


def _draw(ax, t, series, total, ylabels, windows):
    for i, color in enumerate(COLORS):
        ax[0].plot(t, series[:, i], color=color, label=DIGITS[i], lw=1.45)
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, ncol=5, borderaxespad=0)
    ax[1].plot(t, total, color=INK, lw=1.55)
    for a, label in zip(ax, ylabels):
        a.set_ylabel(label, color=INK)
        for j, (start, end, name) in enumerate(windows):
            a.axvspan(
                start, end, color=("#DBEAFB", "#FCEACD", "#D9EFE9")[j % 3], alpha=0.44, zorder=-2
            )
            if a is ax[0] and end - start > 0.03 * np.ptp(t):
                a.text(
                    (start + end) / 2,
                    0.96,
                    name,
                    ha="center",
                    va="top",
                    fontsize=9,
                    color="#36526B",
                    transform=a.get_xaxis_transform(),
                )
    ax[1].set_xlabel("时间（s）", color=INK)


def plot_sim(log):
    t, series, total = sim_curves(log)
    stage = np.asarray(log["stage"])
    start = max(0, np.searchsorted(t, t[np.argmax(total > 0.01)] - 0.4))
    t, series, total, stage = t[start:], series[start:], total[start:], stage[start:]
    labels = {
        "Hover above": "悬停",
        "Descend to start": "下降",
        "Hand close": "合拢",
        "Massage cycles": "按揉",
    }
    windows = []
    for name in dict.fromkeys(stage):
        times = t[stage == name]
        windows.append((times[0], times[-1], labels.get(name, name)))
    kind = "各指合力" if "finger_force_xyz_n" in log else "各指法向载荷"
    fig, ax = _figure(
        "五指接触力与整手合力   /   MuJoCo 仿真",
        f"从首次接触前开始显示，横轴沿用回放时钟。下图为五指三维力向量之和的模长，峰值 {total.max():.2f} N。",
    )
    _draw(ax, t, series, total, [kind + "（N）", "五指合力（N）"], windows)
    for a in ax:
        a.set_ylim(bottom=0, top=a.get_ylim()[1] * 1.10)
    ax[1].fill_between(t, 0, total, color="#5388A7", alpha=0.12)
    return fig


def plot_sleeves(trace):
    t, series, total = sleeve_curves(trace)
    calibrated = _baseline(trace) is not None
    title = "五指触觉响应   /   TG629-L 指套实测"
    desc = (
        "各指累加 9 个测点扣除空载基线后的正增量。下图为五指增量之和，单位为 ADC。"
        if calibrated
        else "本段未记录空载基线。上图为各指 9 路原始读数之和，下图为全部 45 路之和，含传感器静态偏置。"
    )
    fig, ax = _figure(title, desc)
    windows = []
    if "calibration_ranges" in trace:
        for (lo, hi), name in zip(trace["calibration_ranges"], ("空载", *DIGITS, "松开")):
            windows.append((t[lo], t[hi - 1], name))
    unit = "ΔADC" if calibrated else "ADC"
    _draw(ax, t, series, total, [f"各指（{unit}）", f"五指总和（{unit}）"], windows)
    for a in ax:
        low, high = a.get_ylim()
        a.set_ylim(0 if calibrated else max(0, low), high + 0.12 * (high - low))
    return fig
