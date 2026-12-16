"""Mannequin-only pad retargeting and causal five-channel feedback."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

# Compliant pad model in distal-link axes (m). Local +Y points out of the palm.
RADII = np.array([[0.008, 0.004, 0.006]] + [[0.006, 0.004, 0.005]] * 4)
MAX_ANGLE_DEG = 35.0


def fit(kin, q, points, normals):
    """Track demonstrated tangential motion while aligning the five distal links."""
    faces = [1, 0, 0, 0, 0]
    n = normals[faces]
    origins = points[faces]
    # Thumb stays below the edge, moving tangentially to the back.
    down = n[1] - n[0] * (n[1] @ n[0])
    W = np.eye(3) / 0.014 + (1 / 0.0006 - 1 / 0.014) * n[:, :, None] * n[:, None, :]
    reg = np.r_[np.full(6, 4.0), np.full(16, 2.0)]
    rows = []
    for ref in q:
        x = kin.evaluate(ref)["tips"]
        targets = x + (RADII[:, 1] - ((x - origins) * n).sum(1))[:, None] * n
        targets[0] -= down * ((targets[0] - points[0]) @ n[1] + 0.024) / (down @ down)

        def support(e):
            rot = e["bones"][2::3]
            local = np.einsum("fij,fi->fj", rot, n)
            h = np.linalg.norm(local * RADII, axis=1)
            # Vector to support point toward +n. dh/dtheta = (v x n) . omega
            v = np.einsum("fij,fj->fi", rot, local * RADII**2 / h[:, None])
            return h, v

        def fun(row):
            e = kin.evaluate(row)
            h, _ = support(e)
            err = e["tips"] - targets - (h - RADII[:, 1])[:, None] * n
            return np.r_[
                (W @ err[..., None]).ravel(),
                (row - ref) * reg,
                ((e["bones"][2::3, :, 1] + n) / 0.10).ravel(),
            ]

        def jac(row):
            e = kin.evaluate(row, derivatives=True)
            j = np.cross(
                -e["bones"][2::3, None, :, 1], e["bone_jac"][2::3].transpose(0, 2, 1)
            ).transpose(0, 2, 1)
            _, v = support(e)
            dh = np.einsum("fi,fij->fj", np.cross(v, n), e["bone_jac"][2::3])
            return np.vstack(
                [
                    (W @ (e["tip_jac"] - n[:, :, None] * dh[:, None, :])).reshape(-1, 22),
                    np.diag(reg),
                    j.reshape(-1, 22) / 0.10,
                ]
            )

        seed = rows[-1] if rows else np.clip(ref, *kin.bounds)
        sol = least_squares(fun, seed, jac=jac, bounds=kin.bounds, max_nfev=120)
        if not sol.success:
            raise ValueError("指腹姿态优化未收敛")
        rows.append(sol.x)
    result = gaussian_filter1d(rows, 1.3, axis=0, mode="wrap")

    def measure(seq):
        states = [kin.evaluate(r) for r in seq]
        centers = np.stack([e["tips"] for e in states])
        rotations = np.stack([e["bones"][2::3] for e in states])
        local = np.einsum("tfij,fi->tfj", rotations, -n)
        angles = np.degrees(np.arccos(np.clip(local[:, :, 1], -1, 1)))
        support = np.linalg.norm(local * RADII, axis=2)
        gap = 1000 * (((centers - origins) * n).sum(2) - support)
        return centers, angles, gap

    before, a0, g0 = measure(q)
    after, a1, g1 = measure(result)
    if (
        np.max(abs(result - np.roll(result, 1, axis=0))) > 0.1
        or np.max(abs(g1)) > 3
        or np.max(a1) > MAX_ANGLE_DEG
        or not np.isfinite(result).all()
    ):
        raise ValueError(
            f"指腹轨迹不连续或不满足姿态/间隙约束，最大偏角 {a1.max():.1f}°，最大间隙绝对值 {abs(g1).max():.2f} mm"
        )
    return dict(
        palmar=True,
        q_rad=result,
        before_m=before,
        after_m=after,
        angle_before_deg=a0,
        angle_after_deg=a1,
        gap_before_mm=g0,
        gap_after_mm=g1,
    )


class Feedback:
    """Only attenuate each face's feedforward force. No integral search for missing digits."""

    def __init__(self, frame, read):
        self.normals = frame["normals"]
        self.project = np.linalg.pinv(self.normals)
        self.budget = frame["dual_budget_n"]
        self.read = read
        self.history = []

    def approach(self, hand, fourth, dt, ramp):
        # Wait for the hand target to settle. Blend into the existing stage 4 ramp.
        moving = np.flatnonzero(np.max(abs(hand - hand[-1]), axis=1) > 1e-7)
        start = moving[-1] + 1 if moving.size else 0
        duration = min(max(dt, ramp), (len(hand) - 1 - start) * dt)
        if duration < 0.1:
            raise ValueError("指腹合拢缺少静止缓冲段或期望力爬升过快")
        t = np.clip((np.arange(len(hand)) - start) * dt / duration, 0.0, 1.0)
        reaction = self.budget * (np.array([0.45, 0.20]) @ self.normals)
        fade_span = min(len(fourth) * dt, max(dt, ramp))
        fade = np.clip(1 - (1 + np.arange(len(fourth))) * dt / fade_span, 0.0, 1.0)
        fourth += fade[:, None] * reaction
        return (t * t * (3 - 2 * t))[:, None] * reaction

    def step(self, fd, inward, time_s):
        levels = np.asarray(self.read(), float)
        if levels.shape != (5,) or not np.isfinite(levels).all() or np.any(levels < 0):
            raise RuntimeError("五指触觉数据无效")
        # The most loaded digit limits the entire shared shoulder motion.
        gain = 1 - np.clip([max(levels[1:]), levels[0]], 0.0, 1.0)
        gain *= np.clip((0.006 - self.normals @ inward) / 0.002, 0.0, 1.0)
        out = (np.maximum(0.0, fd @ self.project) * gain) @ self.normals
        self.history.append((time_s, levels.copy(), gain))
        return out * min(1.0, np.linalg.norm(fd) / max(1e-12, np.linalg.norm(out)))

    def result(self):
        return dict(
            zip(("pad_time_s", "pad_feedback", "pad_face_gain"), map(np.asarray, zip(*self.history)))
        )


def check_preview(sim, close_stage, active):
    """Reject incidental or off-pad contact before releasing the plan for replay."""
    times = sim["time_s"]
    close = np.flatnonzero(sim["stage"] == close_stage)
    hits = sim["on_patch_n"] > 0.01
    dual = hits[:, 0] & hits[:, 1:].any(1)
    if (
        not len(close)
        or not len(active)
        or not np.isfinite(sim["finger_load_n"]).all()
        or not np.isfinite(sim["other_contact_n"]).all()
        or not np.isfinite(sim["on_patch_n"]).all()
        or np.max(sim["other_contact_n"]) > 0.01
        or np.max(sim["finger_load_n"] - sim["on_patch_n"]) > 0.01
    ):
        raise RuntimeError("预演存在非指腹、非目标面或其他部位接触，或记录无效")
    end = times[close[-1]]
    if end - times[close[0]] < 0.1 or not dual[close[times[close] >= end - 0.1]].all():
        raise RuntimeError("合拢末段未持续建立双面指腹接触，请复核定位和姿态")
    if (
        not dual[active].any()
        or np.max(np.diff(np.r_[end, times[active][dual[active]], times[active[-1]]])) > 0.25
    ):
        raise RuntimeError("预演按揉周期中双面接触丢失，请复核定位和姿态")


def plot_feedback(sim):
    """Time-aligned stage 3/4 diagnostics for simulation and instrumented replay."""
    import matplotlib.pyplot as plt

    use = sim["time_s"] >= sim["pad_time_s"][0] - 1e-7
    t = sim["time_s"][use] - sim["pad_time_s"][0]
    tp = sim["pad_time_s"] - sim["pad_time_s"][0]
    stages = sim["stage"][use]
    fd = sim["desired_wrench"][use, :3] @ np.linalg.pinv(sim["dual_normals"])
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True, layout="constrained")
    for ax in axes:
        ax.axvspan(0, t[stages == stages[0]][-1], color="#EFB254", alpha=0.15)
        ax.grid(alpha=0.2)
    axes[0].plot(t, fd)
    axes[0].legend(["Shoulder", "Back"], ncol=2)
    axes[0].set(ylabel="Fd components (N)", title="Closure (shaded) and kneading")
    axes[1].plot(tp, sim["pad_feedback"])
    axes[1].legend(["Thumb", "Index", "Middle", "Ring", "Little"], ncol=5)
    axes[1].set_ylabel("Relative response")
    axes[2].plot(tp, sim["pad_face_gain"])
    axes[2].set(xlabel="Time from closure (s)", ylabel="Force scale", ylim=(-0.05, 1.1))
    axes[2].legend(["Shoulder", "Back"], ncol=2)
    return fig


def verify_controller(sim, close_stage, massage_stage):
    """Catch a stale kernel that read a new plan with a pre-feedback controller."""
    close = sim["stage"] == close_stage
    times = sim["time_s"][close | (sim["stage"] == massage_stage)]
    if (not bool(sim.get("palmar")) or "pad_feedback" not in sim or "pad_time_s" not in sim
            or sim["pad_feedback"].shape != (len(times), 5)
            or not np.isfinite(sim["pad_feedback"]).all()
            or sim["pad_time_s"].shape != times.shape
            or not np.allclose(sim["pad_time_s"], times, rtol=0, atol=1e-7)):
        raise RuntimeError("预演缺少同步逐指反馈，请重启内核并重新运行 1、3.2 和预演")
    force = sim["desired_wrench"][close, :3]
    if not np.isfinite(force).all() or not np.any(np.linalg.norm(force, axis=1) > 1e-6):
        raise RuntimeError("第三阶段 Fd 无效或始终为零，未验证主动靠近，禁止回放")
