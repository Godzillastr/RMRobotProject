"""Render saved MuJoCo states in a fresh, headless OpenGL context."""
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco as mj
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.massage.bust import replay_xml


def render(log_path, output, fps=20):
    with np.load(log_path, allow_pickle=False) as archive:
        log = {key: archive[key] for key in archive.files}
    model = mj.MjModel.from_xml_string(replay_xml(str(log["scene_xml"])))
    model.vis.quality.offsamples = 2
    model.vis.quality.shadowsize = 1024
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    origin = model.body("mannequin").pos.copy()
    axis = log["R_base_task"][:, 0]
    heading = np.degrees(np.arctan2(axis[1], axis[0]))
    camera.elevation = -23
    times = log["sim_time_s"]
    stages = log["stage"]
    names = list(dict.fromkeys(stages))
    labels = ["Hover", "Descend", "Close", "Massage"]
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", "960x480", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    canvas = np.empty((480, 960, 3), dtype=np.uint8)
    white, teal, grey = (242, 246, 253), (69, 221, 192), (166, 184, 206)

    def text(msg, x, y, scale=.5, color=white):
        cv2.putText(canvas, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, 1, cv2.LINE_AA)

    with mj.Renderer(model, 400, 704) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for stage_id, stage in enumerate(names):
            indices = np.flatnonzero(stages == stage)
            speed = (6, 2, 2, 1)[stage_id]
            start, end = times[indices[[0, -1]]]
            for t in np.arange(start, end + 1e-8, speed / fps):
                i = min(np.searchsorted(times, t), indices[-1])
                data.qpos[:] = log["sim_qpos"][i]
                mj.mj_forward(model, data)
                zoom = np.clip((t - end + 5) / 5, 0, 1) if stage_id == 0 else 1.
                zoom = zoom**2 * (3 - 2*zoom)
                camera.lookat[:] = (1-zoom)*(origin*.5 + [0, 0, .22]) + zoom*origin
                camera.azimuth = heading + 207 - 51 * zoom
                camera.elevation = -23 + 7 * zoom
                camera.distance = 1.45 - zoom * .93
                renderer.update_scene(data, camera=camera)
                canvas[:] = (16, 25, 39)
                canvas[48:448, :704] = renderer.render()
                text("RM65  /  GaiaHand    |    MuJoCo", 20, 31, .62)
                text(f"{stage_id+1}   {labels[stage_id]}    {t:05.2f} s    {speed}x", 433, 31, .55, teal)
                text("SHOULDER NORMAL", 724, 76, .55, grey)
                text(f"{log['contact_normal_n'][i]:.2f} N", 724, 118, 1.0, teal)
                text("FINGER LOADS  /  N", 724, 163, .5, grey)
                for j, name in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
                    y = 197 + j * 46
                    force = log["finger_load_n"][i,j]
                    text(name, 724, y)
                    text(f"{force:5.2f}", 882, y)
                    canvas[y+9:y+14, 724:940] = (42, 57, 73)
                    canvas[y+9:y+14, 724:724+int(216*min(force/5,1))] = teal
                text(f"Other contact: {log['other_contact_n'][i]:.2f} N", 724, 437, .46, grey)
                text("SIMULATION     /     Contact forces averaged over one control interval", 20, 470, .45, grey)
                canvas[-4:, :int(960*t/times[-1])] = teal
                proc.stdin.write(canvas.tobytes())
    if proc.returncode:
        raise RuntimeError(f"ffmpeg exited with {proc.returncode}")


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))
