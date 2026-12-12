"""Render saved physical states. State restoration here never determines success."""
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np


def render_result(directory, *, fps=10., overwrite=False):
    from PIL import Image,ImageDraw,ImageFont
    directory=Path(directory)
    if not np.isfinite(fps) or not 0<fps<=60:
        raise ValueError('视频帧率必须在 0..60 之间')
    target=directory/'replay.mp4'
    if target.exists() and not overwrite:
        raise FileExistsError(f'视频已存在：{target}')
    summary=json.loads((directory/'summary.json').read_text())
    with np.load(directory/'states.npz',allow_pickle=False) as z:
        states={key:z[key] for key in z.files}
    with np.load(directory/'metrics.npz',allow_pickle=False) as z:
        metrics={key:z[key] for key in z.files}
    model=mujoco.MjModel.from_xml_path(str(directory/'scene.xml'))
    data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,0)
    initial_cube=data.joint('cube_free').qpos[:3].copy()
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
    camera.azimuth,camera.elevation,camera.distance=135,-25,1.35
    camera.lookat[:]=(initial_cube+np.array([0,0,.3]))/2
    close=mujoco.MjvCamera();mujoco.mjv_defaultCamera(close)
    close.azimuth,close.elevation,close.distance=135,-28,.35
    font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(font_path,17) if Path(font_path).exists() else ImageFont.load_default()
    small=ImageFont.truetype(font_path,14) if Path(font_path).exists() else ImageFont.load_default()
    count=int(np.ceil(states['time_s'][-1]*fps))+1
    stamps=np.linspace(states['time_s'][0],states['time_s'][-1],count)
    stage_start=np.r_[0,np.flatnonzero(states['stage'][1:]!=states['stage'][:-1])+1]
    maximum=int(np.argmax(metrics['clearance_m']))
    selected=[0,int(np.searchsorted(stamps,metrics['time_s'][maximum])),
              int(np.searchsorted(stamps,states['time_s'][stage_start[-2]])) if len(stage_start)>1 else count//2,
              count-1]
    selected=[int(np.clip(i,0,count-1)) for i in selected]
    images={}
    args=['ffmpeg','-hide_banner','-loglevel','error','-y' if overwrite else '-n',
          '-f','rawvideo','-pix_fmt','rgb24','-s','1280x568','-r',str(fps),'-i','pipe:0',
          '-an','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p',str(target)]
    process=subprocess.Popen(args,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        with mujoco.Renderer(model,height=480,width=640) as renderer:
            for frame,stamp in enumerate(stamps):
                index=int(np.clip(np.searchsorted(states['time_s'],stamp),0,len(states['time_s'])-1))
                metric=int(np.clip(np.searchsorted(metrics['time_s'],stamp),0,len(metrics['time_s'])-1))
                data.qpos[:]=states['qpos'][index]
                data.qvel[:]=states['qvel'][index]
                data.ctrl[:]=states['controls'][index]
                mujoco.mj_forward(model,data)
                close.lookat[:]=.7*data.body('cube').xpos+.3*data.body('right_base_link').xpos
                canvas=Image.new('RGB',(1280,568),'#141c27')
                renderer.update_scene(data,camera=camera)
                canvas.paste(Image.fromarray(renderer.render()),(0,64))
                renderer.update_scene(data,camera=close)
                canvas.paste(Image.fromarray(renderer.render()),(640,64))
                draw=ImageDraw.Draw(canvas)
                draw.text((15,7),f'Offline contact test | {stamp:.2f} s | {states["stage"][index]}',font=font,fill='white')
                clearance=metrics['clearance_m'][metric]*1000
                force=' / '.join(f'{v:.2f}' for v in metrics['finger_force_n'][metric])
                draw.text((15,32),f'Cube 50 mm / {summary["mass_kg"]*1000:g} g | bottom clearance {clearance:+.1f} mm | finger N: {force}',font=font,fill='#ace7ed')
                draw.text((15,547),'Actuator-driven dynamics | Original skeleton retargeter | SUCCESS' if summary['reliable_success'] else
                          'Actuator-driven dynamics | Original skeleton retargeter | RESULT: NO RELIABLE LIFT',font=small,fill='#f0c481')
                process.stdin.write(canvas.tobytes())
                if frame in selected:images[frame]=canvas.copy()
                if frame and frame%250==0:
                    print(f'视频渲染 {frame}/{count}',flush=True)
        process.stdin.close()
        errors=process.stderr.read().decode()
        if process.wait():raise RuntimeError(errors)
    except BaseException:
        process.kill();process.wait()
        raise
    sheet=Image.new('RGB',(1280,1136),'#141c27')
    for n,i in enumerate(selected):
        # Contact sheet uses the close-up with its corresponding caption.
        frame=images[i]
        panel=Image.new('RGB',(640,568),'#141c27')
        panel.paste(frame.crop((640,64,1280,544)),(0,64))
        d=ImageDraw.Draw(panel)
        d.text((12,10),f'Simulation {stamps[i]:.2f} s',font=font,fill='white')
        d.text((12,36),'Actual physical cube and robot',font=small,fill='#ace7ed')
        sheet.paste(panel,((n%2)*640,(n//2)*568))
    sheet.save(directory/'preview.png')
    return target
