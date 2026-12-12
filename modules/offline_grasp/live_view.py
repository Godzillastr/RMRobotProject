"""Observe an actuator-driven episode without changing its physical timestep."""
from contextlib import contextmanager
from dataclasses import dataclass
from queue import SimpleQueue
import copy
import time

import numpy as np


@dataclass
class ViewClock:
    speed: float=1.
    paused: bool=False
    sim_origin: float=0.
    wall_origin: float=0.

    def __post_init__(self):
        if not np.isfinite(self.speed) or self.speed<=0:
            raise ValueError('观看速度必须为有限正数')

    def wait_time(self,sim_time,wall_time):
        return max(0.,self.wall_origin+(sim_time-self.sim_origin)/self.speed-wall_time)

    def set_speed(self,speed, *, sim_time,wall_time):
        if not np.isfinite(speed) or speed<=0:
            raise ValueError('观看速度必须为有限正数')
        self.speed=float(speed)
        self.sim_origin,self.wall_origin=float(sim_time),float(wall_time)

    def pause(self, *, sim_time):
        self.paused=True
        self.sim_origin=float(sim_time)

    def resume(self, *, sim_time,wall_time):
        self.paused=False
        self.sim_origin,self.wall_origin=float(sim_time),float(wall_time)


class LiveObserver:
    def __init__(self,window,scene,keys,display_model,display_data, *, speed=1.,start_paused=False,
                 action=None,settle_s=0.):
        self.window,self.scene,self.keys=window,scene,keys
        self.display_model,self.display_data=display_model,display_data
        self.clock=ViewClock(speed=speed,paused=start_paused,wall_origin=time.monotonic())
        self.closeup=True
        self.contacts=True
        self.last_render=0.
        self.initial_cube=scene.data.body('cube').xpos.copy()
        self.camera_changed=True
        self.action,self.settle_s=action,float(settle_s)

    def __call__(self,scene,sim_time):
        import mujoco
        while self.window.is_running():
            now=time.monotonic()
            while not self.keys.empty():
                key=self.keys.get()
                if key==32:
                    if self.clock.paused:self.clock.resume(sim_time=sim_time,wall_time=now)
                    else:self.clock.pause(sim_time=sim_time)
                elif key in (43,61,334,45,333):
                    multiplier=.5 if key in (45,333) else 2.
                    speed=np.clip(self.clock.speed*multiplier,.125,8.)
                    self.clock.set_speed(speed,sim_time=sim_time,wall_time=now)
                elif key==86:
                    self.closeup=not self.closeup
                    self.camera_changed=True
                elif key==67:self.contacts=not self.contacts
            if now-self.last_render>=1/60:
                from modules.offline_grasp.simulation import contact_metrics,robot_table_metrics
                cube_contact=contact_metrics(scene)
                table=robot_table_metrics(scene)
                cube=scene.data.body('cube')
                height=scene.data.geom('worktable').xpos[2]+scene.model.geom('worktable').size[2]
                clearance=cube.xpos[2]-np.abs(cube.xmat.reshape(3,3)[2])@scene.cube_halfsize-height
                with self.window.lock():
                    # Copy only into the detached display; GUI sync never owns physics.
                    mujoco.mj_copyData(self.display_data,self.display_model,scene.data)
                    # Observation must not inject mouse-driven perturbation forces.
                    self.window.perturb.active=0
                    self.window.perturb.active2=0
                    if self.closeup:
                        self.window.cam.lookat[:]=.7*cube.xpos+.3*scene.data.body('right_base_link').xpos
                    else:
                        self.window.cam.lookat[:]=(self.initial_cube+np.array([0,0,.3]))/2
                    if self.camera_changed:
                        self.window.cam.distance=.35 if self.closeup else 1.35
                        self.camera_changed=False
                    self.window.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=self.contacts
                    self.window.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE]=self.contacts
                state='PAUSED' if self.clock.paused else 'RUNNING'
                forces=' / '.join(f'{v:.2f}' for v in cube_contact['finger_force_n'])
                source_text=''
                if self.action is not None:
                    t=np.asarray(self.action['time_s'])
                    index=int(np.clip(np.searchsorted(t,max(0.,sim_time-self.settle_s),side='right')-1,0,len(t)-1))
                    source=float(self.action['source_recording_time_s'][index])
                    source_text=f' | Source {source:.2f} s' if np.isfinite(source) else ' | Preparation'
                self.window.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    f'{state} | Sim {sim_time:.2f} s{source_text} | {self.clock.speed:g}x\n'
                    f'Cube bottom {clearance*1000:+.1f} mm | hand-table {sum(table["robot_table_force_n"]):.2f} N\n'
                    f'Cube contact N: {forces}',
                    'Space: pause | +/-: speed | V: camera | C: contact forces'))
                self.window.sync()
                self.last_render=now
            if self.clock.paused:
                time.sleep(.01)
                continue
            delay=self.clock.wait_time(sim_time,now)
            if delay<=0:return True
            time.sleep(min(.01,delay))
        return False


@contextmanager
def live_observer(scene, *, speed=1.,start_paused=False,action=None,settle_s=0.):
    import mujoco
    import mujoco.viewer
    from modules.sim_teleop.app import managed_window
    keys=SimpleQueue()
    display_model=copy.deepcopy(scene.model)
    display_data=mujoco.MjData(display_model)
    mujoco.mj_copyData(display_data,display_model,scene.data)
    with managed_window(mujoco.viewer.launch_passive,display_model,display_data,
                        key_callback=keys.put,show_left_ui=False,show_right_ui=False) as window:
        with window.lock():
            window.cam.azimuth,window.cam.elevation=135,-28
            window.opt.geomgroup[0]=0
            window.opt.sitegroup[3]=0
        print('实时观察：空格暂停，+/- 速度，V 全景/近景，C 接触点/接触力；关闭窗口保存部分结果。',flush=True)
        yield LiveObserver(window,scene,keys,display_model,display_data,speed=speed,start_paused=start_paused,
                           action=action,settle_s=settle_s)
