"""Offline grasp validation must preserve lifting motion and require real support."""
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation


class OfflineGraspTests(unittest.TestCase):
    def api(self, name):
        try:
            return importlib.import_module('modules.offline_grasp.'+name)
        except ModuleNotFoundError:
            self.fail('尚未实现离线抓取 '+name)

    def test_mocap_world_keeps_absolute_positions_and_full_cube_rotation(self):
        rigid=np.eye(4)
        rigid[:3,3]=[.2,.3,.4]
        rigid[:3,:3]=Rotation.from_euler('y',30,degrees=True).as_matrix()
        cube=np.eye(4)
        p=self.api('placement').initial_placement(rigid,cube)
        np.testing.assert_allclose(p['alignment'][:3,3],[0,0,0],atol=1e-12)
        np.testing.assert_allclose(p['initial_cube'][:3,3],[.2,-.4,.3],atol=1e-12)
        np.testing.assert_allclose(p['initial_cube'][:3,:3],
            [[.866025403784,0,.5],[.5,0,-.866025403784],[0,1,0]],atol=1e-10)
        np.testing.assert_allclose(p['base_pose'][:3,3],[-.6,-.2,-.1])
        with self.assertRaises(ValueError):
            self.api('placement').initial_placement(rigid,cube,cube_position=[-.6,0,.2])

    def test_model_base_transform_moves_kinematics_in_world(self):
        import mujoco
        from modules.sim_teleop.scene import build_scene
        scene=build_scene()
        old=scene.data.body('right_base_link').xpos.copy()
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
        pose[:3,3]=[-.6,-.2,-.1]
        self.api('placement').place_model_base(scene.model,pose)
        mujoco.mj_forward(scene.model,scene.data)
        np.testing.assert_allclose(scene.data.body('right_base_link').xpos,
                                   [-old[1]-.6,old[0]-.2,old[2]-.1],atol=1e-10)

    def test_explicit_relocated_mode_preserves_old_virtual_placement(self):
        rigid=np.eye(4);rigid[:3,3]=[.2,.3,.4]
        p=self.api('placement').initial_placement(rigid,np.eye(4),frame='relocated',
            cube_position=[-.6,0,.2],scene_yaw_deg=90.)
        np.testing.assert_allclose(p['initial_cube'][:3,3],[-.6,0,.2])
        np.testing.assert_allclose(p['initial_cube'][:3,:3],[[0,-1,0],[1,0,0],[0,0,1]],atol=1e-10)
        np.testing.assert_allclose(p['base_pose'],np.eye(4))
        np.testing.assert_allclose((p['alignment']@rigid)[:3,3],[-.6,0,.2])

    def test_simulate_rejects_base_override_instead_of_ignoring_it(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from scripts.simulate_rm65_gaia_grasp import main
        message=StringIO()
        with redirect_stderr(message),self.assertRaises(SystemExit) as error:
            main(['simulate','--base-position','-.6','-.2','-.1'])
        self.assertEqual(error.exception.code,2)
        self.assertIn('重新规划',message.getvalue())

    def test_trim_keeps_absolute_base_pose(self):
        pose=np.eye(4);pose[:3,3]=[-.6,-.2,-.1]
        action=dict(time_s=np.array([0.,.1,.2]),stage=np.array(['Initialize',
            'Recorded trajectory','Recorded trajectory']),config=json.dumps(dict(
                simulation_base_pose_world=pose.tolist())))
        actual=self.api('planning').recorded_only(action)
        np.testing.assert_allclose(json.loads(actual['config'])['simulation_base_pose_world'],pose)
        np.testing.assert_allclose(actual['time_s'],[0.,.1])

    def test_absolute_recording_rejects_unreachable_wrist_before_ik(self):
        root=Path(__file__).resolve().parents[1]
        recording=root/'workflow/output/rm65_gaia/offline_grasp/inputs/20261205_221830_136578913_0-7.3/recording.json'
        calibration=root/'workflow/output/rm65_gaia/cube_reconstruction/20261205_221830_136578913/calibration.json'
        with TemporaryDirectory() as folder:
            output=Path(folder)/'plan'
            with self.assertRaisesRegex(ValueError,'不可达'):
                self.api('planning').plan(recording,calibration,output,scene_frame='mocap-world')
            config=json.loads((output/'config.json').read_text())
            np.testing.assert_allclose(np.array(config['initial_cube_pose'])[:3,3],
                [.217515401,-.214592793,.181303560],atol=1e-8)
            np.testing.assert_allclose(np.array(config['simulation_base_pose_world'])[:3,3],[-.6,-.2,-.1])
            reach=json.loads((output/'reachability.json').read_text())
            self.assertFalse(reach['position_reachable'])
            self.assertGreater(reach['position_error_lower_bound_m'],.27)
            self.assertFalse((output/'plan.npz').exists())
            self.assertTrue((output/'failure.json').exists())

    def test_scene_initialization_uses_plan_world_base_pose(self):
        root=Path(__file__).resolve().parents[1]
        path=root/'workflow/output/rm65_gaia/offline_grasp/runs/20261205_221830_136578913_reach_baseline/planning/plan_with_wrist_diagnostics.npz'
        with np.load(path,allow_pickle=False) as archive:action=dict(archive)
        action=self.api('planning').recorded_only(action)
        original=self.api('simulation').initialize_scene(action)
        old_wrist=original.data.body('right_base_link').xpos.copy()
        config=json.loads(action['config'])
        pose=np.eye(4);pose[:3,3]=[-.6,-.2,-.1]
        config['simulation_base_pose_world']=pose.tolist()
        action['config']=json.dumps(config)
        scene=self.api('simulation').initialize_scene(action)
        np.testing.assert_allclose(scene.data.body('base_link').xpos,[-.6,-.2,-.1],atol=1e-10)
        np.testing.assert_allclose(scene.data.body('right_base_link').xpos,
                                   old_wrist+[-.6,-.2,-.1],atol=1e-10)
        np.testing.assert_allclose(scene.data.body('cube').xpos,[-.6,0,.2],atol=1e-10)

    def test_initial_alignment_preserves_common_object_hand_lift(self):
        positions = np.array([[.1,.2,.3],[.1,.2,.34]])
        rotations = np.tile(np.eye(3), (2,1,1))
        markers = positions[:,None] + np.array([[[.01,0,0],[0,.01,0],[0,0,.01]]])
        initial = np.eye(4)
        initial[:3,3] = [.4,.5,.6]
        p,r,m = self.api('targets').align_recorded_motion(positions,rotations,markers,initial)
        np.testing.assert_allclose(p, [[.4,.5,.6],[.4,.5,.64]])
        np.testing.assert_allclose(r, rotations)
        np.testing.assert_allclose(m[1]-m[0], np.tile([0,0,.04],(3,1)))
        # Hand maintains a fixed offset from the lifted object.
        hand = positions + [0,0,.1]
        relative = hand-positions
        fixed_object_hand = initial[:3,3]+relative
        np.testing.assert_allclose(fixed_object_hand[1]-fixed_object_hand[0], [0,0,0])
        aligned_hand = p+relative
        np.testing.assert_allclose(aligned_hand[1]-aligned_hand[0], [0,0,.04])

    def test_alignment_keeps_rotations_proper_and_rejects_reflection(self):
        initial = np.eye(4)
        initial[:3,:3] = Rotation.from_euler('y',90,degrees=True).as_matrix()
        p,r,_ = self.api('targets').align_recorded_motion(
            np.array([[0,0,0],[0,0,.04]]),np.tile(np.eye(3),(2,1,1)),np.zeros((2,3,3)),initial)
        np.testing.assert_allclose(p[1], [.04,0,0], atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(r), [1,1])
        initial[0,:3] *= -1
        with self.assertRaises(ValueError):
            self.api('targets').align_recorded_motion(
                np.zeros((2,3)),np.tile(np.eye(3),(2,1,1)),np.zeros((2,3,3)),initial)

    def test_notebook_settings_are_read_without_executing_cells(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root/'workflow/output/reference'
            output.mkdir(parents=True)
            np.savez(output/'ref.npz', config=json.dumps(dict(retarget_method='skeleton',
                skeleton_solver_settings=dict(thumb_sigma_m=.004))))
            source = """OUTPUT = ROOT / 'workflow/output/reference'
RETARGET_METHOD = 'skeleton'
SKELETON_REFERENCE_PLAN = OUTPUT / 'ref.npz'
SKELETON_TRAJECTORY_MODE = 'sequential'
NAIL_OFFSETS_MM = {f:[0,0,0] for f in ('thumb','index','middle','ring','little')}
PREPARATION_SLOWDOWN = 3.0
MIN_SLOWDOWN = 1.0
MAX_RECORDED_SLOWDOWN = 4.0
MAX_TOTAL_SLOWDOWN = None
raise RuntimeError('Device cells must never execute')
"""
            # Actual notebook uses a literal dictionary; avoid evaluating a comprehension.
            source=source.replace("{f:[0,0,0] for f in ('thumb','index','middle','ring','little')}",
                                  repr({f:[0,0,0] for f in ('thumb','index','middle','ring','little')}))
            path=root/'notebook.ipynb'
            path.write_text(json.dumps(dict(cells=[dict(cell_type='code',source=[source])])) )
            config=self.api('targets').notebook_settings(path,root=root)
            self.assertEqual(config['solver_settings']['trajectory_mode'],'sequential')
            self.assertEqual(config['solver_settings']['thumb_sigma_m'],.004)
            self.assertEqual(config['solver_settings']['sequential_smoothing_s'],.15)
            self.assertEqual(len(config['nail_offsets_mm']),5)
            self.assertEqual(config['preparation_slowdown'],3.)

    def test_planned_joints_map_by_name_and_exclude_object_freejoint(self):
        api=self.api('planning')
        q=np.array([[.1,.2,.3],[.4,.5,.6]])
        actual=api.controls_from_qpos(q,['a','b','c'],['c','a'])
        np.testing.assert_array_equal(actual,[[.3,.1],[.6,.4]])
        with self.assertRaises(ValueError):
            api.controls_from_qpos(q,['a','b','c'],['missing'])
        with self.assertRaises(ValueError):
            api.controls_from_qpos(np.zeros((2,10)),['a','b','cube_free'],['a','b'])

    def test_recorded_only_removes_preparation_and_preserves_source_mapping(self):
        action=dict(time_s=np.array([0.,.1,.2,.3]),stage=np.array(['Initialize','Hand close',
                'Recorded trajectory','Recorded trajectory']),controls=np.arange(88).reshape(4,22),
                qpos=np.arange(104).reshape(4,26),source_recording_time_s=np.array([np.nan,np.nan,0.,.1]),
                wrist_target_rot=np.tile(np.eye(3),(4,1,1)),initial_cube_pose=np.eye(4),
                bone_offsets=np.tile(np.eye(3),(15,1,1)),config=json.dumps({'retarget_method':'skeleton'}))
        t=self.api('planning').recorded_only(action)
        np.testing.assert_allclose(t['time_s'],[0.,.1],atol=1e-15)
        np.testing.assert_array_equal(t['controls'],action['controls'][2:])
        np.testing.assert_array_equal(t['qpos'],action['qpos'][2:])
        np.testing.assert_array_equal(t['source_recording_time_s'],[0.,.1])
        np.testing.assert_array_equal(t['initial_cube_pose'],np.eye(4))
        np.testing.assert_array_equal(t['bone_offsets'],action['bone_offsets'])
        np.testing.assert_array_equal(self.api('planning').recorded_only(t)['controls'],t['controls'])
        self.assertEqual(json.loads(t['config'])['removed_preparation_s'],.2)
        with self.assertRaises(ValueError):
            self.api('planning').recorded_only(dict(action,stage=np.array(['Initialize']*4)))

    def test_recorded_only_keeps_geometry_diagnostics_runnable(self):
        from modules.sim_teleop.scene import build_scene,HAND_NAMES,TIP_OFFSETS
        s=build_scene()
        with TemporaryDirectory() as folder:
            p=Path(folder)
            (p/'manifest.json').write_text(json.dumps(dict(control_names=HAND_NAMES,tip_offsets_m=TIP_OFFSETS)))
            (p/'recording.json').write_text(json.dumps(dict(hand_dir=str(p))))
            a=dict(time_s=np.array([0.,.005,.01]),stage=np.array(['Initialize','Recorded trajectory','Recorded trajectory']),
                   controls=np.stack([s.initial_ctrl]*3),control_names=np.array(s.control_names),
                   source_recording_time_s=np.array([np.nan,0.,.005]),
                   tip_target_pos=np.full((3,5,3),np.nan),bone_target_rot=np.full((3,15,3,3),np.nan),
                   config=json.dumps(dict(recording=dict(path=str(p/'recording.json')))))
            a=self.api('planning').recorded_only(a)
            result=self.api('simulation').run_episode(s,a,p/'sim',settle_s=0.,hold_s=0.)
            self.assertEqual(result['status'],'completed')

    def test_raw_fit_uses_notebook_thumb_and_wrist_acceptance(self):
        api=self.api('planning')
        action=dict(hand_valid=np.array([False,True]),tip_error_mm=np.array([[np.nan]*5,[5]*5]),
                    error_mm_deg=np.array([[np.nan,np.nan],[5,29.]]))
        api.validate_raw_fit(action)
        # Verify the real replay limits and a stricter configuration, including equality.
        live=importlib.import_module('replay_rm65_gaia_live_target')
        for wrist,thumb in ((live.MAX_WRIST_ERROR_DEG,live.MAX_THUMB_ERROR_MM),(30.,15.)):
            with self.subTest(wrist=wrist,thumb=thumb), patch.multiple(
                    live,MAX_WRIST_ERROR_DEG=wrist,MAX_THUMB_ERROR_MM=thumb):
                action['error_mm_deg'][1,1]=wrist
                action['tip_error_mm'][1,0]=thumb
                api.validate_raw_fit(action)
                action['error_mm_deg'][1,1]=wrist+1.
                with self.assertRaisesRegex(ValueError,'手腕'):
                    api.validate_raw_fit(action)
                action['error_mm_deg'][1,1]=wrist-1.
                action['tip_error_mm'][1,0]=thumb+1.
                with self.assertRaisesRegex(ValueError,'拇指'):
                    api.validate_raw_fit(action)

    def test_success_requires_continuous_opposing_grip_without_other_support(self):
        api=self.api('simulation')
        log=dict(time_s=np.array([0.,.5,1.,1.5,2.]), clearance_m=np.array([0,.03,.03,.03,.03]),
                 table_contact=np.array([True,False,False,False,False]),
                 other_support=np.zeros(5,dtype=bool),finger_force_n=np.ones((5,5)),
                 opposing_contact=np.ones(5,dtype=bool),
                 penetration_m=np.zeros(5))
        result=api.evaluate_lift(log)
        self.assertTrue(result['reliable_success'])
        self.assertAlmostEqual(result['pinch_lift_longest_s'],1.5)
        for field,value in [('table_contact',np.ones(5,dtype=bool)),
                            ('other_support',np.ones(5,dtype=bool)),
                            ('opposing_contact',np.zeros(5,dtype=bool)),
                            ('finger_force_n',np.tile([1,0,0,0,0],(5,1))),
                            ('penetration_m',np.full(5,.003)),
                            ('clearance_m',np.array([0,0,.03,0,0]))]:
            with self.subTest(field=field):
                altered=dict(log,**{field:value})
                self.assertFalse(api.evaluate_lift(altered)['reliable_success'])

    def test_dynamics_uses_actuators_and_never_repositions_cube_after_initialization(self):
        from unittest.mock import patch
        from modules.sim_teleop.scene import build_scene
        scene=build_scene(mass=.1)
        pose=np.eye(4);pose[:3,3]=[.5,.5,1.]
        scene.reset(pose)
        goal=scene.initial_ctrl.copy()
        goal[7]+=.1
        action=dict(time_s=np.array([0.,.1,.2]),controls=np.stack([scene.initial_ctrl,goal,goal]),
                    control_names=np.array(scene.control_names),stage=np.array(['Recorded trajectory']*3),
                    source_recording_time_s=np.array([0.,.1,.2]),initial_cube_pose=pose)
        with TemporaryDirectory() as folder:
            with patch.object(scene,'set_cube_pose',side_effect=AssertionError('Cube teleported')):
                result=self.api('simulation').run_episode(scene,action,Path(folder)/'sim',
                                                        settle_s=0.,hold_s=.01)
            self.assertFalse(result['reliable_success'])
            with np.load(Path(folder)/'sim/states.npz',allow_pickle=False) as z:
                self.assertGreater(np.max(abs(z['controls']-z['actual_controls'])),1e-5)
                self.assertGreater(np.max(abs(z['qpos'][:,scene.control_qpos]-z['qpos'][0,scene.control_qpos])),1e-5)
            self.assertAlmostEqual(scene.data.body('cube').xpos[2],1.,delta=.002)

    def test_first_step_physics_reset_still_saves_a_failure_summary(self):
        from unittest.mock import patch
        from modules.sim_teleop.scene import build_scene
        scene=build_scene(mass=.1)
        action=dict(time_s=np.array([0.,.1]),controls=np.stack([scene.initial_ctrl]*2),
                    control_names=np.array(scene.control_names),stage=np.array(['Recorded trajectory']*2),
                    source_recording_time_s=np.array([0.,.1]))
        with TemporaryDirectory() as folder:
            # Simulate the MuJoCo automatic-reset boundary, not an arbitrary exception.
            with patch.object(scene,'step',side_effect=lambda _:setattr(scene.data,'time',0.)):
                result=self.api('simulation').run_episode(scene,action,Path(folder)/'sim',settle_s=0.,hold_s=0.)
            saved=json.loads((Path(folder)/'sim/summary.json').read_text())
            self.assertEqual(saved['status'],'invalid_physics')
            self.assertFalse(result['reliable_success'])

    def test_requested_wrist_targets_use_source_clock_and_palm_alignment(self):
        api=self.api('planning')
        r=np.stack([np.eye(3),Rotation.from_euler('z',90,degrees=True).as_matrix()])
        actual=api.interpolate_wrist_targets(np.array([0.,1.]),r,
                    np.array([np.nan,0.,.5,1.]))
        self.assertTrue(np.isnan(actual[0]).all())
        np.testing.assert_allclose(actual[2],Rotation.from_euler('z',45,degrees=True).as_matrix(),atol=1e-12)

    def test_viewer_pacing_does_not_change_physics_clock(self):
        try:
            api=importlib.import_module('modules.offline_grasp.live_view')
        except ModuleNotFoundError:self.fail('尚未实现实时观察窗口')
        clock=api.ViewClock(speed=1.)
        self.assertAlmostEqual(clock.wait_time(.1,.02),.08)
        clock.set_speed(2.,sim_time=.1,wall_time=.02)
        self.assertAlmostEqual(clock.wait_time(.2,.04),.03)
        clock.pause(sim_time=.2)
        self.assertTrue(clock.paused)
        clock.resume(sim_time=.2,wall_time=10.)
        self.assertAlmostEqual(clock.wait_time(.3,10.01),.04)
        with self.assertRaises(ValueError):clock.set_speed(0.,sim_time=.3,wall_time=10.)

    def test_window_ui_cannot_change_the_authoritative_physics(self):
        from unittest.mock import patch
        from contextlib import nullcontext
        from types import SimpleNamespace
        from queue import SimpleQueue
        import mujoco
        from modules.sim_teleop.scene import build_scene
        api=importlib.import_module('modules.offline_grasp.live_view')
        scene=build_scene()
        before=scene.data.qpos.copy()
        class Window:
            def __init__(self,model,data):
                self.model,self.data=model,data
                self.cam=mujoco.MjvCamera();self.opt=mujoco.MjvOption();self.perturb=mujoco.MjvPerturb()
            def lock(self):return nullcontext()
            def is_running(self):return True
            def set_texts(self,*_):pass
            def close(self):pass
            def sync(self):
                # Native viewer may apply UI edits during sync.
                self.data.qpos[:]=99.
                self.data.xfrc_applied[:]=5.
                self.model.opt.timestep=.1
        def launch(model,data,**kwargs):return Window(model,data)
        with patch('mujoco.viewer.launch_passive',side_effect=launch):
            with api.live_observer(scene) as observer:
                self.assertTrue(observer(scene,0.))
        np.testing.assert_array_equal(scene.data.qpos,before)
        np.testing.assert_array_equal(scene.data.xfrc_applied,0.)
        self.assertAlmostEqual(scene.model.opt.timestep,.001)

    def test_view_callback_can_stop_an_episode_and_save_partial_result(self):
        from modules.sim_teleop.scene import build_scene
        scene=build_scene()
        action=dict(time_s=np.array([0.,.1]),controls=np.stack([scene.initial_ctrl]*2),
                    control_names=np.array(scene.control_names),stage=np.array(['Recorded trajectory']*2),
                    source_recording_time_s=np.array([0.,.1]))
        calls=[]
        def tick(scene,stamp):
            calls.append(stamp)
            return stamp<.02
        with TemporaryDirectory() as folder:
            result=self.api('simulation').run_episode(scene,action,Path(folder)/'sim',
                    settle_s=0.,hold_s=0.,view_tick=tick)
            self.assertEqual(result['status'],'cancelled')
            self.assertFalse(result['reliable_success'])
            self.assertAlmostEqual(scene.data.time,.02)

    def test_table_contact_reports_the_finger_that_hits_the_surface(self):
        import mujoco
        from modules.sim_teleop.scene import build_scene
        s=build_scene()
        finger=s.model.body('right_little_link_4').id
        target=s.data.body('right_little_link_4').xpos.copy()
        # Prevent neighboring deep contacts from unloading the chosen finger.
        other=(s.model.geom_contype==1)&(s.model.geom_bodyid!=finger)
        s.model.geom_contype[other]=0
        s.model.geom_conaffinity[other]=0
        identity=s.model.body('worktable_frame').mocapid[0]
        s.data.mocap_pos[identity]=target-[0,0,.025]
        mujoco.mj_forward(s.model,s.data)
        metrics=self.api('simulation').robot_table_metrics(s)
        self.assertGreater(metrics['robot_table_force_n'][4],0.)
        self.assertTrue(any(c['body']=='right_little_link_4' for c in metrics['contacts']))

    def test_cube_contact_classification_uses_geom_ownership(self):
        import mujoco
        from modules.sim_teleop.scene import build_scene
        s=build_scene(mass=.1)
        pose=np.eye(4);pose[:3,3]=[.5,.5,1.]
        s.reset(pose);s.step(s.initial_ctrl,steps=300)
        contact=self.api('simulation').contact_metrics(s)
        self.assertTrue(contact['table_contact'])
        np.testing.assert_array_equal(contact['finger_force_n'],[0]*5)
        self.assertFalse(contact['other_support'])
        site=s.model.site('index_pad');body=s.data.body('right_index_link_4')
        # Isolate index contact: neighboring finger contacts can unload it.
        other=(s.model.geom_contype==1)&(s.model.geom_bodyid!=body.id)
        s.model.geom_contype[other]=0
        s.model.geom_conaffinity[other]=0
        rotation=body.xmat.reshape(3,3)
        pose[:3,:3]=rotation
        pose[:3,3]=body.xpos+rotation@(site.pos+[site.size[0]+.025-.004,0,0])
        s.set_cube_pose(pose);mujoco.mj_forward(s.model,s.data)
        contact=self.api('simulation').contact_metrics(s)
        self.assertGreater(contact['finger_force_n'][1],0.)

    def test_box_surface_query_outside_and_inside(self):
        from modules.offline_grasp.tactile_surface import BoxSurfaceQuery
        pose=np.eye(4);pose[:3,3]=[0.2,-0.2,0.18]
        surface=BoxSurfaceQuery(pose,[0.025,0.025,0.025])
        hit_out=surface.query([0.21,-0.16,0.185],0)
        np.testing.assert_allclose(hit_out.point,[0.21,-0.175,0.185],atol=1e-9)
        np.testing.assert_allclose(hit_out.normal_out,[0.,1.,0.],atol=1e-9)
        self.assertAlmostEqual(hit_out.signed_distance,0.015,places=9)
        hit_in=surface.query([0.2,-0.22,0.18],0)
        np.testing.assert_allclose(hit_in.point,[0.2,-0.225,0.18],atol=1e-9)
        np.testing.assert_allclose(hit_in.normal_out,[0.,-1.,0.],atol=1e-9)
        self.assertAlmostEqual(hit_in.signed_distance,-0.005,places=9)

    def test_tactile_extraction_handles_preload_and_relaxation_drops(self):
        from modules.offline_grasp.tactile_surface import extract_tactile_activation
        with TemporaryDirectory() as tmp:
            glove=Path(tmp)/'glove_raw.jsonl'
            rows=[]
            base=np.zeros((5,9))
            base[0,7]=600.0;base[1,7]=800.0
            for k in range(60):
                t_ns=k*100_000_000  # 0.0..5.9 s
                adc=base.copy()
                if k>=40:
                    # Simulate wrinkle relaxation drop (-250) + contact spike (+600) on 2 taxels
                    adc[0,7]-=250.0;adc[0,1]+=600.0;adc[0,2]+=580.0
                    adc[1,7]-=300.0;adc[1,4]+=620.0;adc[1,5]+=560.0
                rows.append(json.dumps({'received_monotonic_ns':t_ns,'data':{'adc':adc.ravel().tolist()}}))
            glove.write_text('\n'.join(rows)+'\n')
            target_ns=np.arange(0,60)*100_000_000
            out=extract_tactile_activation(glove,target_ns,baseline_s=2.0,top_k=2,on_adc=100.0,off_adc=50.0,smooth_s=0.0)
            self.assertFalse(np.any(out['active_gate'][:35]))
            self.assertTrue(np.all(out['active_gate'][41:,:2]))
            self.assertFalse(np.any(out['active_gate'][:,2:]))
            self.assertGreater(out['activation'][-1,0],0.95)
            self.assertGreater(out['activation'][-1,1],0.95)
            self.assertEqual(float(out['activation'][:,2:].max()),0.0)

    def test_pd_force_joint_offset_pushes_along_inward_normal(self):
        import sys
        from modules.offline_grasp.tactile_surface import pd_force_joint_offset
        from modules.sim_teleop.scene import build_scene, TIP_OFFSETS, FINGERS
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from rm65_gaia_skeleton_solver import ArmHandKinematics
        s=build_scene(mass=.1)
        manifest=dict(control_names=s.control_names[6:],tip_offsets_m=TIP_OFFSETS)
        kin=ArmHandKinematics(s.model,manifest)
        q0=np.clip(s.initial_ctrl,*kin.bounds)
        pad_locals=np.array([TIP_OFFSETS[f] for f in FINGERS])
        p0,jac=kin.evaluate_point(q0,1,pad_locals[1],derivatives=True)
        # Pick an outward normal that has nonzero projection onto index finger Jacobian
        n_out=jac[:,10:13]@np.array([0.,1.,1.])
        n_out=n_out/np.linalg.norm(n_out)
        normals=np.tile(n_out,(5,1))
        dq,tau=pd_force_joint_offset(kin,q0,pad_locals,normals,[0.,3.,0.,0.,0.])
        p1,_=kin.evaluate_point(q0+dq,1,pad_locals[1],derivatives=False)
        # Displacing by dq must move the pad inward (opposite to n_out)
        self.assertLess(float(np.dot(p1-p0,n_out)),-0.001)
        self.assertLessEqual(float(np.max(np.abs(tau[6:]))),1.2*0.85+1e-9)

    def test_raw_fit_allows_masked_partial_finger_nan_while_enforcing_thumb_and_index(self):
        api=self.api('planning')
        fvalid=np.array([[True,True,True,True,True],[True,True,True,True,False]])
        action=dict(hand_valid=np.array([True,True]),
                    finger_valid=fvalid,
                    tip_error_mm=np.array([[5.,5.,5.,5.,5.],[5.,5.,5.,5.,np.nan]]),
                    error_mm_deg=np.array([[5.,20.],[5.,25.]]))
        api.validate_raw_fit(action)
        action['tip_error_mm'][1,1]=np.nan
        with self.assertRaises(ValueError):
            api.validate_raw_fit(action)

    def test_pad_align_jacobian_matches_finite_difference(self):
        import sys
        from modules.sim_teleop.scene import build_scene, TIP_OFFSETS
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from rm65_gaia_skeleton_solver import ArmHandKinematics
        s=build_scene(mass=.1)
        manifest=dict(control_names=s.control_names[6:],tip_offsets_m=TIP_OFFSETS)
        kin=ArmHandKinematics(s.model,manifest)
        q0=np.clip(s.initial_ctrl,*kin.bounds)
        k0=kin.evaluate(q0,derivatives=True)
        pad_y=k0['bones'][2::3,:,1]
        distal_ang_jac=k0['bone_jac'][2::3]
        align_jac=np.cross(-pad_y[:,None,:],distal_ang_jac.transpose(0,2,1)).transpose(0,2,1)
        eps=1e-6
        fd=np.zeros_like(align_jac)
        for j in range(len(q0)):
            dq=np.zeros_like(q0);dq[j]=eps
            yp=kin.evaluate(q0+dq)['bones'][2::3,:,1]
            ym=kin.evaluate(q0-dq)['bones'][2::3,:,1]
            fd[:,:,j]=(yp-ym)/(2*eps)
        np.testing.assert_allclose(align_jac,fd,atol=1e-5)


if __name__=='__main__':
    unittest.main()
