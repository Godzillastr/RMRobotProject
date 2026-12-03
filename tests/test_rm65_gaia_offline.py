"""Planning an existing scene must never open devices or silently change sources."""
import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


class OfflineTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('replan_rm65_gaia_offline'),
                             '离线重规划入口尚未实现')
        return importlib.import_module('replan_rm65_gaia_offline')

    def test_overwrite_is_rejected_before_loading_scene(self):
        api=self.api()
        with TemporaryDirectory() as d:
            existing=Path(d)/'plan.npz'; existing.write_bytes(b'keep')
            with patch.object(api.workflow,'load_plan') as load:
                with self.assertRaises(FileExistsError): api.replan(existing,existing)
                load.assert_not_called()
            self.assertEqual(existing.read_bytes(),b'keep')

    def test_changed_recording_provenance_is_rejected_before_solve_or_devices(self):
        api=self.api(); config={'recording':dict(path='/tmp/recording.json',start_s=1.,end_s=2.,source_sha256='old')}
        fake=argparse.Namespace(provenance=lambda:dict(config['recording'],source_sha256='new'))
        with patch.object(api.workflow,'load_plan',return_value=(None,{},config)), \
             patch.object(api,'load_recording',return_value=fake), \
             patch.object(api.workflow,'build_action') as solve, \
             patch.object(api.workflow,'connect_arm') as arm, \
             patch.object(api.workflow,'connect_hand') as hand:
            with self.assertRaisesRegex(ValueError,'来源'):
                api.replan(Path('/tmp/old.npz'),Path('/tmp/unwritten_skeleton_result.npz'))
            solve.assert_not_called(); arm.assert_not_called(); hand.assert_not_called()

    def test_planner_defaults_to_skeleton_and_can_select_legacy(self):
        import replay_rm65_gaia_hardware as workflow
        parser=argparse.ArgumentParser(); workflow.add_plan_options(parser,standalone=True)
        self.assertEqual(getattr(parser.parse_args([]),'retarget_method',None),'skeleton')
        self.assertEqual(parser.parse_args(['--retarget-method','legacy']).retarget_method,'legacy')
        self.assertEqual(getattr(parser.parse_args([]),'skeleton_initialization',None),'continuous')
        self.assertEqual(parser.parse_args(['--skeleton-initialization','bounded_rescue']).skeleton_initialization,
                         'bounded_rescue')

    def test_plan_applies_spline_interval_and_rejects_invalid_values_before_devices(self):
        import replay_rm65_gaia_hardware as w
        parser=argparse.ArgumentParser();w.add_plan_options(parser,standalone=True)
        args=parser.parse_args([]);args.skeleton_knot_interval=.1;args.skeleton_lsmr_tol=1e-4
        class StopBeforeDevices(Exception):pass
        with patch.object(w,'arm_settings',side_effect=StopBeforeDevices):
            with self.assertRaises(StopBeforeDevices):w.plan(args)
        self.assertEqual(args.skeleton_solver_settings['knot_interval_s'],.1)
        self.assertEqual(args.skeleton_solver_settings.get('lsmr_tol'),1e-4)
        args.skeleton_knot_interval=0.
        with patch.object(w,'arm_settings',side_effect=StopBeforeDevices):
            with self.assertRaisesRegex(ValueError,'knot_interval_s'):w.plan(args)
        args.skeleton_knot_interval=.1;args.skeleton_lsmr_tol=0.
        with patch.object(w,'arm_settings',side_effect=StopBeforeDevices):
            with self.assertRaisesRegex(ValueError,'lsmr_tol'):w.plan(args)

    def test_failed_solver_saves_scene_for_offline_reproduction_without_a_plan(self):
        import replay_rm65_gaia_hardware as w
        self.assertTrue(callable(getattr(w,'build_action_with_diagnostics',None)),
                        '规划失败时尚未保存输入快照')
        model=w.load_model(); initial=model.qpos0.copy(); target=np.eye(4); target[0,3]=.2
        with TemporaryDirectory() as d:
            output=Path(d)/'failed.npz'; args=argparse.Namespace(file=output)
            with patch.object(w,'build_action',side_effect=ValueError('first frame budget exhausted')):
                with self.assertRaisesRegex(ValueError,'planning_failure.json'):
                    w.build_action_with_diagnostics(model,target,initial,args,
                        {'retarget_method':'skeleton','model_sha256':w.file_digest(w.replay.MODEL)},
                        np.eye(4),np.zeros((16,2)))
            self.assertFalse(output.exists())
            snapshot=output.with_suffix('.planning_failure.json')
            payload=json.loads(snapshot.read_text())
            self.assertEqual(payload['schema'],'rm65_gaia_planning_failure_v1')
            np.testing.assert_allclose(payload['target'],target)
            np.testing.assert_allclose(payload['initial_qpos'],initial)
            loaded_model,scene,config=w.load_planning_failure(snapshot)
            np.testing.assert_allclose(scene['qpos'][0],initial)
            np.testing.assert_allclose(scene['target'],target)
            self.assertEqual(loaded_model.nq,model.nq)
            with self.assertRaisesRegex(ValueError,'录制清单'):
                self.api().replan(snapshot,Path(d)/'recovered.npz')
            payload['target'][0][0]=2.;snapshot.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):w.load_planning_failure(snapshot)

    def test_failed_retiming_validation_also_preserves_the_captured_scene(self):
        import replay_rm65_gaia_hardware as w
        self.assertTrue(callable(getattr(w,'retime_action_with_diagnostics',None)))
        model=w.load_model();initial=model.qpos0.copy();target=np.eye(4)
        with TemporaryDirectory() as d:
            output=Path(d)/'failed.npz';args=argparse.Namespace(file=output)
            with patch.object(w,'retime_action',side_effect=ValueError('逐指位置误差 18.5 mm')):
                with self.assertRaisesRegex(ValueError,'planning_failure.json'):
                    w.retime_action_with_diagnostics(model,{},
                        {'retarget_method':'skeleton','model_sha256':w.file_digest(w.replay.MODEL)},
                        {},np.zeros((16,2)),target=target,calibration=np.eye(4),initial_qpos=initial,args=args)
            self.assertFalse(output.exists())
            payload=json.loads(output.with_suffix('.planning_failure.json').read_text())
            self.assertIn('18.5 mm',payload['error'])
            np.testing.assert_allclose(payload['target'],target)
            np.testing.assert_allclose(payload['initial_qpos'],initial)

    def test_retimed_targets_follow_the_saved_source_clock(self):
        import replay_rm65_gaia_hardware as w
        from rm65_gaia_skeleton_solver import ArmHandKinematics
        from scipy.interpolate import PchipInterpolator
        model=w.load_model()
        controls=[f'right_{f}_joint_{j}' for f,n in [('thumb',4),('index',3),('middle',3),('ring',3),('little',3)] for j in range(1,n+1)]
        manifest=dict(control_names=controls,joint_names=controls,scale=1.,tip_offsets_m={f:[.05,0,0] for f in w.replay.FINGERS})
        kin=ArmHandKinematics(model,manifest); q=np.r_[w.replay.SEED,np.full(16,.2)]; k=kin.evaluate(q)
        pose=kin.data.qpos.copy(); source=np.array([0.,.1,1.])
        target=np.tile(k['tips'],(3,1,1)); target[:,:,0]+=source[:,None]**2*.001
        times=np.r_[[0.,.01,.02],.03+source]
        action=dict(time_s=times,qpos=np.tile(pose,(6,1)),
            stage=np.array(['Initialize']*3+[w.RECORDED_STAGE]*3),
            hand_valid=np.array([False]*3+[True]*3),
            object_pos=np.zeros((6,3)),object_rot=np.tile(np.eye(3),(6,1,1)),marker_pos=np.zeros((6,3,3)),
            tip_target_pos=np.concatenate((np.full((3,5,3),np.nan),target)),
            reference_hand_pos=np.zeros((6,21,3)),
            bone_target_rot=np.tile(k['bones'],(6,1,1,1)),bone_offsets=np.tile(np.eye(3),(15,1,1)),
            bone_calibration_source_index=np.array(0),recording_start_s=np.array(37.),
            skeleton_solver_settings=np.array('{}'),joint_names=np.array([model.joint(i).name for i in range(model.njnt)]))
        limits=model.jnt_range[[model.joint(n).id for n in controls]]
        def retime(*args):
            t=np.arange(201)*.005
            return t,np.tile(pose,(len(t),1)),np.array([0.,.4,1.])
        with patch.object(w,'retime_recorded',side_effect=retime):
            planned,_=w.retime_action(model,action,{'retarget_method':'skeleton'},manifest,limits,
                                     target=np.eye(4),calibration=np.eye(4))
        mask=planned['stage']==w.RECORDED_STAGE
        expected=PchipInterpolator(source,target)(planned['source_recording_time_s'][mask]-37.)
        np.testing.assert_allclose(planned['tip_target_pos'][mask],expected,atol=1e-12)
        # Clock metadata must use the requested recording length, rather than
        # rounded/bracketing samples; an overlong result cannot be saved.
        with patch.object(w,'retime_recorded',side_effect=retime):
            with self.assertRaisesRegex(ValueError,'录制段'):
                w.retime_action(model,action,dict(retarget_method='skeleton',max_recorded_slowdown=4.,
                    recording=dict(start_s=0.,end_s=.2)),manifest,limits,
                    target=np.eye(4),calibration=np.eye(4))


if __name__=='__main__':unittest.main()
