"""Real kinematics and time derivatives for skeleton-guided retargeting."""
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares, OptimizeResult

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


class SkeletonSolverTests(unittest.TestCase):
    def test_sequential_mode_finishes_without_building_a_global_spline(self):
        api=self.api(); model,manifest,kin,q=self.model()
        state=kin.evaluate(q); r=state['wrist_rotation']; p=state['wrist']
        points=np.zeros((3,21,3))
        points[:,[4,8,12,16,20]]=(state['tips']-p)@r
        bones=np.broadcast_to(r.T@state['bones'],(3,15,3,3)).copy()
        original=api.least_squares
        def local_only(fun,guess,*args,**kwargs):
            self.assertEqual(len(guess),22,'不应运行整段非线性优化')
            return original(fun,guess,*args,**kwargs)
        with patch.object(api,'least_squares',side_effect=local_only):
            result=api.solve_skeleton_replay(model,manifest,np.tile(q[6:],(3,1)),points,
                np.tile(p,(3,1)),np.tile(r,(3,1,1)),np.tile(r,(3,1,1)),
                np.array([0.,.02,.04]),bones,arm_seed=q[:6],
                settings=api.SolverSettings(trajectory_mode='sequential'))
        self.assertTrue(result['optimizer_success'])
        self.assertEqual(result['settings']['trajectory_mode'],'sequential')
        self.assertLess(np.max(result['tip_error_mm']),.01)
        np.testing.assert_allclose(result['qpos'][:,kin.followers],result['qpos'][:,kin.drivers])

    def test_sequential_mode_rejects_unconverged_local_frame(self):
        api=self.api();model,_,_,_=self.model()
        fixture=json.loads((ROOT/'tests/fixtures/skeleton_difficult_first_frame.json').read_text())
        def repeated(name):return np.repeat(np.asarray(fixture[name])[None],3,axis=0)
        bones=Rotation.from_quat(fixture['bone_quaternions']).as_matrix()
        with self.assertRaisesRegex(ValueError,'未收敛'):
            api.solve_skeleton_replay(model,fixture['manifest'],repeated('fingers'),
                repeated('human_points'),repeated('recorded_wrist'),repeated('recorded_rotation'),
                repeated('target_rotation'),np.array([0.,.05,.1]),np.repeat(bones[None],3,axis=0),
                arm_seed=np.array(fixture['arm_seed']),settings=api.SolverSettings(
                    trajectory_mode='sequential',max_nfev=1,initial_max_nfev=1,tracking_max_nfev=1))

    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('rm65_gaia_skeleton_solver'),
                             '骨骼与时间联合求解尚未实现')
        return importlib.import_module('rm65_gaia_skeleton_solver')

    def test_nonuniform_time_derivatives_match_quadratic_motion(self):
        api=self.api(); t=np.array([0.,.1,.25,.5,1.])
        v,a=api.trajectory_derivatives(t,(t*t)[:,None])
        np.testing.assert_allclose(v[:,0],[.1,.35,.75,1.5],atol=1e-12)
        np.testing.assert_allclose(a[:,0],2.,atol=1e-12)
        with self.assertRaises(ValueError): api.trajectory_derivatives([0.,0.],np.zeros((2,1)))

    def test_rotation_calibration_uses_correct_noncommuting_frames(self):
        api=self.api()
        source=Rotation.from_euler('xyz',[[23,17,-11],[8,-40,33]],degrees=True).as_matrix()
        alignment=Rotation.from_euler('xyz',[17,39,21],degrees=True).as_matrix()
        robot=Rotation.from_euler('xyz',[[12,22,37],[-23,40,16]],degrees=True).as_matrix()
        offset=api.calibrate_bone_offsets(source,alignment,robot)
        mapped=alignment.T@source@offset
        np.testing.assert_allclose(mapped,robot,atol=1e-12)

    def test_temporal_spline_preserves_endpoints_and_reproduces_linear_motion(self):
        api=self.api(); times=np.array([1.,1.02,1.14,1.3])
        basis,control_times=api.spline_basis(times,.1)
        np.testing.assert_allclose(basis@control_times,times,atol=1e-12)
        np.testing.assert_allclose(np.asarray(basis.sum(axis=1)).ravel(),1.,atol=1e-12)
        self.assertTrue(np.all(basis.data>=0))
        self.assertAlmostEqual((basis@np.arange(basis.shape[1]))[0],0.)
        self.assertAlmostEqual((basis@np.arange(basis.shape[1]))[-1],basis.shape[1]-1.)

    def test_rotation_error_has_correct_jacobian_near_half_turn(self):
        api=self.api(); target=np.eye(3)
        r=Rotation.from_euler('xyz',[20,170,12],degrees=True).as_matrix()
        axis=np.array([.3,.4,.5]); axis/=np.linalg.norm(axis)
        error,jac=api.rotation_error(r,target,axis[:,None])
        eps=1e-7
        shifted=Rotation.from_rotvec(eps*axis).as_matrix()@r
        expected=(Rotation.from_matrix(shifted).as_rotvec()-error)/eps
        np.testing.assert_allclose(jac[:,0],expected,atol=2e-6)
        self.assertAlmostEqual(np.linalg.norm(api.rotation_error(
            Rotation.from_euler('z',180,degrees=True).as_matrix(),target)[0]),np.pi)

    def test_batched_bone_rotation_jacobians_match_independent_perturbations(self):
        api=self.api()
        self.assertTrue(callable(getattr(api,'rotation_errors',None)))
        target=Rotation.from_euler('xyz',[[0,0,0],[12,23,34],[-13,7,19]],degrees=True).as_matrix()
        relative=Rotation.from_rotvec([[0,0,0],[.3,-.7,.1],[0,0,np.pi-.001]]).as_matrix()
        actual=target@relative
        angular=np.array([[[.2,-.1],[.1,.3],[-.3,.2]]]*3)
        error,jac=api.rotation_errors(actual,target,angular)
        np.testing.assert_allclose(error,Rotation.from_matrix(relative).as_rotvec(),atol=1e-12)
        eps=1e-7
        for i in range(3):
            for j in range(2):
                plus=Rotation.from_rotvec(eps*angular[i,:,j]).as_matrix()@actual[i]
                minus=Rotation.from_rotvec(-eps*angular[i,:,j]).as_matrix()@actual[i]
                numerical=(Rotation.from_matrix(target[i].T@plus).as_rotvec()
                           -Rotation.from_matrix(target[i].T@minus).as_rotvec())/(2*eps)
                np.testing.assert_allclose(jac[i,:,j],numerical,atol=2e-6)
        residual,_=api.rotation_errors(actual,target)
        np.testing.assert_allclose(residual,error,atol=1e-12)

    def test_bounded_spline_removes_only_roundoff_at_a_joint_limit(self):
        api=self.api()
        self.assertTrue(callable(getattr(api,'bounded_spline_samples',None)))
        # Nonnegative basis summation may round infinitesimally above unity.
        bounds=np.array([[0.],[1.5708]])
        controls=np.full((2,1),bounds[1,0])
        basis=np.array([[.6,.4000000000000002]])
        self.assertGreater((basis@controls)[0,0],bounds[1,0])
        actual=api.bounded_spline_samples(basis,controls,bounds)
        self.assertEqual(actual[0,0],bounds[1,0])
        with self.assertRaises(ValueError):
            api.bounded_spline_samples(np.array([[.6,.40001]]),controls,bounds)

    def model(self):
        import replay_rm65_gaia_demo as replay
        model=mujoco.MjModel.from_xml_path(str(replay.MODEL))
        controls=[f'right_{f}_joint_{j}' for f,n in [('thumb',4),('index',3),('middle',3),('ring',3),('little',3)] for j in range(1,n+1)]
        manifest=dict(control_names=controls,joint_names=controls,scale=1.,
            tip_offsets_m={f:[.05,0,0] for f in replay.FINGERS})
        kin=self.api().ArmHandKinematics(model,manifest)
        q=np.r_[replay.SEED,np.full(16,.2)]
        return model,manifest,kin,q

    def test_analytic_fk_jacobians_include_mimic_motion(self):
        _,_,kin,q=self.model(); out=kin.evaluate(q,derivatives=True)
        eps=1e-7
        for j in [0,3,6,12,15,21]:
            pert=q.copy(); pert[j]+=eps
            shifted=kin.evaluate(pert)
            np.testing.assert_allclose(out['tip_jac'][:,:,j],
                (shifted['tips']-out['tips'])/eps,atol=2e-6)
            numerical=(shifted['bones']-out['bones'])/eps
            analytic=np.stack([self.api().skew(axis)@r for axis,r in zip(out['bone_jac'][:,:,j],out['bones'])])
            np.testing.assert_allclose(analytic,numerical,atol=2e-6)
        for driver,follower in zip(kin.drivers,kin.followers):
            self.assertAlmostEqual(kin.data.qpos[driver],kin.data.qpos[follower])

    def test_identical_geometry_keeps_branch_despite_later_seed_changes(self):
        model,manifest,kin,q=self.model(); k=kin.evaluate(q)
        r=k['wrist_rotation']; p=k['wrist']; points=np.zeros((5,21,3))
        points[:,[4,8,12,16,20]]=(k['tips']-p)@r
        points[:,[3,7,11,15,19]]=(k['distal']-p)@r
        bones=np.broadcast_to(r.T@k['bones'],(5,15,3,3)).copy()
        fingers=np.tile(q[6:],(5,1)); fingers[1:,3]=[1.2,.01,1.3,.05]
        result=self.api().solve_skeleton_replay(model,manifest,fingers,points,
            np.tile(p,(5,1)),np.tile(r,(5,1,1)),np.tile(r,(5,1,1)),
            np.arange(5)*.02,bones,arm_seed=q[:6])
        actual=result['qpos'][:,kin.addresses]
        self.assertLess(np.max(np.abs(np.diff(actual,axis=0))),1e-4)
        self.assertLess(np.max(result['tip_error_mm']),.01)
        self.assertTrue(result['optimizer_success'])

    def test_difficult_first_frame_continues_without_accepting_an_unconverged_plan(self):
        api=self.api(); model,_,_,_=self.model()
        fixture=json.loads((ROOT/'tests/fixtures/skeleton_difficult_first_frame.json').read_text())
        def repeated(name): return np.repeat(np.asarray(fixture[name])[None],3,axis=0)
        bones=Rotation.from_quat(fixture['bone_quaternions']).as_matrix()
        try:
            result=api.solve_skeleton_replay(model,fixture['manifest'],repeated('fingers'),
                repeated('human_points'),repeated('recorded_wrist'),repeated('recorded_rotation'),
                repeated('target_rotation'),np.array([0.,.05,.1]),np.repeat(bones[None],3,axis=0),
                arm_seed=np.array(fixture['arm_seed']))
        except ValueError as error:
            self.fail(f'首帧达到常规预算后不应直接放弃可收敛的初始化：{error}')
        self.assertTrue(result['optimizer_success'])
        self.assertLess(np.max(result['tip_error_mm']),10.)

    def test_exhausted_final_optimization_budget_still_rejects_the_plan(self):
        api=self.api(); model,_,_,_=self.model()
        fixture=json.loads((ROOT/'tests/fixtures/skeleton_difficult_first_frame.json').read_text())
        def repeated(name):return np.repeat(np.asarray(fixture[name])[None],3,axis=0)
        bones=Rotation.from_quat(fixture['bone_quaternions']).as_matrix()
        with self.assertRaisesRegex(ValueError,'多帧优化未收敛'):
            api.solve_skeleton_replay(model,fixture['manifest'],repeated('fingers'),
                repeated('human_points'),repeated('recorded_wrist'),repeated('recorded_rotation'),
                repeated('target_rotation'),np.array([0.,.05,.1]),np.repeat(bones[None],3,axis=0),
                arm_seed=np.array(fixture['arm_seed']),settings=api.SolverSettings(
                    initial_max_nfev=1,max_nfev=1,initialization_mode='bounded_rescue'))
        for bad in (0,-1,1.5):
            with self.assertRaises(ValueError):api.SolverSettings(initial_max_nfev=bad)

    def test_reference_continuous_initialization_rejects_failed_warm_solve(self):
        api=self.api();model,_,_,_=self.model()
        fixture=json.loads((ROOT/'tests/fixtures/skeleton_difficult_first_frame.json').read_text())
        def repeated(name):return np.repeat(np.asarray(fixture[name])[None],3,axis=0)
        bones=Rotation.from_quat(fixture['bone_quaternions']).as_matrix()
        # The reference method never substitutes a different initialization
        # branch or treats a budget-exhausted local solve as converged.
        with self.assertRaisesRegex(ValueError,'连续初始化第 0 帧未收敛'):
            api.solve_skeleton_replay(model,fixture['manifest'],repeated('fingers'),
                repeated('human_points'),repeated('recorded_wrist'),repeated('recorded_rotation'),
                repeated('target_rotation'),np.array([0.,.05,.1]),np.repeat(bones[None],3,axis=0),
                arm_seed=np.array(fixture['arm_seed']),settings=api.SolverSettings(initial_max_nfev=1,max_nfev=1))

    def test_continuation_finishes_the_same_bounded_problem_without_resetting_the_prior(self):
        api=self.api()
        self.assertTrue(callable(getattr(api,'solve_frame_with_continuation',None)))
        initial=np.array([.12]);bounds=np.array([[0.],[1.]])
        def objective(q):return np.r_[(q[0]**2-.01)/.003,.5*(q[0]-.12)]
        def jacobian(q):return np.array([[2*q[0]/.003],[.5]])
        short=least_squares(objective,initial,jac=jacobian,bounds=bounds,max_nfev=2,ftol=1e-6)
        self.assertFalse(short.success)
        exhausted,used=api.solve_frame_with_continuation(objective,jacobian,initial,bounds,
                                                       max_nfev=2,total_budget=2,label='test')
        self.assertFalse(exhausted.success);self.assertEqual(used,2)
        solved,used=api.solve_frame_with_continuation(objective,jacobian,initial,bounds,
                                                    max_nfev=2,total_budget=10,label='test')
        self.assertTrue(solved.success);self.assertGreater(used,2);self.assertLessEqual(used,10)
        self.assertAlmostEqual(solved.x[0],.1,delta=2e-6)
        np.testing.assert_array_equal(initial,[.12])

    def test_budget_exhausted_feasible_warm_start_is_provisional_not_final_success(self):
        api=self.api()
        self.assertTrue(callable(getattr(api,'select_warm_start',None)),
                        '初值阶段仍错误地要求每帧优化终止成功')
        def objective(q):
            r=np.zeros(16);r[0]=(q[0]**2-.01)/.003
            return r
        previous=np.array([.12]);bounds=np.array([[0.],[1.]])
        candidate=least_squares(objective,previous,bounds=bounds,max_nfev=2)
        self.assertFalse(candidate.success)
        chosen,diagnostic=api.select_warm_start(candidate,previous,objective,bounds,
                                               thumb_sigma_m=.003,pinch_sigma_m=.006)
        np.testing.assert_allclose(chosen,candidate.x)
        self.assertFalse(diagnostic['converged'])
        self.assertTrue(diagnostic['budget_exhausted'])
        self.assertFalse(diagnostic['used_previous'])
        self.assertLess(diagnostic['cost_after'],diagnostic['cost_before'])

    def test_warm_start_never_accepts_nonfinite_or_out_of_bounds_candidates(self):
        api=self.api()
        self.assertTrue(callable(getattr(api,'select_warm_start',None)))
        def objective(q):return np.r_[(q[0]-.1)/.003,np.zeros(15)]
        for x,status in [(np.nan,0),(2.,0),(.1,-1)]:
            r=OptimizeResult(x=np.array([x]),fun=np.zeros(16),cost=0.,nfev=10,
                             status=status,success=False)
            with self.assertRaises(ValueError):
                api.select_warm_start(r,np.array([.1]),objective,np.array([[0.],[1.]]),
                                      thumb_sigma_m=.003,pinch_sigma_m=.006)

    def test_warm_start_keeps_previous_pose_when_candidate_sacrifices_geometry(self):
        api=self.api()
        self.assertTrue(callable(getattr(api,'select_warm_start',None)))
        # A cheaper bone term must not buy a 20 mm thumb displacement.
        previous=np.array([0.]);bad=np.array([.02])
        # Make the current-frame bone objective dominate the scalar cost.
        def objective(q):
            return np.r_[q[0]/.003,np.zeros(14),1000.*(q[0]-.02)]
        r=OptimizeResult(x=bad,fun=objective(bad),cost=.5*np.sum(objective(bad)**2),
                         status=0,success=False,nfev=100)
        chosen,diagnostic=api.select_warm_start(r,previous,objective,np.array([[-1.],[1.]]),
                                               thumb_sigma_m=.003,pinch_sigma_m=.006)
        np.testing.assert_allclose(chosen,previous)
        self.assertTrue(diagnostic['used_previous'])

    def test_periodic_joint_equivalent_preserves_fk_and_avoids_a_full_turn(self):
        api=self.api();_,_,kin,q=self.model()
        self.assertTrue(callable(getattr(api,'nearest_joint_equivalent',None)))
        previous=q.copy();previous[5]=.1;q[5]=5.9
        equivalent=api.nearest_joint_equivalent(q,previous,kin.bounds)
        self.assertAlmostEqual(equivalent[5],5.9-2*np.pi)
        original_fk=kin.evaluate(q); equivalent_fk=kin.evaluate(equivalent)
        np.testing.assert_allclose(original_fk['tips'],equivalent_fk['tips'],atol=1e-12)
        np.testing.assert_allclose(original_fk['bones'],equivalent_fk['bones'],atol=1e-12)
        np.testing.assert_allclose(api.nearest_joint_equivalent(np.array([5.9]),np.array([.1]),
                                   np.array([[0.],[2*np.pi]])),[5.9])

    def test_poor_geometry_triggers_bounded_rescue_even_when_local_solver_succeeds(self):
        api=self.api()
        self.assertTrue(callable(getattr(api,'refine_warm_start',None)))
        def objective(q):return np.r_[(q[0]**2-1)*.02/.003,np.zeros(14),q[0]]
        def jacobian(q):return np.r_[2*q[0]*.02/.003,np.zeros(14),1.][:,None]
        previous=np.array([0.]);bounds=np.array([[-2.],[2.]])
        bad=least_squares(objective,previous,jac=jacobian,bounds=bounds)
        self.assertTrue(bad.success)
        chosen,diagnostic=api.refine_warm_start(bad,previous,objective,jacobian,bounds,
            [np.array([1.])],settings=api.SolverSettings())
        self.assertGreater(chosen[0],.9)
        self.assertTrue(diagnostic['rescued'])
        self.assertLess(max(diagnostic['tip_error_mm']),1.)

    def test_pinch_metrics_detect_reversed_vectors_with_identical_gap(self):
        import replay_rm65_gaia_hardware as workflow
        xml='<mujoco><worldbody>'+''.join(
            f'<body name="right_{f}_link_4" pos="{i*.005} 0 0"/>'
            for i,f in enumerate(('thumb','index','middle','ring','little')))+ '</worldbody></mujoco>'
        model=mujoco.MjModel.from_xml_string(xml)
        target=np.array([[[.005,0,0],[0,0,0],[.010,0,0],[.015,0,0],[.020,0,0]]])
        manifest={'tip_offsets_m':{f:[0,0,0] for f in ('thumb','index','middle','ring','little')}}
        result=workflow.report_recorded_fit(model,manifest,np.zeros((1,0)),target)
        self.assertAlmostEqual(result['pinch_error_mm'][0,0],10.)
        self.assertAlmostEqual(result['pinch_gap_error_mm'][0,0],0.)

    def test_bone_rotation_resolves_axial_twist_invisible_to_fingertips(self):
        api=self.api(); fingers=('thumb','index','middle','ring','little')
        xml='<mujoco><compiler angle="radian"/><worldbody>'
        for i in range(1,7):
            xml+=f'<body name="arm{i}"><joint name="joint{i}" axis="0 0 1" range="-2 2"/>'
            xml+='<inertial pos="0 0 0" mass=".01" diaginertia=".001 .001 .001"/>'
        xml+='<body name="right_base_link">'
        controls=[]
        for f in fingers:
            for j in range(1,5):
                xml+=f'<body name="right_{f}_link_{j}"><joint name="right_{f}_joint_{j}" axis="1 0 0" range="-2 2"/>'
                xml+='<inertial pos="0 0 0" mass=".01" diaginertia=".001 .001 .001"/>'
                if f=='thumb' or j<4: controls.append(f'right_{f}_joint_{j}')
            xml+='</body>'*4
        xml+='</body>'*7+'</worldbody></mujoco>'
        model=mujoco.MjModel.from_xml_string(xml)
        manifest=dict(control_names=controls,joint_names=controls,scale=1.,tip_offsets_m={f:[.05,0,0] for f in fingers})
        kin=api.ArmHandKinematics(model,manifest); q=np.zeros(22); k=kin.evaluate(q)
        points=np.zeros((3,21,3)); points[:,[4,8,12,16,20]]=k['tips']
        bones=np.broadcast_to(k['bones'],(3,15,3,3)).copy()
        bones[1,2]=Rotation.from_euler('x',.1).as_matrix()
        bones[2,2]=Rotation.from_euler('x',.2).as_matrix()
        solved=api.solve_skeleton_replay(model,manifest,np.zeros((3,16)),points,
            np.zeros((3,3)),np.tile(np.eye(3),(3,1,1)),np.tile(np.eye(3),(3,1,1)),
            np.array([0.,.5,1.]),bones,arm_seed=np.zeros(6),
            settings=api.SolverSettings(velocity_weight=0.,acceleration_weight=0.))
        self.assertGreater(solved['qpos'][-1,kin.addresses[9]]-solved['qpos'][0,kin.addresses[9]],.08)
        self.assertLess(np.max(solved['tip_error_mm']),.001)


if __name__=='__main__': unittest.main()
