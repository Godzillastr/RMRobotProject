"""FZMotion rotations must retain frame, topology and observation semantics."""
from pathlib import Path
import importlib
import importlib.util
import json
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
NAMES = ('RightHand', *(f'Thumb{i}' for i in range(1,5)), *(f'Index{i}' for i in range(1,5)),
         *(f'Middle{i}' for i in range(1,5)), *(f'Ring{i}' for i in range(1,5)),
         'PinkyLittle', *(f'Pinky{i}' for i in range(1,5)))
PARENTS = (-1,0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19,20)


def skeleton():
    return dict(name='RightHandSys1', type=1, bones=[dict(id=i, name=name, parent_id=PARENTS[i],
        qx=0., qy=0., qz=0., qw=1., confidence=1.) for i,name in enumerate(NAMES)])


def rotate(bone, axis, angle):
    bone.update(zip(('qx','qy','qz','qw'), Rotation.from_euler(axis,angle,degrees=True).as_quat()))


class SkeletonTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('rm65_gaia_skeleton'),
                             '骨架旋转提取模块尚未实现')
        return importlib.import_module('rm65_gaia_skeleton')

    def test_local_rotations_compose_and_remove_wrist_pose(self):
        api=self.api(); s=skeleton()
        rotate(s['bones'][0],'x',90); rotate(s['bones'][5],'z',90); rotate(s['bones'][6],'y',90)
        r=api.wrist_bone_rotations(s,'local')
        np.testing.assert_allclose(r[3],[[0,-1,0],[1,0,0],[0,0,1]],atol=1e-12)
        np.testing.assert_allclose(r[4],[[0,-1,0],[0,0,1],[-1,0,0]],atol=1e-12)

    def test_world_and_local_inputs_produce_same_wrist_relative_frames(self):
        api=self.api(); local=skeleton(); rotate(local['bones'][0],'x',90)
        rotate(local['bones'][5],'z',30)
        world=skeleton(); rotations=[]
        for i,b in enumerate(local['bones']):
            q=Rotation.from_quat([b[k] for k in ('qx','qy','qz','qw')]).as_matrix()
            rotations.append(q if i==0 else rotations[PARENTS[i]]@q)
            world['bones'][i].update(zip(('qx','qy','qz','qw'),Rotation.from_matrix(rotations[i]).as_quat()))
        np.testing.assert_allclose(api.wrist_bone_rotations(local,'local'),
                                   api.wrist_bone_rotations(world,'world'),atol=1e-12)

    def test_all_zero_vendor_parents_are_restored_but_wrong_topology_is_rejected(self):
        api=self.api(); s=skeleton(); rotate(s['bones'][5],'z',90)
        expected=api.wrist_bone_rotations(s,'local')
        for b in s['bones']: b['parent_id']=0
        np.testing.assert_allclose(api.wrist_bone_rotations(s,'local'),expected)
        s['bones'][7]['parent_id']=2
        with self.assertRaisesRegex(ValueError,'层级'):
            api.wrist_bone_rotations(s,'local')
        s=skeleton(); s['bones'][0]['parent_id']=5
        with self.assertRaisesRegex(ValueError,'层级'):
            api.wrist_bone_rotations(s,'local')

    def test_bad_or_unobserved_rotations_are_rejected_even_with_verified_position(self):
        api=self.api()
        for change in [dict(qw=0.),dict(qw=float('nan')),dict(confidence=0.,marker_verified=True)]:
            s=skeleton(); s['bones'][20].update(change)
            with self.assertRaises(ValueError): api.wrist_bone_rotations(s,'local')
        with self.assertRaises(ValueError): api.wrist_bone_rotations(skeleton(),'unknown')

    def test_reader_matches_raw_rows_and_frame_numbers(self):
        api=self.api()
        with TemporaryDirectory() as d:
            path=Path(d)/'raw.jsonl'
            rows=[dict(data=dict(frame_number=20+i,custom_skeletons=[skeleton()])) for i in range(3)]
            path.write_text('\n'.join(json.dumps(r) for r in rows))
            result=api.read_bone_rotations(path,[0,2],[20,22],[{'space':'local'}]*2,'RightHandSys1')
            self.assertEqual(result.shape,(2,15,3,3))
            with self.assertRaisesRegex(ValueError,'帧号'):
                api.read_bone_rotations(path,[0,2],[20,23],[{'space':'local'}]*2,'RightHandSys1')

    def test_unobserved_structural_base_requires_a_constant_local_transform(self):
        api=self.api()
        with TemporaryDirectory() as d:
            path=Path(d)/'raw.jsonl'; rows=[]
            for i in range(3):
                s=skeleton(); s['bones'][17]['confidence']=0.
                rows.append(dict(data=dict(frame_number=i,custom_skeletons=[s])))
            def save(): path.write_text('\n'.join(json.dumps(r) for r in rows))
            save()
            self.assertEqual(api.read_bone_rotations(path,[0,1,2],[0,1,2],
                [{'space':'local'}]*3,'RightHandSys1').shape,(3,15,3,3))
            with self.assertRaises(ValueError):
                api.read_bone_rotations(path,[0,1,2],[0,1,2],[{'space':'world'}]*3,'RightHandSys1')
            rotate(rows[2]['data']['custom_skeletons'][0]['bones'][17],'x',30); save()
            with self.assertRaisesRegex(ValueError,'固定'):
                api.read_bone_rotations(path,[0,1,2],[0,1,2],[{'space':'local'}]*3,'RightHandSys1')


if __name__=='__main__': unittest.main()
