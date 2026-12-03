"""Geometry and rendered ID behavior, with no GUI or device required."""

from contextlib import redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

os.environ.setdefault('MPLCONFIGDIR', '/tmp/rmrobot-matplotlib-tests')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))


def pose(identity, parent=-1, x=0, confidence=1):
    return dict(id=identity, name=f'joint{identity}', parent_id=parent,
                x=x, y=0, z=0, qx=0, qy=0, qz=0, qw=1, confidence=confidence)


class LiveViewTests(unittest.TestCase):
    def setUp(self):
        path = SCRIPTS / 'view_mocap_live.py'
        self.assertTrue(path.is_file(), '缺少实时显示程序')
        spec = importlib.util.spec_from_file_location('live_view_under_test', path)
        self.api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.api)
        self.geometry = self.api.load_geometry(self.api.DEFAULT_HAND_DATA)

    def tearDown(self):
        plt.close('all')

    def test_world_markers_and_rigid_axes_keep_native_coordinates(self):
        frame = dict(frame_number=1, markers=[dict(id=106685, name='Marker106685', x=1, y=2, z=3)],
                     rigid_bodies=[dict(pose(0, x=100), name='Rigid1', is_tracked=True)],
                     custom_skeletons=[], skeletons=[])
        scene = self.api.build_scene(frame, self.geometry, 'world')
        self.assertEqual(scene['markers'][0]['id'], 106685)
        np.testing.assert_array_equal(scene['markers'][0]['position'], [1, 2, 3])
        np.testing.assert_allclose(scene['rigids'][0]['rotation'], np.eye(3))

    def test_local_hand_is_composed_through_parent_and_hidden_joint_is_excluded(self):
        hand = dict(id=5, type=1, name='Hand', bones=[pose(0, x=100),
                         pose(1, parent=0, x=20), pose(2, parent=1, x=10, confidence=0)])
        scene = self.api.build_scene(dict(markers=[], custom_skeletons=[hand]), self.geometry, 'local')
        vertices = scene['skeletons'][0]['points']
        np.testing.assert_array_equal(vertices, [[100, 0, 0], [120, 0, 0]])
        self.assertEqual(len(scene['skeletons'][0]['edges']), 1)

    def test_world_joints_are_not_treated_as_offsets_and_unknown_space_stays_hidden(self):
        hand = dict(id=5, type=1, name='Hand', bones=[pose(0, x=100), pose(1, parent=0, x=20)])
        frame = dict(markers=[], custom_skeletons=[hand])
        world = self.api.build_scene(frame, self.geometry, 'world')
        np.testing.assert_array_equal(world['skeletons'][0]['points'], [[100, 0, 0], [20, 0, 0]])
        unknown = self.api.build_scene(frame, self.geometry, 'unknown')
        self.assertEqual(unknown['skeletons'], [])
        self.assertTrue(unknown['warnings'])

    def test_untracked_rigid_is_not_drawn(self):
        frame = dict(rigid_bodies=[dict(pose(0), is_tracked=False)])
        self.assertEqual(self.api.build_scene(frame, self.geometry, 'world')['rigids'], [])

    def test_invalid_rigid_quaternion_does_not_hide_current_good_markers(self):
        frame = dict(markers=[dict(id=1, name='Marker1', x=1, y=2, z=3)],
                     rigid_bodies=[dict(pose(0), is_tracked=True, qw=float('nan'))])
        scene = self.api.build_scene(frame, self.geometry, 'world')
        self.assertEqual(len(scene['markers']), 1)
        self.assertEqual(scene['rigids'], [])
        self.assertTrue(scene['warnings'])

    def test_invalid_hand_quaternion_does_not_hide_other_assets(self):
        hand = dict(id=1, name='Hand', type=1,
                    bones=[dict(pose(0), qw=float('nan'))])
        frame = dict(markers=[dict(id=1, name='Marker1', x=1, y=2, z=3)],
                     custom_skeletons=[hand])
        scene = self.api.build_scene(frame, self.geometry, 'local')
        self.assertEqual(len(scene['markers']), 1)
        self.assertEqual(scene['skeletons'], [])
        self.assertTrue(scene['warnings'])

    def test_new_empty_frame_removes_previous_ids_and_pick_reports_real_coordinates(self):
        viewer = self.api.MocapView(plt, unit='mm')
        frame = dict(markers=[dict(id=77, name='Marker77', x=100, y=20, z=300)])
        scene = self.api.build_scene(frame, self.geometry, 'world')
        viewer.draw(scene, 'Frame 1')
        labels = [t.get_text() for t in viewer.top.texts]
        self.assertIn('77', labels)
        output = io.StringIO()
        with redirect_stdout(output):
            viewer.select_marker(0)
        self.assertIn('77', output.getvalue())
        self.assertIn('100', output.getvalue())
        self.assertIn('300', viewer.details.get_text())
        viewer.draw(self.api.build_scene({}, self.geometry, 'world'), 'Frame 2')
        self.assertNotIn('77', [t.get_text() for t in viewer.top.texts])

    def test_keys_do_not_duplicate_status_and_selected_coordinates_refresh(self):
        viewer = self.api.MocapView(plt, unit='mm')
        marker = dict(id=77, name='Marker77', x=100, y=20, z=300)
        viewer.draw(self.api.build_scene(dict(markers=[marker]), self.geometry, 'world'), 'Frame 1')
        with redirect_stdout(io.StringIO()):
            viewer.select_marker(0)
        for key in ('i', 'i', 'r'):
            viewer.on_key(SimpleNamespace(key=key))
        self.assertEqual(viewer.status.get_text().count('markers'), 1)

    def test_selected_point_details_follow_current_frame(self):
        viewer = self.api.MocapView(plt, unit='mm')
        marker = dict(id=77, name='Marker77', x=100, y=20, z=300)
        viewer.draw(self.api.build_scene(dict(markers=[marker]), self.geometry, 'world'), 'Frame 1')
        with redirect_stdout(io.StringIO()):
            viewer.select_marker(0)
        viewer.draw(self.api.build_scene(dict(markers=[dict(marker, x=120)]), self.geometry, 'world'), 'Frame 2')
        self.assertIn('120.000', viewer.details.get_text())

    def test_skeleton_warnings_do_not_replace_picked_marker_details(self):
        viewer = self.api.MocapView(plt, unit='mm')
        frame = dict(markers=[dict(id=77, name='Marker77', x=100, y=20, z=300)],
                     custom_skeletons=[dict(id=1, name='Hand', type=1, bones=[pose(0)])])
        scene = self.api.build_scene(frame, self.geometry, 'unknown')
        viewer.draw(scene, 'Frame 1')
        with redirect_stdout(io.StringIO()):
            viewer.select_marker(0)
        viewer.draw(scene, 'Frame 2')
        self.assertIn('XYZ', viewer.details.get_text())
        self.assertTrue(viewer.notice.get_text())
        viewer.draw(self.api.build_scene({}, self.geometry, 'unknown'), 'Frame 3')
        self.assertEqual(viewer.notice.get_text(), '')


if __name__ == '__main__':
    unittest.main()
