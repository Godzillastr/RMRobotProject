import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

spec=importlib.util.spec_from_file_location('interval_plot',os.environ.get('VALIDITY_SCRIPT_PATH', str(Path(__file__).resolve().parents[1] / 'scripts/plot_mocap_hand_validity.py')))
api=importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


class IntervalTests(unittest.TestCase):
    def test_selected_validity_keeps_original_origin_and_counts_only_selected_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'mocap_raw.jsonl'
            rows=[]
            for i in range(4):
                bone=dict(id=0,name='RightHand',x=1,y=2,z=3,qx=0,qy=0,qz=0,qw=1,confidence=1)
                rows.append(dict(received_monotonic_ns=1_000_000_000+i*100_000_000,
                    data=dict(custom_skeletons=[dict(name='RightHandSys1',type=1,bones=[bone])])))
            p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            t,w,h,reasons=api.evaluate(p,'RightHandSys1','mm','local',start=.15,end=.3)
            np.testing.assert_allclose(t,[.2,.3])
            self.assertEqual(w.tolist(),[True,True])
            self.assertEqual(sum(reasons.values()),2)

    def test_plot_range_is_exact_and_tactile_crop_preserves_offsets(self):
        tactile=dict(times=np.array([.1,.2,.3,.4]),means=np.ones((4,5)),source=Path('glove_raw.jsonl'))
        selected=api.select_tactile(tactile,.15,.35)
        np.testing.assert_allclose(selected['times'],[.2,.3])
        self.assertIsNone(api.select_tactile(tactile,.5,.8))
        with tempfile.TemporaryDirectory() as temp:
            def inspect():
                np.testing.assert_allclose(plt.gcf().axes[-1].get_xlim(),[.15,.35])
            with patch.object(plt,'show',inspect):
                api.plot(Path(temp)/'p.png','sample','RightHandSys1',np.array([.2,.3]),
                    np.array([True,True]),np.array([True,False]),True,
                    tactile=selected,start=.15,end=.35)


if __name__=='__main__': unittest.main()
