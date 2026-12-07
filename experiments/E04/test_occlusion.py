"""Check intervention fidelity, immutable labels, partition safety and replay."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from occlusion import make_event, cover, aggregate_pose, regions
from inputs import OcclusionCache, training_batch


class OcclusionTests(unittest.TestCase):
    def test_image_intervention_keeps_pixels_outside_box(self):
        image = np.arange(8*10*3, dtype=np.uint8).reshape(8,10,3)
        old = image.copy(); changed = cover(image, [2,1,5,6], [110]*3)
        np.testing.assert_array_equal(image, old)
        outside = np.ones((8,10), bool); outside[1:6,2:5] = False
        np.testing.assert_array_equal(changed[outside], image[outside])
        self.assertTrue((changed[1:6,2:5] == 110).all())

    def test_event_uses_valid_projected_joint_and_native_time(self):
        p = np.full((100,13,2), 50., dtype=np.float32)
        p[:,[1,2],1] = 30; p[:,[7,8],1] = 70
        valid = np.ones((100,13), bool); valid[:,2] = False
        settings = {'duration_seconds':[.2,.2], 'joints':[1,2], 'occluder_side_torso_lengths':.7}
        a = make_event(p, valid, (100,100), 60, 'train/one', settings, 7)
        b = make_event(p, valid, (100,100), 60, 'train/one', settings, 7)
        self.assertEqual(a,b); self.assertEqual(a['joint'],1)
        self.assertEqual(a['stop']-a['start'],12)
        masks = regions(100,a,60,.2)
        self.assertTrue(masks['covered'][a['start']:a['stop'],1].all())
        self.assertFalse((masks['covered'] & masks['uncovered']).any())

    def test_pose_mapping_preserves_actual_confidence(self):
        xy = np.arange(34, dtype=np.float32).reshape(1,17,2)
        scores = np.linspace(.1,1.3,17,dtype=np.float32)[None,:]
        result = aggregate_pose(xy,scores,(100,80))
        np.testing.assert_allclose(result[0,0,:2], 2*xy[0,[3,4]].mean(0)/100-[1,.8])
        np.testing.assert_array_equal(result[0,1:,2],scores[0,5:])
        self.assertEqual(result[0,0,2],min(scores[0,3:5]))
        self.assertGreater(result[0,-1,2],1)  # Raw score is not clamped or visibility.

    def test_mixing_changes_only_overlap_and_retains_targets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); video='data/train_set/example.mp4'; relative=Path(video).with_suffix('.npz')
            original=root/'original/clips'/relative; original.parent.mkdir(parents=True)
            original.write_bytes(b'original')
            path=root/'aug/occlusions'/relative; path.parent.mkdir(parents=True)
            np.savez_compressed(path,clean=np.ones((2,13,3),np.float32),occluded=np.full((2,13,3),9,np.float32))
            meta={'contract_sha256':'c','input_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),
                  'output_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'frames':8,'event':{'start':3,'stop':5}}
            path.with_suffix('.json').write_text(json.dumps(meta))
            (root/'aug/contract.json').write_text(json.dumps({'sha256':'c'}))
            occ=OcclusionCache(root/'aug',[{'video':video,'expected_frames_from_metadata':8}],root/'original')
            class Base:
                def batch(self,selections):
                    return np.zeros((len(selections),4,13,3),np.float32),np.full((len(selections),4,13,3),2,np.float32),np.ones((len(selections),4,13),bool)
            selections=[(video,1),(video,4)]
            batch,events=training_batch(Base(),occ,selections,[0,1],0,{'seed':2,'synthetic_window_probability':1})
            x,y,valid=batch
            self.assertEqual([e['frames'] for e in events],[2,1])
            self.assertTrue((x[0,:2]==0).all());self.assertTrue((x[0,2:]==9).all())
            self.assertTrue((x[1,0]==9).all());self.assertTrue((x[1,1:]==0).all())
            self.assertTrue((y==2).all());self.assertTrue(valid.all())
            with self.assertRaises(KeyError):occ.load('data/valid_set/example.mp4')
            settings={'seed':2,'synthetic_window_probability':.5}
            first,events1=training_batch(Base(),occ,selections,[0,1],3,settings)
            second,events2=training_batch(Base(),occ,selections,[0,1],3,settings)
            self.assertEqual(events1,events2);np.testing.assert_array_equal(first[0],second[0])


if __name__=='__main__':unittest.main()
