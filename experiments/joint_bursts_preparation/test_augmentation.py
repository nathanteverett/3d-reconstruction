import json
from pathlib import Path
import unittest
import numpy as np
from augment import training_batch, challenge_clip, event_masks
from evaluate_final import score

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'config.json').read_text())


def inputs(frames=27):
    rng = np.random.default_rng(8)
    x = rng.normal(0, .05, (frames, 13, 3)).astype(np.float32)
    x[:, [1, 2], 1] -= .4
    x[..., 2] = rng.uniform(.1, 1.2, (frames, 13))
    return x


class AugmentationTests(unittest.TestCase):
    def test_only_one_joint_xy_changes_over_contiguous_burst_and_labels_are_untouched(self):
        x = np.stack([inputs(), inputs()]); original = x.copy()
        y = np.full_like(x, 3.); valid = np.ones(x.shape[:3], bool)
        cfg = {**CFG['augmentation'], 'window_probability': 1.}
        (changed, yy, vv), events = training_batch((x,y,valid), [60,120], [3,7], 0, cfg)
        self.assertIs(yy,y); self.assertIs(vv,valid)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(changed[...,2], x[...,2])
        for i,e in enumerate(events):
            mask = np.any(changed[i,:,:,:2] != x[i,:,:,:2], axis=-1)
            expected = np.zeros_like(mask);expected[e['start']:e['stop'],e['joint']] = True
            np.testing.assert_array_equal(mask,expected)
            delta=changed[i,e['start']:e['stop'],e['joint'],:2]-x[i,e['start']:e['stop'],e['joint'],:2]
            np.testing.assert_allclose(delta,np.broadcast_to(e['delta_normalized'],delta.shape),atol=5e-8)
            self.assertLessEqual(abs(e['duration_seconds']-np.clip(e['duration_seconds'],.05,.15)),1/[60,120][i])

    def test_resume_batch_partition_and_unrelated_rng_calls_do_not_change_augmentation(self):
        x=np.stack([inputs()]*6);y=x.copy();valid=np.ones(x.shape[:3],bool)
        cfg=CFG['augmentation'];ids=np.arange(41,47);fps=[60]*6
        whole,_=training_batch((x,y,valid),fps,ids,2,cfg)
        np.random.seed(99);np.random.random(200)
        resumed,_=training_batch((x[3:],y[3:],valid[3:]),fps[3:],ids[3:],2,cfg)
        np.testing.assert_array_equal(whole[0][3:],resumed[0])
        changed,_=training_batch((x,y,valid),fps,ids,3,{**cfg,'window_probability':1})
        self.assertFalse(np.array_equal(whole[0],changed[0]))

    def test_probability_zero_is_exact_baseline(self):
        x=np.stack([inputs()]);y=x.copy();valid=np.ones(x.shape[:3],bool)
        batch,events=training_batch((x,y,valid),[60],[12],0,{**CFG['augmentation'],'window_probability':0})
        np.testing.assert_array_equal(batch[0],x);self.assertEqual(events,[None])

    def test_paired_challenge_has_identical_input_and_recovery_masks(self):
        x=inputs(150)
        first,e=challenge_clip(x,60,'data/valid_set/example',CFG['augmentation'],CFG['challenge'])
        second,f=challenge_clip(x,60,'data/valid_set/example',CFG['augmentation'],CFG['challenge'])
        np.testing.assert_array_equal(first,second);self.assertEqual(e,f)
        masks=event_masks(len(x),e,60,.2)
        self.assertEqual(int(masks['affected'].sum()),e['stop']-e['start'])
        self.assertFalse(np.any(masks['affected'] & masks['recovery']))
        np.testing.assert_array_equal(masks['unaffected'],~masks['affected'])

    def test_error_metrics_match_coordinate_rmse_and_exclude_invalid_targets(self):
        result=score(np.array([np.sqrt(3)*2,np.sqrt(3)*4,np.nan]))
        self.assertEqual(result['observations'],2)
        self.assertAlmostEqual(result['coordinate_rmse'],np.sqrt(10))
        self.assertEqual(score(np.array([np.nan]))['coordinate_rmse'],None)

    def test_duration_respects_native_fps_and_degenerate_scale_is_reported(self):
        cfg={**CFG['augmentation'],'window_probability':1.,'duration_seconds':[.1,.1]}
        x=np.stack([inputs(),inputs()]);y=x.copy();valid=np.ones(x.shape[:3],bool)
        _,events=training_batch((x,y,valid),[60,120],[3,4],0,cfg)
        self.assertEqual([e['stop']-e['start'] for e in events],[6,12])
        x[:,:,:,:2]=0
        changed,events=training_batch((x,y,valid),[60,120],[3,4],0,cfg)
        np.testing.assert_array_equal(changed[0],x)
        self.assertTrue(all(e['skipped_degenerate_torso'] for e in events))


if __name__=='__main__':unittest.main()
