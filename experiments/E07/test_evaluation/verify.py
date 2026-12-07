"""Training-only equivalence and resume check; no test inference."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import evaluate as test_eval
from epoch_evaluation import evaluate as reference_evaluate


def main():
    torch.set_num_threads(4)
    model,config,_=test_eval.frozen_model()
    records=test_eval.eligible_records(test_eval.read_manifest(
        test_eval.BASE/'cache/clip_manifest.json','train_set'),27)
    pilot=[]
    for r in records:
        if not any(old['action']==r['action'] for old in pilot):pilot.append(r)
        if len(pilot)==3:break
    cache=test_eval.ClipCache(test_eval.BASE/'cache/full_local',pilot,27,capacity=8)
    reference=reference_evaluate(model,cache,pilot,32,'mps',thresholds=config['diagnostic_thresholds'])
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        first=test_eval.evaluate_records(model,cache,pilot,config,folder,'training-only-verification')
        with patch.object(test_eval,'predict',side_effect=AssertionError('Resume must not run inference again')):
            resumed=test_eval.evaluate_records(model,cache,pilot,config,folder,'training-only-verification')
        assert first['resumed_clips']==0 and resumed['resumed_clips']==3
        for result in [first,resumed]:
            for key in ['coordinate_rmse_mm','mean_action_rmse_mm','mean_recording_group_rmse_mm']:
                np.testing.assert_allclose(result[key],reference[key],rtol=0,atol=1e-10)
            assert result['temporal']==reference['temporal']
            assert (result['frames'],result['windows'])==(reference['frames'],reference['windows'])
        sidecar=folder/'clip_0000.json'; saved=test_eval.read(sidecar);saved['output_sha256']='invalid';test_eval.save(sidecar,saved)
        try:
            test_eval.evaluate_records(model,cache,pilot,config,folder,'training-only-verification')
        except ValueError as error:assert 'identity or content changed' in str(error)
        else:raise AssertionError('Changed prediction cache was accepted')
    report={'passed':True,'training_clips':3,'test_inference':False,'metric_equivalence':True,
            'resume_without_new_inference':True,'corrupt_cache_rejected':True,
            'pilot_seconds':first['elapsed_evaluation_seconds'],'pilot_windows':first['windows'],
            'projected_test_inference_minutes':first['elapsed_evaluation_seconds']/first['windows']*249886/60,
            'source_sha256':{n:test_eval.sha(p) for n,p in test_eval.source_paths().items()}}
    test_eval.save(test_eval.HERE/'verification.json',report)
    print({k:v for k,v in report.items() if k!='source_sha256'})


if __name__=='__main__':main()
