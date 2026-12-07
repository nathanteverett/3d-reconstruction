"""Original-input validation, including temporal diagnostics at every epoch."""
from collections import defaultdict
import numpy as np
import torch
from training_ops import score_prediction, metrics_from_sums
from evaluate_final import predict
from diagnostics import Diagnostics


@torch.no_grad()
def evaluate(model, cache, records, batch_size, device, progress=None, thresholds=None):
    if device != 'mps' or thresholds is None: raise ValueError('Expected MPS and frozen train-derived thresholds')
    was_training=model.training
    sums=np.zeros(13);counts=np.zeros(13,dtype=np.int64)
    actions=defaultdict(lambda:[np.zeros(13),np.zeros(13,dtype=np.int64),0])
    groups=defaultdict(lambda:[np.zeros(13),np.zeros(13,dtype=np.int64)])
    diagnostics=Diagnostics(thresholds);frames=windows=0
    try:
        for index,r in enumerate(records):
            x,y,valid=cache.load(r['video'])
            pred=predict(model,x,batch_size)
            s,c=score_prediction(pred,y,valid);sums+=s;counts+=c
            actions[r['action']][0]+=s;actions[r['action']][1]+=c;actions[r['action']][2]+=len(x)
            groups[r['group']][0]+=s;groups[r['group']][1]+=c
            diagnostics.add(pred,x,y,valid,r['fps'])
            frames+=len(x);windows+=len(x)-cache.context+1
            if progress and ((index+1)%100==0 or index+1==len(records)):progress(index+1,len(records))
        result=metrics_from_sums(sums,counts)
        result.update(clips=len(records),frames=frames,windows=windows,
            per_action={k:{**metrics_from_sums(v[0],v[1]),'frames':v[2]} for k,v in sorted(actions.items())},
            mean_recording_group_rmse_mm=float(np.mean([metrics_from_sums(v[0],v[1])['coordinate_rmse_mm'] for v in groups.values()])),
            temporal=diagnostics.result())
        result['mean_action_rmse_mm']=float(np.mean([v['coordinate_rmse_mm'] for v in result['per_action'].values()]))
        return result
    finally:
        model.train(was_training)
