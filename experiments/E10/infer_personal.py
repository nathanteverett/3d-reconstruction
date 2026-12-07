"""Frozen E02 inference on IMG_6066; raw scores and consistency are not accuracy."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'cache/personal_IMG_6066'
SOURCE=ROOT/'IMG_6066.MOV'
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'experiments/E01'))

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor,RTDetrForObjectDetection,VitPoseForPoseEstimation
from prepare import choose_box
from preprocess_parallel import preprocess
from reconstruction.model import Reconstructor


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def extract(pins,source_hash):
    cache=OUT/'frontend.npz'
    if cache.exists():
        old=read(OUT/'frontend_manifest.json')
        if old['source_sha256']!=source_hash or old['frontend']!=pins or sha(cache)!=old['cache_sha256']:
            raise ValueError('Existing personal cache identity mismatch')
        print('Reusing verified frozen 2D detections.',flush=True)
        return old
    models={}
    for key,cls in [('person_model',RTDetrForObjectDetection),('pose_model',VitPoseForPoseEstimation)]:
        options={'revision':pins[key]['revision'],'local_files_only':True}
        models[key]=(AutoImageProcessor.from_pretrained(pins[key]['name'],use_fast=False,**options),
                     cls.from_pretrained(pins[key]['name'],**options).eval().requires_grad_(False).to('mps'))
    dp,detector=models['person_model'];pp,pose=models['pose_model']
    cap=cv2.VideoCapture(str(SOURCE))
    fps=float(cap.get(cv2.CAP_PROP_FPS));expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orientation=cap.get(cv2.CAP_PROP_ORIENTATION_META)
    xy=[];scores=[];boxes=[];people=[];person_score=[];timestamps=[]
    previous=None;began=time.perf_counter();size=None
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,torch.inference_mode():
        while True:
            images=[]
            for _ in range(8):
                ok,bgr=cap.read()
                if not ok:break
                h,w=bgr.shape[:2]
                if size is None:size=(w,h)
                if size!=(w,h):raise ValueError('Decoded dimensions changed')
                images.append(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
                timestamps.append(float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000)
            if not images:break
            batch=preprocess(dp,images,pool).to('mps')
            detected=dp.post_process_object_detection(detector(**batch),target_sizes=[(h,w)]*len(images),threshold=.3)
            selected_images=[];crops=[];indices=[]
            for image,found in zip(images,detected):
                mask=found['labels']==0
                candidates=found['boxes'][mask].cpu().numpy()
                candidate_scores=found['scores'][mask].cpu().numpy()
                index=len(xy);people.append(len(candidates))
                xy.append(np.full((17,2),np.nan,dtype=np.float32))
                scores.append(np.full(17,np.nan,dtype=np.float32))
                if len(candidates):
                    previous=choose_box(candidates,previous).copy()
                    selected=int(np.flatnonzero(np.all(candidates==previous,axis=1))[0])
                    boxes.append(previous);person_score.append(float(candidate_scores[selected]))
                    box=previous.copy();box[2:]-=box[:2]
                    selected_images.append(image);crops.append([box.tolist()]);indices.append(index)
                else:
                    boxes.append(np.full(4,np.nan));person_score.append(np.nan)
            if selected_images:
                pose_input=preprocess(pp,selected_images,pool,crops).to('mps')
                result=pose(**pose_input);result.heatmaps=result.heatmaps.cpu()
                for index,decoded in zip(indices,pp.post_process_pose_estimation(result,boxes=crops)):
                    xy[index]=np.asarray(decoded[0]['keypoints'],dtype=np.float32)
                    scores[index]=np.asarray(decoded[0]['scores'],dtype=np.float32)
                del pose_input,result
            del batch,detected
            if len(xy)%80==0 or len(xy)==expected:
                progress={'phase':'frozen_2d_extraction','frames':len(xy),'total':expected,
                          'missing_person_frames':int(np.sum(np.asarray(people)==0)),
                          'elapsed_seconds':time.perf_counter()-began}
                save(OUT/'status.json',progress);print(json.dumps(progress),flush=True)
    cap.release()
    if len(xy)!=expected:raise ValueError('Decoded frame count differs from container metadata')
    xy17=np.asarray(xy);score17=np.asarray(scores);ts=np.asarray(timestamps)
    xy13=np.concatenate([xy17[:,[3,4]].mean(axis=1,keepdims=True),xy17[:,5:]],axis=1)
    score13=np.concatenate([score17[:,[3,4]].min(axis=1,keepdims=True),score17[:,5:]],axis=1)
    normalized=2*xy13/size[0]-np.array([1,size[1]/size[0]])
    x=np.concatenate([normalized,score13[...,None]],axis=-1).astype(np.float32)
    timing='decoded presentation timestamps'
    if not np.isfinite(ts).all() or np.any(np.diff(ts)<=0):
        ts=np.arange(len(x))/fps;timing='uniform frame times from reported native frame rate; decoder timestamps unusable'
    ts-=ts[0]
    np.savez_compressed(cache,x=x,xy13=xy13,score13=score13,xy17=xy17,score17=score17,
                        boxes=np.asarray(boxes),person_counts=np.asarray(people),person_score=np.asarray(person_score),
                        timestamps=ts,fps=fps,image_size=np.asarray(size))
    manifest={'source':SOURCE.name,'source_sha256':source_hash,'frontend':pins,'cache_sha256':sha(cache),
              'device':'mps','precision':'float32','batch_size':8,'frames':len(x),'fps':fps,'image_size':list(size),
              'orientation_metadata_degrees':orientation,'orientation_policy':'OpenCV display-orientation decoding before inference',
              'person_policy':'threshold 0.3; largest first then maximum IoU; no new fallback or crop interpolation',
              'missing_person_frames':int(np.sum(np.asarray(people)==0)),'timestamp_source':timing,
              'frame_interval_min_median_max_seconds':np.quantile(np.diff(ts),[0,.5,1]).tolist(),
              'elapsed_seconds':time.perf_counter()-began}
    save(OUT/'frontend_manifest.json',manifest)
    del models,detector,pose
    torch.mps.empty_cache()
    return manifest


@torch.inference_mode()
def reconstruct(frontend,source_hash):
    checkpoint_path=HERE/'runs/ba9b8d61/best.pt'
    expected=read(HERE/'results/run_1_completion_verification.json')['files']['best.pt']['sha256']
    if sha(checkpoint_path)!=expected:raise ValueError('Checkpoint identity changed')
    cp=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    for name,digest in cp['provenance']['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen inference source changed: '+name)
    config=cp['config']
    model=Reconstructor(**{k:config[k] for k in ['context','joints','width','heads','blocks','ffn_expansion']})
    model.load_state_dict(cp['model'],strict=True)
    model=model.eval().requires_grad_(False).to('mps')
    with np.load(OUT/'frontend.npz') as d:
        x=d['x'];ts=d['timestamps'];fps=float(d['fps'])
    valid=np.isfinite(x).all(axis=(1,2));context=config['context']
    starts=[i for i in range(len(x)-context+1) if valid[i:i+context].all()]
    if not starts:raise RuntimeError('No complete 27-frame detected segment; review before changing the missing-input policy')
    total=np.zeros_like(x,dtype=np.float64);squares=np.zeros_like(total);coverage=np.zeros(len(x),dtype=np.int64)
    for offset in range(0,len(starts),32):
        selected=starts[offset:offset+32]
        bx=np.stack([x[s:s+context] for s in selected])
        predictions=model(torch.from_numpy(bx).to('mps')).cpu().numpy()
        if not np.isfinite(predictions).all():raise ValueError('Nonfinite reconstruction')
        for start,pred in zip(selected,predictions.astype(np.float64)):
            total[start:start+context]+=pred;squares[start:start+context]+=pred**2;coverage[start:start+context]+=1
    denominator=np.maximum(coverage,1)[:,None,None]
    mean=total/denominator;variance=np.maximum(squares/denominator-mean**2,0)
    mean[coverage==0]=np.nan
    disagreement=np.sqrt(variance.mean(axis=(1,2)))*1000
    wrist_disagreement=np.sqrt(variance[:,[5,6]].mean(axis=(1,2)))*1000
    disagreement[coverage<2]=np.nan;wrist_disagreement[coverage<2]=np.nan
    np.savez_compressed(OUT/'reconstruction.npz',prediction=mean,coverage=coverage,
                        window_disagreement_mm=disagreement,wrist_window_disagreement_mm=wrist_disagreement,timestamps=ts,fps=fps)
    summary={'status':'inference_complete','source_sha256':source_hash,'frontend_manifest':'frontend_manifest.json',
             'run_id':'ba9b8d61','checkpoint_epoch':5,'checkpoint_sha256':expected,'training_performed':False,
             'frames':len(x),'frames_with_3d':int((coverage>0).sum()),'complete_input_windows':len(starts),
             'context':context,'native_fps':fps,'nominal_context_span_seconds':(context-1)/fps,
             'temporal_resampling':False,'additional_pose_smoothing':False,
             'has_reference_3d':False,'accuracy_available':False,
             'diagnostic_definitions':{'pose_confidence':'Raw frozen ViTPose score; not a probability and not a calibrated accuracy estimate.',
               'window_disagreement_mm':'RMS coordinate standard deviation across all overlapping window predictions of a frame, in mm. Shown only with at least two windows. Context/position sensitivity, not calibrated uncertainty or accuracy.'},
             'disagreement_median_p95_max_mm':np.nanquantile(disagreement,[.5,.95,1]).tolist(),
             'frontend_device':frontend['device'],'frontend_runtime_seconds':frontend['elapsed_seconds'],
             'upload_policy':'Personal video, poses and derived media remain local.'}
    save(OUT/'summary.json',summary);save(OUT/'status.json',{'phase':'inference_complete','frames':len(x)})
    print(json.dumps(summary),flush=True)


def main():
    if not torch.backends.mps.is_available():raise RuntimeError('Mac GPU access required')
    torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True)
    source_hash=sha(SOURCE);pins=read(ROOT/'experiments/E01/frontend_versions.json')
    frontend=extract(pins,source_hash)
    reconstruct(frontend,source_hash)


if __name__=='__main__':main()
