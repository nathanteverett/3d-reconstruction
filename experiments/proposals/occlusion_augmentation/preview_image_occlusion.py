"""Local training-image occlusion preview; frozen pose inference, no training."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
from transformers import AutoImageProcessor,VitPoseForPoseEstimation
BASE=ROOT/'experiments/E02'
OUT=ROOT/'.cache/occlusion_preview'
sys.path.insert(0,str(BASE))
from data import EpochWindows,read_manifest
from target_geometry import construct_targets
JOINTS=['Head','Left shoulder','Right shoulder','Left elbow','Right elbow','Left wrist','Right wrist',
        'Left hip','Right hip','Left knee','Right knee','Left ankle','Right ankle']
EDGES=[(1,2),(1,3),(3,5),(2,4),(4,6),(1,7),(2,8),(7,8),(7,9),(9,11),(8,10),(10,12)]


def read(path):return json.loads(path.read_text())


def main():
    if not torch.backends.mps.is_available():raise RuntimeError('Mac GPU unavailable')
    OUT.mkdir(exist_ok=True,parents=True);torch.set_num_threads(4)
    pins=read(ROOT/'experiments/E01/frontend_versions.json')['pose_model']
    processor=AutoImageProcessor.from_pretrained(pins['name'],revision=pins['revision'],use_fast=False,local_files_only=True)
    model=VitPoseForPoseEstimation.from_pretrained(pins['name'],revision=pins['revision'],local_files_only=True).eval().requires_grad_(False).to('mps')
    records=read_manifest(BASE/'cache/clip_manifest.json','train_set');windows=EpochWindows(records)
    cases=read(ROOT/'experiments/joint_bursts_preparation/cache/preview_cases.json')
    audit=ROOT/'analysis/data_audit_2026-11-30'
    cameras=read(audit/'reference/cam_param.json');rig=read(audit/'reference/rig.json')
    results=[];images=[];start_time=time.monotonic()
    with torch.inference_mode():
        for i,case in enumerate(cases):
            name,_=windows.selections([case['window_id']])[0]
            source=audit/'samples/raw'/name
            meta=read(source.with_suffix('.json'));raw=np.load(source.with_suffix('.npy'))
            cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,case['frame']);ok,bgr=cap.read();cap.release()
            if not ok:raise RuntimeError('Training frame failed to decode')
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);height,width=rgb.shape[:2]
            _,valid,projected,_=construct_targets(raw,meta,cameras,rig,(width,height))
            frame=case['frame'];joint=case['event']['joint']
            if not valid[frame,joint]:raise ValueError('Target landmark invalid')
            with np.load(BASE/'cache/full_local/clips'/Path(name).with_suffix('.npz')) as cached:
                box=cached['person_boxes'][frame].copy()
            torso=float(np.linalg.norm(projected[frame,[1,2]].mean(axis=0)-projected[frame,[7,8]].mean(axis=0)))
            center=projected[frame,joint];half=max(8.,torso*.35)
            x0,y0=np.floor(center-half).astype(int);x1,y1=np.ceil(center+half).astype(int)
            x0,y0=max(0,x0),max(0,y0);x1,y1=min(width,x1),min(height,y1)
            if x0>=x1 or y0>=y1:raise ValueError('Occluder falls outside frame')
            occluded=rgb.copy();occluded[y0:y1,x0:x1]=[110,110,110]
            # Fixed original person crop isolates the pose estimator; both
            # clean and occluded frames use the same Mac backend and model.
            crop=box.copy();crop[2:]-=crop[:2]
            inputs=processor(images=[Image.fromarray(rgb),Image.fromarray(occluded)],boxes=[[crop.tolist()],[crop.tolist()]],return_tensors='pt').to('mps')
            output=model(**inputs);output.heatmaps=output.heatmaps.cpu()
            decoded=processor.post_process_pose_estimation(output,boxes=[[crop.tolist()],[crop.tolist()]])
            poses=[];scores=[]
            for item in decoded:
                xy=np.asarray(item[0]['keypoints']);score=np.asarray(item[0]['scores'])
                poses.append(np.concatenate([xy[[3,4]].mean(axis=0,keepdims=True),xy[5:]],axis=0))
                scores.append(np.r_[score[[3,4]].min(),score[5:]])
            error=[float(np.linalg.norm(p[joint]-projected[frame,joint])) for p in poses]
            covered=((projected[frame,:,0]>=x0)&(projected[frame,:,0]<x1)&(projected[frame,:,1]>=y0)&(projected[frame,:,1]<y1)&valid[frame])
            results.append({'case_id':f'training_preview_{i+1}','movement':case['action'],'joint':JOINTS[joint],
                'frame':frame,'covered_projected_landmarks':[JOINTS[j] for j in np.flatnonzero(covered)],
                'raw_score_clean':float(scores[0][joint]),'raw_score_occluded':float(scores[1][joint]),
                'projected_reference_error_px_clean':error[0],'projected_reference_error_px_occluded':error[1]})
            images.append((rgb,occluded,poses,box,joint))
            print(json.dumps(results[-1]),flush=True)
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    for col,(r,item) in enumerate(zip(results,images)):
        clean,occluded,poses,box,joint=item
        for row,(picture,pose,color) in enumerate([(clean,poses[0],'#00d4ec'),(occluded,poses[1],'#ffbf47')]):
            ax=axes[row,col];ax.imshow(picture)
            for a,b in EDGES:ax.plot(pose[[a,b],0],pose[[a,b],1],color=color,lw=2)
            ax.scatter(pose[:,0],pose[:,1],s=16,c=color);ax.scatter(*pose[joint],s=100,facecolors='none',edgecolors='#ff3654',linewidths=2)
            pad=.1*(box[3]-box[1]);ax.set_xlim(max(0,box[0]-pad),min(picture.shape[1],box[2]+pad));ax.set_ylim(min(picture.shape[0],box[3]+pad),max(0,box[1]-pad));ax.axis('off')
            ax.set_title(f"{r['movement']} · {r['joint']}\n"+('Original image' if row==0 else 'Image occluded; detector rerun'),fontsize=12)
    fig.suptitle('Occlusion preview · actual responses of the frozen 2D pose estimator',fontsize=16,weight='bold')
    fig.supxlabel('Same pose model, Mac backend and fixed person crop in each pair. No coordinates manually displaced.\nGray patch hides image evidence; the 3D target remains unchanged. This is a three-frame design preview, not training.',fontsize=10)
    fig.savefig(OUT/'image_occlusion_preview.png',dpi=135);plt.close(fig)
    report={'scope':'Three training frames only. Synthetic rectangle centered on projected reference landmark. No visibility annotation for natural occlusion; natural cases still need review.',
        'pose_model':pins,'person_crop':'fixed_original_crop_for_both_conditions','device':'mps','training':False,
        'seconds':time.monotonic()-start_time,'examples':results,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'preview_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(str(OUT/'image_occlusion_preview.png'),flush=True)


if __name__=='__main__':main()
