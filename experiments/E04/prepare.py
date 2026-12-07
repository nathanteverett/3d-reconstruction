"""Resumable paired clean/occluded frozen-pose extraction from original videos."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import threading
import zipfile
import zlib

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
BASE=ROOT/'experiments/E02';AUDIT=ROOT/'analysis/data_audit_2026-11-30'
CACHE=HERE/'cache';RESULTS=HERE/'results'
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
sys.path.insert(0,str(BASE));sys.path.insert(0,str(AUDIT))
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor,VitPoseForPoseEstimation
from data import ClipCache,read_manifest
from target_geometry import construct_targets
from fetch_samples import RemoteFile,ARCHIVES
from occlusion import make_event,cover,aggregate_pose
REMOTE=threading.local()


def read(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(config):
    return {'config':config['augmentation'],'challenge':config['challenge'],
        'sources':{name:sha(HERE/name) for name in ['prepare.py','occlusion.py']},
        'frontend':read(ROOT/'experiments/E01/frontend_versions.json')['pose_model'],
        'camera_sha256':sha(AUDIT/'reference/cam_param.json'),'rig_sha256':sha(AUDIT/'reference/rig.json'),
        'base_contract':config['prepared_contract_sha256'],'manifest_sha256':sha(BASE/'cache/clip_manifest.json'),
        'torch_version':str(torch.__version__)}


def obtain(record):
    # Separate remote reader per worker; zip CRC and frozen cache hashes are
    # checked. Source filenames and all media remain private in this cache.
    base=Path(record['video']);paths=[base,base.with_suffix('.json'),base.with_suffix('.npy')]
    destination=CACHE/'sources';needed=[]
    for p in paths:
        dest=destination/p;local=AUDIT/'samples/raw'/p
        if not dest.exists():
            if local.exists():
                dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(local.read_bytes())
            else:needed.append(p)
    if needed:
        for p in needed:
            dest=destination/p
            for attempt in range(3):
                try:
                    if not hasattr(REMOTE,'archive'):
                        REMOTE.reader=RemoteFile(*ARCHIVES['raw']);REMOTE.archive=zipfile.ZipFile(REMOTE.reader)
                    content=REMOTE.archive.read(p.as_posix());break
                except Exception:
                    if hasattr(REMOTE,'archive'):REMOTE.archive.close();del REMOTE.archive
                    if attempt==2:raise
                    time.sleep(1)
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(dest.suffix+'.partial');tmp.write_bytes(content);tmp.replace(dest)
    frozen=read(BASE/'cache/full_local/clips'/base.with_suffix('.json'))
    source_record=frozen['source_record']
    for path,key in [(destination/base,'video_sha256'),(destination/base.with_suffix('.npy'),'raw_targets_sha256')]:
        expected=source_record.get(key,frozen['provenance'].get(key))
        if expected is not None and sha(path)!=expected:raise ValueError('Original source hash mismatch')
    # CRC/length are also fixed in the original release manifest, including
    # reviewed recovery clips whose source sidecars have a different schema.
    raw=(destination/base.with_suffix('.npy')).read_bytes()
    if len(raw)!=record['raw_bytes'] or zlib.crc32(raw)!=record['raw_crc32']:raise ValueError('Raw release source changed')
    video=(destination/base).read_bytes()
    if len(video)!=record['video_bytes'] or zlib.crc32(video)!=record['video_crc32']:raise ValueError('Video release source changed')
    return destination/base


class Frontend:
    def __init__(self,config):
        if not torch.backends.mps.is_available():raise RuntimeError('Mac GPU unavailable')
        torch.set_num_threads(4);pins=read(ROOT/'experiments/E01/frontend_versions.json')['pose_model']
        self.processor=AutoImageProcessor.from_pretrained(pins['name'],revision=pins['revision'],use_fast=False,local_files_only=True)
        self.model=VitPoseForPoseEstimation.from_pretrained(pins['name'],revision=pins['revision'],local_files_only=True).eval().requires_grad_(False).to('mps')
        self.batch=config['augmentation']['frontend_batch_size']

    @torch.inference_mode()
    def infer(self,images,boxes):
        xy=[];scores=[]
        for start in range(0,len(images),self.batch):
            selected=images[start:start+self.batch];crops=[]
            for b in boxes[start:start+self.batch]:
                box=np.asarray(b).copy();box[2:]-=box[:2];crops.append([box.tolist()])
            inp=self.processor(images=[Image.fromarray(x) for x in selected],boxes=crops,return_tensors='pt').to('mps')
            output=self.model(**inp);output.heatmaps=output.heatmaps.cpu()
            for item in self.processor.post_process_pose_estimation(output,boxes=crops):
                xy.append(np.asarray(item[0]['keypoints']));scores.append(np.asarray(item[0]['scores']))
        return np.asarray(xy),np.asarray(scores)


def prepare_clip(record,source,config,frontend,cache,contract):
    dest=CACHE/'occlusions'/Path(record['video']).with_suffix('.npz');sidecar=dest.with_suffix('.json')
    original=BASE/'cache/full_local/clips'/Path(record['video']).with_suffix('.npz')
    if sidecar.exists():
        old=read(sidecar)
        if old['contract_sha256']!=contract or old['output_sha256']!=sha(dest) or old['input_sha256']!=sha(original):raise ValueError('Invalid extraction resume')
        return old
    began=time.monotonic();x,y,valid=cache.load(record['video']);meta=read(source.with_suffix('.json'))
    size=(meta['video_height'],meta['video_width']) if meta.get('rotation_ccw_90',False) else (meta['video_width'],meta['video_height'])
    target,target_valid,projected,_=construct_targets(np.load(source.with_suffix('.npy')),meta,read(AUDIT/'reference/cam_param.json'),read(AUDIT/'reference/rig.json'),size)
    np.testing.assert_array_equal(y,target);np.testing.assert_array_equal(valid,target_valid)
    seed=config['augmentation']['seed'] if record['partition']=='train_set' else config['challenge']['seed']
    event=make_event(projected,valid,size,record['fps'],record['video'],config['augmentation'],seed)
    a,b=event['start'],event['stop']
    with np.load(original) as base:boxes=base['person_boxes'][a:b]
    cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,a);clean=[];occluded=[]
    try:
        for rectangle in event['boxes']:
            ok,bgr=cap.read()
            if not ok or (bgr.shape[1],bgr.shape[0])!=size:raise ValueError('Video frame mismatch')
            image=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);clean.append(image)
            occluded.append(cover(image,rectangle,config['augmentation']['occluder_rgb']))
    finally:cap.release()
    # Each arm has the same batch boundaries; score changes are actual output.
    clean_xy,clean_scores=frontend.infer(clean,boxes)
    occ_xy,occ_scores=frontend.infer(occluded,boxes)
    clean_x=aggregate_pose(clean_xy,clean_scores,size);occ_x=aggregate_pose(occ_xy,occ_scores,size)
    backend=np.linalg.norm(clean_x[...,:2]-x[a:b,:,:2],axis=-1)*size[0]/2
    effect=np.linalg.norm(occ_x[...,:2]-clean_x[...,:2],axis=-1)*size[0]/2
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp,clean=clean_x,occluded=occ_x);tmp.replace(dest)
    result={'frames':len(x),'processed_frames':b-a,'fps':record['fps'],'event':event,
        'input_sha256':sha(original),'output_sha256':sha(dest),'contract_sha256':contract,
        'seconds':time.monotonic()-began,'backend_difference_px':{'mean':float(backend.mean()),'p99':float(np.percentile(backend,99)),'max':float(backend.max())},
        'occlusion_effect_px':{'mean':float(effect.mean()),'p99':float(np.percentile(effect,99)),'max':float(effect.max())}}
    save(sidecar,result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark-only',action='store_true');args=parser.parse_args()
    config=read(HERE/'config.json');RESULTS.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    contract_data=identity(config);contract=hashlib.sha256(json.dumps(contract_data,sort_keys=True).encode()).hexdigest()
    if (CACHE/'contract.json').exists() and read(CACHE/'contract.json')['sha256']!=contract:raise ValueError('Extraction contract changed')
    save(CACHE/'contract.json',{'sha256':contract,'identity':contract_data})
    records=read_manifest(BASE/'cache/clip_manifest.json','train_set')+read_manifest(BASE/'cache/clip_manifest.json','valid_set')
    if args.benchmark_only:
        selected=[]
        for r in records:
            if r['partition']=='train_set' and (AUDIT/'samples/raw'/r['video']).exists() and not any(p['action']==r['action'] for p in selected):selected.append(r)
            if len(selected)==3:break
        records=selected
    caches={part:ClipCache(BASE/'cache/full_local',[r for r in records if r['partition']==part],capacity=16) for part in sorted({r['partition'] for r in records})}
    frontend=Frontend(config);rows=[];began=time.monotonic()
    # Keep only a bounded download queue ahead of inference. This is ordinary
    # I/O concurrency, not multiple GPU processes or external workers.
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pending={i:pool.submit(obtain,r) for i,r in enumerate(records[:16])}
        for i,r in enumerate(records):
            source=pending.pop(i).result()
            if i+16<len(records):pending[i+16]=pool.submit(obtain,records[i+16])
            row=prepare_clip(r,source,config,frontend,caches[r['partition']],contract);rows.append(row)
            progress={'phase':'preparing_occlusions','clips':len(rows),'total':len(records),'processed_frames':sum(v['processed_frames'] for v in rows),'elapsed_seconds':time.monotonic()-began}
            save(CACHE/'preparation_status.json',progress)
            if (i+1)%10==0 or i==0 or i+1==len(records):print(json.dumps(progress),flush=True)
    elapsed=time.monotonic()-began;processed=sum(v['processed_frames'] for v in rows)
    result={'status':'benchmark_complete' if args.benchmark_only else 'ready','clips':len(rows),'processed_frames':processed,
        'paired_pose_images':processed*2,'seconds':elapsed,'seconds_per_processed_frame':elapsed/processed,
        'contract_sha256':contract,'partitions':{p:sum(r['partition']==p for r in records) for p in caches},
        'backend_mean_px_by_clip':[r['backend_difference_px']['mean'] for r in rows],
        'backend_max_px':max(r['backend_difference_px']['max'] for r in rows),
        'occlusion_mean_px_by_clip':[r['occlusion_effect_px']['mean'] for r in rows],
        'scope':'Original cached inputs retained; paired MPS clean/occluded outputs with fixed crops. No random coordinate corruption, no model training, no test data.'}
    save(RESULTS/('extraction_benchmark.json' if args.benchmark_only else 'preparation.json'),result)
    if not args.benchmark_only:save(CACHE/'preparation_status.json',{'phase':'ready','clips':len(rows)})
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
