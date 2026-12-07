"""Render fixed held-out examples with the completed E02 checkpoint; no training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'analysis/data_audit_2026-11-30'))

import cv2
import numpy as np
import torch
from PIL import Image, ImageSequence
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

from reconstruction.model import Reconstructor
from data import ClipCache, read_manifest
from training_ops import add_predictions, score_prediction, metrics_from_sums

RUN = 'ba9b8d61'
OUT = HERE / 'cache/demo_ba9b8d61'
EDGES = [(0,1),(0,2),(1,2),(1,3),(3,5),(2,4),(4,6),
         (1,7),(2,8),(7,8),(7,9),(9,11),(8,10),(10,12)]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_records(actions):
    records = read_manifest(HERE/'cache/clip_manifest.json', 'test_set')
    # Selection is fixed before inference and independent of prediction quality.
    return [next(r for r in records if r['action'] == action) for action in actions]


def fetch(records):
    from fetch_samples import RemoteFile, ARCHIVES
    remote = None
    archive = None
    try:
        for r in records:
            dest = OUT/'source'/r['video']
            sidecar = read(HERE/'cache/full_local/clips'/Path(r['video']).with_suffix('.json'))
            expected = sidecar['source_record']['video_sha256']
            if not dest.exists():
                if archive is None:
                    remote = RemoteFile(*ARCHIVES['raw'])
                    archive = zipfile.ZipFile(remote)
                content = archive.read(r['video'])
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError('Source footage differs from the frozen cache')
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
            if sha(dest) != expected:
                raise ValueError('Local source video hash mismatch')
            print(json.dumps({'downloaded_and_verified':r['video'],'bytes':dest.stat().st_size}),flush=True)
    finally:
        if archive is not None:
            archive.close()
        if remote is not None:
            remote.session.close()


@torch.inference_mode()
def infer(model, x, target, valid, context, batch_size):
    accumulated = np.zeros_like(target, dtype=np.float64)
    coverage = np.zeros(len(x),dtype=np.int64)
    for offset in range(0,len(x)-context+1,batch_size):
        starts = list(range(offset,min(offset+batch_size,len(x)-context+1)))
        batch = np.stack([x[s:s+context] for s in starts])
        pred = model(torch.from_numpy(batch).to('mps')).cpu().numpy()
        if not np.isfinite(pred).all():
            raise ValueError('Nonfinite demo prediction')
        add_predictions(accumulated,coverage,starts,pred)
    if np.any(coverage==0):
        raise ValueError('Uncovered source frame')
    prediction = accumulated/coverage[:,None,None]
    return prediction,metrics_from_sums(*score_prediction(prediction,target,valid))


def render(record, x, reference, prediction, metrics):
    source = OUT/'source'/record['video']
    fps = record['fps']
    # Show at half speed; inference still uses every original frame.
    stride = int(round(fps/30))
    selected = list(range(0,len(x),stride))
    cap = cv2.VideoCapture(str(source))
    width,height = (int(cap.get(p)) for p in [cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT])
    if abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.01:
        raise ValueError('Video frame rate changed')
    rgb = {}
    count=0
    chosen=set(selected)
    while True:
        ok,bgr=cap.read()
        if not ok:break
        if count in chosen:rgb[count]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        count+=1
    cap.release()
    if count!=len(x) or len(rgb)!=len(selected):
        raise ValueError('Video and cached poses are not frame-aligned')
    xy=(x[:,:,:2]+np.array([1,height/width]))*width/2
    with np.load(HERE/'cache/full_local/clips'/Path(record['video']).with_suffix('.npz'),allow_pickle=False) as data:
        boxes=data['person_boxes']
    crop_span=min(width,height,float((boxes[:,2:]-boxes[:,:2]).max())*1.35+70)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'figure.facecolor':'#f6f8fb','axes.facecolor':'#f6f8fb',
                         'text.color':'#17243b','axes.labelcolor':'#526079'})
    fig=plt.figure(figsize=(14,6.2),dpi=90)
    grid=fig.add_gridspec(1,3,width_ratios=[1.05,1,1],left=.025,right=.97,top=.80,bottom=.19,wspace=.02)
    video_ax=fig.add_subplot(grid[0,0])
    image=video_ax.imshow(rgb[0])
    video_ax.axis('off')
    video_ax.set_title('VIDEO + FROZEN 2D POSE',fontsize=11,pad=12,weight='bold')
    detection_lines=[video_ax.plot([],[],color='#00e4d2',lw=1.6,marker='o',ms=2)[0] for _ in EDGES]
    axes=[]; lines=[]
    display=np.concatenate([reference,prediction],axis=0)[...,[0,2,1]].copy()
    display[...,2]*=-1
    low=np.minimum(display.min(axis=(0,1))-.10,[-.9,-.9,-1.0])
    high=np.maximum(display.max(axis=(0,1))+.10,[.9,.9,1.0])
    for column,(azim,title) in enumerate([(-70,'3D / OBLIQUE VIEW'),(20,'3D / SIDE VIEW')],1):
        ax=fig.add_subplot(grid[0,column],projection='3d')
        ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),zlim=(low[2],high[2]),
               xlabel='camera x (m)',ylabel='depth z (m)',zlabel='up −y (m)')
        ax.set_box_aspect(high-low)
        ax.view_init(elev=12,azim=azim)
        ax.tick_params(labelsize=7,pad=0)
        ax.set_title(title,fontsize=11,pad=12,weight='bold')
        group=[]
        for color,lw,style in [('#ca7d25',2,'--'),('#1766d6',2.6,'-')]:
            group.append([ax.plot([],[],[],color=color,lw=lw,ls=style,marker='o',ms=3,alpha=.9)[0] for _ in EDGES])
        lines.append(group);axes.append(ax)
    fig.suptitle(f'E02  /  {record["action"]}  /  held-out test clip',x=.035,ha='left',fontsize=19,weight='bold',y=.965)
    fig.text(.035,.89,f'Final checkpoint · epoch 5     |     This clip: {metrics["coordinate_rmse_mm"]:.1f} mm coordinate RMSE',fontsize=11)
    fig.legend([Line2D([0],[0],color='#1766d6',lw=3),Line2D([0],[0],color='#ca7d25',lw=2,ls='--')],
               ['Model prediction','Released 3D reference'],loc='lower center',bbox_to_anchor=(.66,.085),ncol=2,frameon=False)
    stamp=fig.text(.035,.10,'',fontsize=11,weight='bold')
    fig.text(.035,.045,'Half-speed playback · hip-relative coordinates · 27-frame windows averaged · no additional smoothing',fontsize=10,color='#526079')

    def update(frame):
        image.set_data(rgb[frame])
        # Display-only tracking crop; no image/pose inputs are changed.
        center=(boxes[frame,:2]+boxes[frame,2:])/2
        center=np.clip(center,crop_span/2,np.array([width,height])-crop_span/2)
        lo,hi=center-crop_span/2,center+crop_span/2
        video_ax.set(xlim=(lo[0],hi[0]),ylim=(hi[1],lo[1]))
        for edge,line in zip(EDGES,detection_lines):
            points=xy[frame,list(edge)]
            line.set_data(points[:,0],points[:,1])
        for group in lines:
            for data,edges in zip([reference,prediction],group):
                for edge,line in zip(EDGES,edges):
                    p=data[frame,list(edge)]
                    line.set_data_3d(p[:,0],p[:,2],-p[:,1])
        stamp.set_text(f'{frame/fps:.2f} s  /  {(len(x)-1)/fps:.2f} s     ·     frame {frame+1}/{len(x)}')
        return [image,stamp]+detection_lines+[line for group in lines for edges in group for line in edges]

    stem=record['action'].lower()
    update(selected[len(selected)//2])
    fig.savefig(OUT/f'{stem}_preview.png',dpi=115)
    animation=FuncAnimation(fig,update,frames=selected,blit=False)
    animation.save(OUT/f'{stem}.gif',writer=PillowWriter(fps=fps/stride/2),dpi=85)
    plt.close(fig)
    return {'gif':str(OUT/f'{stem}.gif'),'preview':str(OUT/f'{stem}_preview.png'),
            'source_frames':len(x),'displayed_frames':len(selected),'playback_speed':.5,
            'source_fps':fps,'video_sha256':sha(source)}


def encode_media(actions):
    manifest=read(OUT/'demo_manifest.json')
    for clip in manifest['clips']:
        gif=Path(clip['gif'])
        if gif.stem not in {a.lower() for a in actions}:
            continue
        with Image.open(gif) as im:
            frames=[frame.convert('RGB').copy() for frame in ImageSequence.Iterator(im)]
        fps=clip['source_fps']/round(clip['source_fps']/30)/2
        # GIF timing has 10 ms precision: distribute rounding across frames.
        durations=[10*(round((i+1)*100/fps)-round(i*100/fps)) for i in range(len(frames))]
        frames[0].save(gif,save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False)
        width,height=frames[0].size
        shape=(width+width%2,height+height%2)
        path=gif.with_suffix('.mp4')
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'avc1'),fps,shape)
        if not writer.isOpened():
            raise RuntimeError('Mac H.264 encoder unavailable')
        for frame in frames:
            rgb=np.asarray(frame)
            padded=np.full((shape[1],shape[0],3),255,dtype=np.uint8)
            padded[:height,:width]=rgb
            writer.write(cv2.cvtColor(padded,cv2.COLOR_RGB2BGR))
        writer.release()
        cap=cv2.VideoCapture(str(path))
        decoded=0
        while True:
            ok,_=cap.read()
            if not ok:break
            decoded+=1
        measured_fps=cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if decoded!=clip['displayed_frames'] or abs(measured_fps-fps)>.01:
            raise ValueError('Encoded demo frame count or playback rate mismatch')
        clip.update(video=str(path),playback_fps=fps,decoded_frames=decoded,
                    gif_duration_ms=sum(durations),media_sha256=sha(path))
        print(json.dumps({'encoded':str(path),'frames':decoded,'fps':fps,'bytes':path.stat().st_size}),flush=True)
    (OUT/'demo_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch-only',action='store_true')
    parser.add_argument('--encode-only',action='store_true')
    parser.add_argument('--actions',nargs='+',choices=['Loop','Running','Discus'],default=['Loop','Running','Discus'])
    args=parser.parse_args()
    if args.encode_only:
        encode_media(args.actions)
        return
    records=selected_records(args.actions)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.fetch_only:
        fetch(records)
        return
    run_dir=HERE/'runs'/RUN
    checkpoint_path=run_dir/'best.pt'
    expected=read(HERE/'results/run_1_completion_verification.json')['files']['best.pt']['sha256']
    if sha(checkpoint_path)!=expected:
        raise ValueError('Final checkpoint hash changed')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    config=checkpoint['config']
    if sha(HERE/'cache/clip_manifest.json')!=config['split_manifest_sha256']:
        raise ValueError('Split manifest changed')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Mac GPU unavailable')
    model=Reconstructor(**{k:config[k] for k in ['context','joints','width','heads','blocks','ffn_expansion']})
    model.load_state_dict(checkpoint['model'],strict=True)
    model=model.eval().requires_grad_(False).to('mps')
    torch.set_num_threads(4)
    cache=ClipCache(HERE/'cache/full_local',records,config['context'])
    report={'run_id':RUN,'checkpoint_sha256':expected,'checkpoint_epoch':checkpoint['state']['best_epoch'],
            'selection':'First lexicographic test clip per requested action, selected before its predictions were inspected.',
            'scope':'Qualitative replay of selected test examples after the completed evaluation; not a new experiment or aggregate test.',
            'no_weight_updates':True,'additional_smoothing':False,'clips':[]}
    if (OUT/'demo_manifest.json').exists():
        previous=read(OUT/'demo_manifest.json')
        if previous['checkpoint_sha256']!=expected:
            raise ValueError('Existing demos used a different checkpoint')
        selected={r['video'] for r in records}
        report['clips']=[c for c in previous['clips'] if c['source_video'] not in selected]
    for r in records:
        x,y,valid=cache.load(r['video'])
        source=OUT/'source'/r['video']
        sidecar=read(cache.root/'clips'/Path(r['video']).with_suffix('.json'))
        if sha(source)!=sidecar['source_record']['video_sha256']:
            raise ValueError('Footage does not match cached detections')
        began=time.perf_counter()
        prediction,metrics=infer(model,x,y,valid,config['context'],config['evaluation_batch_size'])
        np.savez_compressed(OUT/(r['action'].lower()+'_prediction.npz'),prediction=prediction,target=y,valid=valid,fps=r['fps'])
        print(json.dumps({'inference_complete':r['action'],'rmse_mm':metrics['coordinate_rmse_mm'],'seconds':time.perf_counter()-began}),flush=True)
        media=render(r,x,y,prediction,metrics)
        report['clips'].append({'source_video':r['video'],'cache_sha256':sidecar['cache_sha256'],
                                'metrics':metrics,**media})
        print(json.dumps({'rendered':r['action'],**media}),flush=True)
    (OUT/'demo_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Demo complete; final model and original result files are unchanged.',flush=True)


if __name__=='__main__':
    main()
