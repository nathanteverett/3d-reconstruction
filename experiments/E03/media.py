"""Local four-way videos and scientific diagnostic plots; never upload footage."""
import argparse
import os
from pathlib import Path
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'experiments/E02'
CACHE = HERE/'cache'
OUT = CACHE/'media'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'analysis/data_audit_2026-11-30'))
from evaluate import read, save, sha, status, velocity
from filters import CONDITIONS
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EDGES = [(0,1),(0,2),(1,2),(1,3),(3,5),(2,4),(4,6),
         (1,7),(2,8),(7,8),(7,9),(9,11),(8,10),(10,12)]
COLORS = {'control': '#46586a', 'kalman': '#1766d6', 'gate': '#bc6811', 'both': '#128074'}
TITLES = {'control': 'CONTROL', 'kalman': 'KALMAN ONLY', 'gate': 'GATE ONLY', 'both': 'KALMAN + GATE'}
BG = '#f6f8fb'; INK = '#17243b'


def fetch_sources(selection):
    from fetch_samples import RemoteFile, ARCHIVES
    remote = archive = None
    try:
        for case in selection:
            record = case['record']
            dest = CACHE/'source'/record['video']
            sidecar = read(BASE/'cache/full_local/clips'/Path(record['video']).with_suffix('.json'))
            expected = sidecar['source_record']['video_sha256']
            if not dest.exists():
                if archive is None:
                    remote = RemoteFile(*ARCHIVES['raw']); archive = zipfile.ZipFile(remote)
                for attempt in range(3):
                    try:
                        content = archive.read(record['video'])
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2)
                import hashlib
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError('Downloaded footage differs from cached extraction source')
                dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(content)
            if sha(dest) != expected:
                raise ValueError('Local source video changed')
            status('source_verified', case_id=case['case_id'], bytes=dest.stat().st_size)
    finally:
        if archive is not None: archive.close()
        if remote is not None: remote.session.close()


def curves(axes, row, data):
    t = data['timestamps']; valid = data['valid']; target = data['target']
    for name in CONDITIONS:
        p = data['prediction_'+name]
        if valid.any():
            squared = np.where(valid[..., None], (p-target)**2, 0)
            position = np.sqrt(squared.sum(axis=(1,2))/(valid.sum(axis=1)*3))*1000
            pairs = valid[1:] & valid[:-1]
            residual = velocity(p,t)-velocity(target,t)
            motion = np.sqrt(np.where(pairs[...,None], residual**2, 0).sum(axis=(1,2))/(pairs.sum(axis=1)*3))*1000
        else:
            position = np.linalg.norm(velocity(p,t), axis=-1).mean(axis=1)
            motion = np.linalg.norm(data['input_'+name][..., :2]-data['raw_x'][..., :2], axis=-1).mean(axis=1)
        axes[0].plot(t if valid.any() else t[1:], position, color=COLORS[name], label=TITLES[name], lw=1.3, alpha=.9)
        axes[1].plot(t[1:] if valid.any() else t, motion, color=COLORS[name], lw=1.1, alpha=.9)
    if valid.any():
        axes[0].set(ylabel='Position RMSE (mm)', title='3D coordinate error through time')
        axes[1].set(ylabel='Velocity RMSE (mm/s)', title='3D velocity error through time')
        for ax in axes:
            event=row['baseline_peak_time_seconds']
            ax.axvspan(max(0,event-.25),event+.25,color='#c43b3b',alpha=.08)
    else:
        axes[0].set(ylabel='Mean joint speed (m/s)', title='Predicted motion — not accuracy')
        axes[1].set(ylabel='Change from raw (normalized)', title='How much the 2D inputs changed')
    for ax in axes:
        ax.set(xlabel='Video time (s)', xlim=(0,t[-1]));ax.grid(alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False, ncol=2)


def draw_case(row, record, source):
    case_id = row['case_id']
    with np.load(CACHE/f'{case_id}.npz') as f:
        d = {k:f[k].copy() for k in f.files}
    t = d['timestamps']; pred = {n:d['prediction_'+n] for n in CONDITIONS}
    target = d['target']; labeled = bool(d['valid'].any())
    cap = cv2.VideoCapture(str(source))
    ok, bgr = cap.read()
    if not ok: raise ValueError('Video cannot be decoded')
    height,width = bgr.shape[:2]
    if record:
        with np.load(BASE/'cache/full_local/clips'/Path(record['video']).with_suffix('.npz')) as f:
            expected = np.concatenate([f['xy17'][:,[3,4]].mean(axis=1,keepdims=True), f['xy17'][:,5:]], axis=1)
        xy = (d['raw_x'][..., :2]+np.array([1,height/width]))*width/2
        if np.max(abs(xy-expected)) > .01:
            raise ValueError('Display orientation/normalization disagrees with frozen detections')
    elif (width,height) != tuple(d['image_size']):
        raise ValueError('Personal orientation changed')

    fig,axes=plt.subplots(2,1,figsize=(12,6.5),layout='constrained')
    curves(axes,row,d)
    fig.suptitle(f'E03 · {case_id} · '+('selected validation clip' if labeled else 'personal video / no 3D reference'),weight='bold')
    fig.savefig(OUT/f'{case_id}_metrics.png',dpi=140);plt.close(fig)

    fig=plt.figure(figsize=(18,9),dpi=100)
    gs=fig.add_gridspec(2,4,left=.02,right=.99,top=.84,bottom=.12,hspace=.09,wspace=.07,height_ratios=[1.05,1])
    artists=[]
    all_poses=np.concatenate(list(pred.values())+([target] if labeled else []),axis=0)
    finite=all_poses[np.isfinite(all_poses).all(axis=-1)]
    display=finite[:,[0,2,1]].copy();display[:,2]*=-1
    low=np.minimum(display.min(axis=0)-.07,[-.7,-.7,-.9])
    high=np.maximum(display.max(axis=0)+.07,[.7,.7,.9])
    for col,name in enumerate(CONDITIONS):
        ax2=fig.add_subplot(gs[0,col]); ax2.axis('off')
        im=ax2.imshow(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        ax2.set_title(TITLES[name],fontsize=14,weight='bold',color=COLORS[name],pad=12)
        lines=[ax2.plot([],[],color=COLORS[name],lw=2,marker='o',ms=3)[0] for _ in EDGES]
        rejected=ax2.scatter([],[],s=65,facecolors='none',edgecolors='#e5243b',linewidths=1.5)
        ax3=fig.add_subplot(gs[1,col],projection='3d')
        ax3.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),zlim=(low[2],high[2]),xlabel='camera x',ylabel='depth z',zlabel='up')
        ax3.set_box_aspect(high-low);ax3.view_init(elev=12,azim=-70);ax3.tick_params(labelsize=7,pad=0)
        model=[ax3.plot([],[],[],color=COLORS[name],lw=2.4,marker='o',ms=3)[0] for _ in EDGES]
        ref=[ax3.plot([],[],[],color='#8e9299',lw=1.5,ls='--',alpha=.8)[0] for _ in EDGES] if labeled else []
        artists.append((ax2,im,lines,rejected,model,ref))
    fig.suptitle('E03  /  2D filtering → frozen 3D reconstruction',x=.025,ha='left',y=.975,fontsize=22,weight='bold')
    info=f'{case_id} · {row["action"]} · '+('VALIDATION / selected diagnostic case' if labeled else 'PERSONAL VIDEO / NO 3D REFERENCE')
    fig.text(.025,.927,info,fontsize=12,color=INK)
    fig.text(.025,.892,'Top: source + 2D input    Bottom: 3D output'+(' · dashed gray = released reference' if labeled else ' · no accuracy claim'),fontsize=11,color='#526079')
    stamp=fig.text(.98,.927,'',ha='right',fontsize=11,weight='bold')
    labels=[]
    for col,name in enumerate(CONDITIONS):
        text=''
        if labeled:text=f"Clip RMSE: {row['conditions'][name]['coordinate_rmse_mm']:.1f} mm"
        else:text='Same frozen model · no retraining'
        labels.append(fig.text(.14+.245*col,.075,text,ha='center',fontsize=11,color=COLORS[name],weight='bold'))
    fig.text(.025,.025,'Original-speed playback · all native input frames used · red rings = rejected inputs replaced by prediction · display crops only',fontsize=10,color='#526079')
    duration=t[-1]+float(np.median(np.diff(t)))
    output_fps=15.; count=int(round(duration*output_fps)); display_times=np.arange(count)/output_fps
    indices=np.clip(np.searchsorted(t,display_times),0,len(t)-1);previous=np.maximum(indices-1,0)
    indices=np.where(abs(t[previous]-display_times)<abs(t[indices]-display_times),previous,indices)
    fig.canvas.draw();shape=fig.canvas.get_width_height()
    dest=OUT/f'{case_id}_comparison.mp4'
    writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'avc1'),output_fps,shape)
    if not writer.isOpened():raise RuntimeError('H264 encoder unavailable')
    current=0; decode_count=1
    preview_time=row.get('baseline_peak_time_seconds',26.8)
    preview_index=int(np.argmin(abs(display_times-preview_time)))
    for i,frame in enumerate(indices):
        while current<frame:
            ok,bgr=cap.read()
            if not ok:raise ValueError('Source ended before cached poses')
            current+=1;decode_count+=1
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        box=d['boxes'][frame];center=(box[:2]+box[2:])/2
        span_y=min(height,max(300,float(box[3]-box[1])*1.25))
        span_x=min(width,max(span_y*1.15,float(box[2]-box[0])*1.3))
        center=np.clip(center,[span_x/2,span_y/2],[width-span_x/2,height-span_y/2])
        for name,group in zip(CONDITIONS,artists):
            ax2,im,lines,rejected,model,ref=group;im.set_data(rgb)
            ax2.set(xlim=(center[0]-span_x/2,center[0]+span_x/2),ylim=(center[1]+span_y/2,center[1]-span_y/2))
            xy=(d['input_'+name][frame,:,:2]+[1,height/width])*width/2
            for edge,line in zip(EDGES,lines):
                points=xy[list(edge)];line.set_data(points[:,0],points[:,1])
            rejected.set_offsets(xy[d['rejected'][frame]] if name in ('gate','both') else np.empty((0,2)))
            for arr,lines3 in ((pred[name],model),(target,ref)):
                for edge,line in zip(EDGES,lines3):
                    p=arr[frame,list(edge)];line.set_data_3d(p[:,0],p[:,2],-p[:,1])
        stamp.set_text(f'{t[frame]:.2f} / {duration:.2f} s')
        fig.canvas.draw();image=np.asarray(fig.canvas.buffer_rgba())[...,:3]
        writer.write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        if i==preview_index:fig.savefig(OUT/f'{case_id}_preview.png',dpi=110)
        if (i+1)%100==0 or i+1==count:status('rendering',case_id=case_id,frames=i+1,total=count)
    while cap.read()[0]:decode_count+=1
    cap.release();writer.release();plt.close(fig)
    if decode_count!=len(t):raise ValueError('Source/cache frame count mismatch')
    check=cv2.VideoCapture(str(dest));actual=0
    while check.read()[0]:actual+=1
    actual_fps=check.get(cv2.CAP_PROP_FPS);check.release()
    if actual!=count or abs(actual_fps-output_fps)>.01:raise ValueError('Encoded media verification failed')
    return {'case_id':case_id,'video':str(dest),'preview':str(OUT/f'{case_id}_preview.png'),
            'plot':str(OUT/f'{case_id}_metrics.png'),'video_sha256':sha(dest),
            'source_sha256':sha(source),'frames':actual,'fps':actual_fps,'duration_seconds':actual/actual_fps,
            'source_frames':len(t),'source_indices':indices.tolist()}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fetch-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    selection=read(CACHE/'selection.json')
    fetch_sources(selection)
    if args.fetch_only:return
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':BG,
                         'axes.facecolor':BG,'text.color':INK,'axes.labelcolor':'#526079'})
    result=read(HERE/'results/evaluation.json');manifest=[]
    for row in result['cases']:
        record=next((c['record'] for c in selection if c['case_id']==row['case_id']),None)
        source=CACHE/'source'/record['video'] if record else Path(read(CACHE/'local_inputs.json')['personal_source'])
        manifest.append(draw_case(row,record,source))
        save(CACHE/'media_manifest.json',manifest)
    status('media_complete',videos=len(manifest))


if __name__=='__main__':main()
