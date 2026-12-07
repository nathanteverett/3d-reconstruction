"""Local-only scientific preview of actual deterministic training augmentation."""
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from augment import training_batch
sys.path.insert(0,str(ROOT/'experiments/E02'))
from data import EpochWindows,read_manifest

JOINTS=['Head','Left shoulder','Right shoulder','Left elbow','Right elbow','Left wrist',
        'Right wrist','Left hip','Right hip','Left knee','Right knee','Left ankle','Right ankle']
EDGES=[(1,2),(1,3),(3,5),(2,4),(4,6),(1,7),(2,8),(7,8),(7,9),(9,11),(8,10),(10,12)]


def main():
    config=json.loads((HERE/'config.json').read_text());settings=config['augmentation']
    records=read_manifest(ROOT/'experiments/E02/cache/clip_manifest.json','train_set')
    windows=EpochWindows(records,27,42);selected=[]
    raw=ROOT/'analysis/data_audit_2026-11-30/samples/raw'
    desired={5,6,9,10,11,12}
    for i,r in enumerate(windows.records):
        video=raw/r['video']
        if not video.exists() or any(v['action']==r['action'] for v in selected):continue
        with np.load(ROOT/'experiments/E02/cache/full_local/clips'/Path(r['video']).with_suffix('.npz')) as saved:
            x=saved['x'];y=saved['y'];valid=saved['valid'];boxes=saved['person_boxes']
        for start in range(len(x)-26):
            batch=(x[None,start:start+27],y[None,start:start+27],valid[None,start:start+27])
            augmented,events=training_batch(batch,[r['fps']],[int(windows.starts[i])+start],0,settings)
            event=events[0]
            if not event or event.get('skipped_degenerate_torso') or event['joint'] not in desired:continue
            frame=start+(event['start']+event['stop']-1)//2
            cap=cv2.VideoCapture(str(video));cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,bgr=cap.read();cap.release()
            if not ok:raise RuntimeError('Failed to decode training preview')
            height,width=bgr.shape[:2]
            before=(x[frame,:,:2]+[1,height/width])*width/2
            after=(augmented[0][0,frame-start,:,:2]+[1,height/width])*width/2
            selected.append({'action':r['action'],'image':cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),
                'before':before,'after':after,'box':boxes[frame], 'event':event,'fps':r['fps'],
                'frame':frame,'window_id':int(windows.starts[i])+start,'start':start,
                'raw_window':x[start:start+27].copy(),'augmented_window':augmented[0][0].copy(),
                'width':width,'height':height})
            break
        if len(selected)==3:break
    if len(selected)!=3:raise RuntimeError('Three actual augmented training examples not found')
    fig,axes=plt.subplots(2,3,figsize=(14,9.5),layout='constrained')
    for col,s in enumerate(selected):
        e=s['event'];joint=e['joint'];points=np.concatenate([s['before'],s['after']],axis=0)
        x0,y0=points.min(axis=0);x1,y1=points.max(axis=0);pad=.15*max(x1-x0,y1-y0)
        for row,key,color in [(0,'before','#00d4ec'),(1,'after','#ffbf47')]:
            ax=axes[row,col];ax.imshow(s['image']);xy=s[key]
            for a,b in EDGES:ax.plot(xy[[a,b],0],xy[[a,b],1],color=color,lw=2)
            ax.scatter(xy[:,0],xy[:,1],s=17,c=color,zorder=3)
            ax.set_xlim(max(0,x0-pad),min(s['width'],x1+pad));ax.set_ylim(min(s['height'],y1+pad),max(0,y0-pad));ax.axis('off')
            if row==0:ax.set_title(f"{s['action']} · original detected pose",fontsize=12)
            else:
                a=s['before'][joint];b=s['after'][joint]
                ax.scatter(*a,s=110,facecolors='none',edgecolors='#00d4ec',linewidths=2,zorder=5)
                ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#ff3857','lw':2.3})
                ax.scatter(*b,s=110,facecolors='none',edgecolors='#ff3857',linewidths=2,zorder=5)
                delta=np.linalg.norm(b-a)
                ax.set_title(f"{JOINTS[joint]} shifted {delta:.0f} px\n{e['stop']-e['start']} frames at {s['fps']:.0f} FPS ({e['duration_seconds']*1000:.0f} ms)",fontsize=11)
    fig.suptitle('First augmentation run · one joint displaced during a short interval',fontsize=17,weight='bold')
    fig.supxlabel('Top: original 2D input. Bottom: augmented 2D input. Same image, same confidence, same 3D target.\nThese examples were selected to show the augmentation; 75% of training windows remain unchanged.',fontsize=11)
    cache=HERE/'cache';cache.mkdir(exist_ok=True)
    fig.savefig(cache/'augmentation_preview.png',dpi=135);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,3.8),layout='constrained')
    for ax,s in zip(axes,selected):
        e=s['event'];j=e['joint'];t=np.arange(27)/s['fps']
        # Plot displacement from the original input, rather than pretending
        # detector trajectories are ground truth.
        shift=(s['augmented_window'][:,j,:2]-s['raw_window'][:,j,:2])*s['width']/2
        magnitude=np.linalg.norm(shift,axis=-1)
        ax.step(t*1000,magnitude,where='post',color='#c25417',lw=2)
        ax.set(title=f"{s['action']} · {JOINTS[j]}",xlabel='Time within training window (ms)',ylabel='Added displacement (pixels)',ylim=(-2,max(magnitude)*1.2))
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
    fig.suptitle('A coherent burst, with deliberate onset and recovery jumps',fontsize=14,weight='bold')
    fig.savefig(cache/'augmentation_timing.png',dpi=135);plt.close(fig)
    (cache/'preview_cases.json').write_text(json.dumps([{k:v for k,v in s.items() if k in ['action','event','fps','frame','window_id','start']} for s in selected],indent=2)+'\n')
    print(json.dumps({'preview':str(cache/'augmentation_preview.png'),'timing':str(cache/'augmentation_timing.png'),'examples':len(selected)}))


if __name__=='__main__':main()
