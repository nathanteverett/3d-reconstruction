"""Local video, 3D reconstruction and explicitly uncalibrated diagnostic traces."""
import hashlib
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'cache/personal_IMG_6066'
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EDGES=[(0,1),(0,2),(1,2),(1,3),(3,5),(2,4),(4,6),
       (1,7),(2,8),(7,8),(7,9),(9,11),(8,10),(10,12)]
BLUE='#1766d6';ORANGE='#c47519';INK='#17243b';BG='#f6f8fb'


def load():
    with np.load(OUT/'frontend.npz') as f:
        frontend={k:f[k].copy() for k in f.files}
    with np.load(OUT/'reconstruction.npz') as r:
        reconstruction={k:r[k].copy() for k in r.files}
    summary=json.loads((OUT/'summary.json').read_text())
    if hashlib.sha256((ROOT/'IMG_6066.MOV').read_bytes()).hexdigest()!=summary['source_sha256']:
        raise ValueError('Source video changed')
    scores=frontend['score13']
    good=np.isfinite(scores);den=good.sum(axis=1)
    mean=np.nansum(scores,axis=1)/np.maximum(den,1);mean[den==0]=np.nan
    lowest=np.ma.masked_invalid(scores).min(axis=1).filled(np.nan)
    return frontend,reconstruction,summary,mean,lowest


def traces(axes,t,mean,lowest,disagreement,wrists,coverage):
    a,b=axes
    a.plot(t,mean,color=BLUE,lw=1.4,label='Mean joint score')
    a.plot(t,lowest,color=ORANGE,lw=1,label='Lowest joint score',alpha=.85)
    a.set(title='Frozen 2D pose scores',ylabel='Raw score · not probability',xlabel='Video time (seconds)')
    a.set_ylim(min(0,float(np.nanmin(lowest))-.03),max(1.15,float(np.nanmax(mean))+.08))
    b.plot(t,disagreement,color=BLUE,lw=1.4,label='All joints')
    b.plot(t,wrists,color=ORANGE,lw=1,label='Wrists',alpha=.8)
    b.set(title='Disagreement between overlapping 3D windows',ylabel='Coordinate spread (mm)',xlabel='Video time (seconds)')
    b.set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlim(0,t[-1]);ax.grid(alpha=.16);ax.legend(loc='upper right',fontsize=8,frameon=False)
        ax.spines[['top','right']].set_visible(False)
        if np.any(coverage==0):
            ax.fill_between(t,0,1,where=coverage==0,transform=ax.get_xaxis_transform(),color='#9099a6',alpha=.15)


def main():
    f,r,summary,mean,lowest=load()
    t=r['timestamps'];pred=r['prediction'];coverage=r['coverage'];fps=float(f['fps'])
    disagreement=r['window_disagreement_mm'];wrists=r['wrist_window_disagreement_mm']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':BG,
                         'axes.facecolor':BG,'text.color':INK,'axes.labelcolor':'#526079',
                         'axes.titleweight':'bold','axes.titlesize':11})
    fig,axes=plt.subplots(2,1,figsize=(13,7),layout='constrained')
    traces(axes,t,mean,lowest,disagreement,wrists,coverage)
    fig.suptitle('IMG 6066 · diagnostics through time\nNo reference 3D labels: neither plot measures accuracy',fontsize=16,weight='bold')
    fig.supxlabel('Window disagreement measures sensitivity to context. Consistent predictions can still be wrong.',fontsize=10)
    fig.savefig(OUT/'diagnostics.png',dpi=130);plt.close(fig)

    fig=plt.figure(figsize=(16,10),dpi=100)
    gs=fig.add_gridspec(2,3,left=.055,right=.965,top=.865,bottom=.105,
                        height_ratios=[3.0,1.05],wspace=.13,hspace=.34)
    video_ax=fig.add_subplot(gs[0,0]);video_ax.axis('off')
    video_ax.set_title('VIDEO + FROZEN 2D POSE',pad=12)
    width,height=map(int,f['image_size'])
    im=video_ax.imshow(np.zeros((height,width,3),dtype=np.uint8))
    lines2d=[video_ax.plot([],[],color='#00e4d2',lw=1.4,marker='o',ms=2.4)[0] for _ in EDGES]
    finite=pred[np.isfinite(pred).all(axis=-1)]
    display=finite[:,[0,2,1]].copy();display[:,2]*=-1
    lo=np.minimum(display.min(axis=0)-.10,[-.9,-.9,-1.0])
    hi=np.maximum(display.max(axis=0)+.10,[.9,.9,1.0])
    groups=[]
    for col,(azim,title) in enumerate([(-70,'3D / OBLIQUE VIEW'),(20,'3D / SIDE VIEW')],1):
        ax=fig.add_subplot(gs[0,col],projection='3d')
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]),
               xlabel='camera x (m)',ylabel='depth z (m)',zlabel='up −y (m)')
        ax.set_box_aspect(hi-lo);ax.view_init(elev=12,azim=azim)
        ax.tick_params(labelsize=8,pad=0);ax.set_title(title,pad=12)
        groups.append([ax.plot([],[],[],color=BLUE,lw=2.5,marker='o',ms=3.3)[0] for _ in EDGES])
    bottom=gs[1,:].subgridspec(1,2,wspace=.23)
    charts=[fig.add_subplot(bottom[0,i]) for i in range(2)]
    traces(charts,t,mean,lowest,disagreement,wrists,coverage)
    cursors=[ax.axvline(0,color='#b42318',lw=1.4,alpha=.9) for ax in charts]
    fig.suptitle('IMG 6066  /  frozen E02 reconstruction',x=.045,ha='left',y=.975,fontsize=21,weight='bold')
    fig.text(.045,.932,'NO 3D REFERENCE  ·  Confidence and consistency are diagnostics, not accuracy.',fontsize=12,color='#925b13')
    stamp=fig.text(.965,.932,'',ha='right',fontsize=11,weight='bold')
    fig.text(.045,.036,'Original-speed playback · hip-relative skeleton · original 30 FPS input · no added pose smoothing',fontsize=11,color='#526079')
    fig.text(.045,.015,'High 2D scores or agreement between windows do not guarantee correct 3D. Disagreement requires at least two windows.',fontsize=10,color='#526079')

    cap=cv2.VideoCapture(str(ROOT/'IMG_6066.MOV'))
    duration=t[-1]+float(np.median(np.diff(t)))
    playback_fps=15.0
    count=int(round(duration*playback_fps))
    target_times=np.arange(count)/playback_fps
    indices=np.clip(np.searchsorted(t,target_times),0,len(t)-1)
    previous=np.maximum(indices-1,0)
    indices=np.where(abs(t[previous]-target_times)<abs(t[indices]-target_times),previous,indices)
    fig.canvas.draw();shape=fig.canvas.get_width_height()
    dest=OUT/'IMG_6066_reconstruction.mp4'
    writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'avc1'),playback_fps,shape)
    if not writer.isOpened():raise RuntimeError('Mac H.264 encoder unavailable')
    current=-1;bgr=None
    preview_index=int(np.argmin(abs(target_times-duration/2)))
    for i,frame in enumerate(indices):
        while current<frame:
            ok,bgr=cap.read()
            if not ok:raise ValueError('Source video ended early')
            current+=1
        im.set_data(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        for edge,line in zip(EDGES,lines2d):
            p=f['xy13'][frame,list(edge)];line.set_data(p[:,0],p[:,1])
        for group in groups:
            for edge,line in zip(EDGES,group):
                p=pred[frame,list(edge)];line.set_data_3d(p[:,0],p[:,2],-p[:,1])
        for cursor in cursors:cursor.set_xdata([t[frame],t[frame]])
        status=f'{t[frame]:.2f} / {duration:.2f} s'
        if coverage[frame]==0:status+=' · no complete 3D input window'
        stamp.set_text(status)
        fig.canvas.draw()
        image=np.asarray(fig.canvas.buffer_rgba())[...,:3]
        writer.write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        if i==preview_index:fig.savefig(OUT/'comparison_preview.png',dpi=100)
        if (i+1)%100==0 or i+1==len(indices):
            progress={'phase':'rendering','frames':i+1,'total':len(indices)}
            (OUT/'render_status.json').write_text(json.dumps(progress)+'\n');print(json.dumps(progress),flush=True)
    cap.release();writer.release();plt.close(fig)
    cap=cv2.VideoCapture(str(dest));decoded=0
    while True:
        ok,_=cap.read()
        if not ok:break
        decoded+=1
    actual_fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    if decoded!=len(indices) or abs(actual_fps-playback_fps)>.01:raise ValueError('Rendered video verification failed')
    output={'status':'completed','video':str(dest),'plot':str(OUT/'diagnostics.png'),
            'preview':str(OUT/'comparison_preview.png'),'decoded_output_frames':decoded,
            'output_fps':actual_fps,'output_seconds':decoded/actual_fps,'source_seconds':duration,
            'video_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
            'no_accuracy_claim':True,'source_frame_indices':indices.tolist(),
            'render_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'render_manifest.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k!='source_frame_indices'}),flush=True)


if __name__=='__main__':main()
