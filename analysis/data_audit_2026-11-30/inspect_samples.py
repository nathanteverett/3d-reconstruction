"""Inspect unchanged AP3D samples and render diagnostic views; no model training."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/pose-audit-matplotlib')
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'samples/raw'
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
RIG=json.loads((ROOT/'reference/rig.json').read_text())
CAMS=json.loads((ROOT/'reference/cam_param.json').read_text())
NAMES=['nose/proxy','L eye','R eye','L ear','R ear','L shoulder','R shoulder','L elbow','R elbow','L wrist','R wrist','L hip','R hip','L knee','R knee','L ankle','R ankle']
EDGES=[(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]

def project(world,meta,rotate=True):
    cam=CAMS[meta['cam']]
    r=np.array(cam['extrinsic_matrix']);r[1:]*=-1
    cc=(world-np.array(cam['xyz']))@r.T
    k=np.array(cam['affine_intrinsics_matrix'])
    uv=cc[...,:2]/cc[...,2:3]*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]
    return rotate_uv(uv,meta) if rotate else uv

def rotate_uv(uv,meta):
    if not meta.get('rotation_ccw_90',False): return uv.copy()
    return np.stack([uv[...,1],meta['video_width']-uv[...,0]],axis=-1)

def frame(clip,t):
    cap=cv2.VideoCapture(str(clip['path']))
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(t))
    ok,f=cap.read();cap.release()
    if not ok: raise RuntimeError('Cannot decode selected frame')
    return cv2.cvtColor(f,cv2.COLOR_BGR2RGB)

def load_clips():
    clips=[]
    for path in sorted(BASE.rglob('*.mp4')):
        meta=json.loads(path.with_suffix('.json').read_text())
        raw=np.load(path.with_suffix('.npy'),allow_pickle=False)
        coco=np.load(path.with_name(path.stem+'_coco.npy'),allow_pickle=False)
        h=np.load(path.with_name(path.stem+'_h36m.npy'),allow_pickle=False)
        marker_names=meta['keypoint_name']
        rig=RIG['COCO_RM' if meta['type']=='rm' else 'COCO']
        mapped=np.stack([raw[:,[marker_names.index(n) for n in rig[str(j)]],:].mean(axis=1) if rig[str(j)] else np.full((len(raw),3),np.nan) for j in range(17)],axis=1)
        ears=raw[:,[marker_names.index('L_Tragion'),marker_names.index('R_Tragion')],:]
        head=ears.mean(axis=1)
        uv=rotate_uv(coco,meta)
        cap=cv2.VideoCapture(str(path));ok,img=cap.read()
        wh=[img.shape[1],img.shape[0]]
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
        finite=np.isfinite(coco).all(axis=-1)
        inframe=finite&(uv[...,0]>=0)&(uv[...,0]<wh[0])&(uv[...,1]>=0)&(uv[...,1]<wh[1])
        pelvis=h[:,0,:]
        speeds=np.linalg.norm(np.diff(h,axis=0),axis=-1)*fps/1000
        bone=np.stack([np.linalg.norm(mapped[:,a,:]-mapped[:,b,:],axis=-1) for a,b in EDGES],axis=1)
        projection_error=np.linalg.norm(project(mapped,meta,rotate=False)-coco,axis=-1)
        stats={
            'clip':str(path.relative_to(BASE)),'frames':len(raw),'video_frames':count,'video_fps':fps,'metadata_fps':meta['fps'],
            'decoded_width_height':wh,'metadata_width_height':[meta['video_width'],meta['video_height']],
            'rotation_ccw_90':meta.get('rotation_ccw_90',False),
            'raw_shape':list(raw.shape),'raw_dtype':str(raw.dtype),'coco_shape':list(coco.shape),'h36m_shape':list(h.shape),
            'raw_nonfinite_values':int((~np.isfinite(raw)).sum()),'coco_missing_by_joint':{NAMES[j]:int((~finite[:,j]).sum()) for j in range(17)},
            'body_out_of_frame_observations':int((~inframe[:,5:]).sum()),
            'ear_region_finite_frames':int(np.isfinite(ears).all(axis=(1,2)).sum()),
            'head_proxy_to_ear_midpoint_mm':{'median':float(np.median(np.linalg.norm(mapped[:,0]-head,axis=1))),'min':float(np.min(np.linalg.norm(mapped[:,0]-head,axis=1))),'max':float(np.max(np.linalg.norm(mapped[:,0]-head,axis=1)))},
            'stored_2d_vs_pinhole_reprojection_px':{'median':float(np.nanmedian(projection_error)),'max':float(np.nanmax(projection_error))},
            'max_joint_step_speed_m_per_s':float(np.max(speeds)),
            'bone_length_minmax_mm':{f'{NAMES[a]} to {NAMES[b]}':[float(bone[:,i].min()),float(bone[:,i].max())] for i,(a,b) in enumerate(EDGES)},
            'head_marker_indices':{n:marker_names.index(n) for n in ['LEAR','REAR','L_Tragion','R_Tragion','Nasion','Vertex'] if n in marker_names},
            'source_file':meta['source_file'],'source_range':[meta['source_start_frame'],meta['source_end_frame']],
        }
        if 'LEAR' in marker_names:
            stats['ear_alias_max_abs_difference_mm']=float(max(np.max(np.abs(ears[:,0]-raw[:,marker_names.index('LEAR')])),np.max(np.abs(ears[:,1]-raw[:,marker_names.index('REAR')]))))
        clip={'path':path,'meta':meta,'raw':raw,'coco':coco,'uv':uv,'h':h,'mapped':mapped,'head_uv':project(head,meta),'head3d':head,'stats':stats}
        clips.append(clip)
    return clips

def draw(ax,clip,t,crop=False,raw_rotation=False,head=True):
    image=frame(clip,t);ax.imshow(image)
    uv=clip['coco'][t] if raw_rotation else clip['uv'][t]
    for a,b in EDGES:
        if np.isfinite(uv[[a,b]]).all(): ax.plot(uv[[a,b],0],uv[[a,b],1],color='#00e5ff',lw=1.5,alpha=.95)
    ax.scatter(uv[5:,0],uv[5:,1],s=15,c='#00e5ff',edgecolors='black',linewidths=.3,zorder=3)
    if np.isfinite(uv[0]).all(): ax.scatter(*uv[0],s=40,c='#ffb000',edgecolors='black',linewidths=.5,zorder=4)
    if head and not raw_rotation:
        ax.scatter(*clip['head_uv'][t],s=55,marker='x',color='#ff4fbc',linewidths=2,zorder=5)
    if crop:
        good=clip['uv'][t,5:];lo=good.min(axis=0);hi=good.max(axis=0)
        lo=np.minimum(lo,clip['head_uv'][t]);hi=np.maximum(hi,clip['head_uv'][t])
        width=max(hi[0]-lo[0],150);height=max(hi[1]-lo[1],200)
        x0=max(0,lo[0]-.22*width);x1=min(image.shape[1],hi[0]+.22*width)
        y0=max(0,lo[1]-.15*height);y1=min(image.shape[0],hi[1]+.15*height)
        ax.set_xlim(x0,x1);ax.set_ylim(y1,y0)
    else:
        ax.set_xlim(0,image.shape[1]);ax.set_ylim(image.shape[0],0)
    ax.axis('off')

def main():
    clips=load_clips()
    (ROOT/'sample_audit.json').write_text(json.dumps({'scope':'Five selected clips; not a full-release audit','clips':[c['stats'] for c in clips]},indent=2))
    fig,axes=plt.subplots(len(clips),3,figsize=(15,14),layout='constrained')
    for row,c in enumerate(clips):
        for col,t in enumerate([0,len(c['raw'])//2,len(c['raw'])-1]):
            draw(axes[row,col],c,t,crop=True)
            axes[row,col].set_title(f"{c['path'].parent.name}/{c['path'].stem}\n{c['path'].parent.parent.name}, frame {t}",fontsize=10)
    fig.suptitle('Actual AP3D samples • cyan: supplied body labels • orange: supplied slot 0 • magenta: raw ear-region midpoint',fontsize=12)
    fig.savefig(OUT/'preview.png',dpi=120);plt.close(fig)
    for c in clips:
        print(json.dumps({k:v for k,v in c['stats'].items() if k not in ['bone_length_minmax_mm','coco_missing_by_joint']},indent=2))

if __name__=='__main__': main()
