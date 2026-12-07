"""Real-frame 2D pose overlays and slow-motion review clips for the crop trial."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/e10-review-matplotlib')
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import findfont
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE/'cache/crop_interpolation_trial_2026-12-01'
LEFT = '#00bddd'
RIGHT = '#e645ba'
HEAD = '#ffdc62'
EDGES = [(1,3,LEFT),(3,5,LEFT),(1,7,LEFT),(7,9,LEFT),(9,11,LEFT),
         (2,4,RIGHT),(4,6,RIGHT),(2,8,RIGHT),(8,10,RIGHT),(10,12,RIGHT),
         (1,2,'#ffffff'),(7,8,'#ffffff'),(0,1,HEAD),(0,2,HEAD)]


def load_data(result):
    sources = {c['video']: c for c in json.loads((HERE/'cache/failure_review_2026-12-01/review_manifest.json').read_text())['clips']}
    loaded = {}
    for record in result['clips']:
        name = record['video']
        with np.load(OUT/'poses'/Path(name).with_suffix('.npz'), allow_pickle=False) as d:
            data = {k: d[k].copy() for k in ['xy13','score13','person_boxes','interpolated_crop','image_size']}
        needed = sorted({i for gap in record['gaps'] for i in range(max(0,gap['first']-12), min(record['frames'],gap['last']+13))})
        needed_set = set(needed)
        frames = {}
        cap = cv2.VideoCapture(sources[name]['local_video'])
        for i in range(record['frames']):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError('Review video ended early')
            if i in needed_set:
                frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cap.release()
        boxes = data['person_boxes'][needed]
        lo, hi = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
        # A fixed display crop across each clip's reviewed interval. Expand
        # around boxes so outlying raw pose predictions remain visible.
        points = data['xy13'][needed].reshape(-1,2)
        lo, hi = np.minimum(lo, points.min(axis=0)), np.maximum(hi, points.max(axis=0))
        span = hi-lo
        pad = np.maximum(span*.18, [35,35])
        lo = np.maximum(0,lo-pad); hi = np.minimum(data['image_size'],hi+pad)
        loaded[name] = {**data, 'record':record, 'frames':frames,
                        'display_bounds': np.r_[np.floor(lo),np.ceil(hi)].astype(int).tolist()}
    return loaded


def panel(ax, data, frame, title):
    ax.imshow(data['frames'][frame])
    x0,y0,x1,y1 = data['display_bounds']
    xy = data['xy13'][frame]
    box = data['person_boxes'][frame]
    ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,
        edgecolor='#ffb000' if data['interpolated_crop'][frame] else '#e5e7eb',lw=1.5,ls='--'))
    for a,b,color in EDGES:
        ax.plot(xy[[a,b],0],xy[[a,b],1],color='#182230',lw=3,alpha=.7)
        ax.plot(xy[[a,b],0],xy[[a,b],1],color=color,lw=1.7)
    colors=[HEAD]+[LEFT if j%2 else RIGHT for j in range(1,13)]
    ax.scatter(xy[:,0],xy[:,1],s=17,c=colors,edgecolor='#182230',linewidth=.5,zorder=4)
    ax.set_xlim(x0,x1);ax.set_ylim(y1,y0);ax.axis('off')
    ax.set_title(title,fontsize=10,loc='left',pad=8)


def make_gif(name, data):
    bounds = data['display_bounds']
    x0,y0,x1,y1 = bounds
    width,height = x1-x0,y1-y0
    scale = min(560/width,440/height)
    w,h = round(width*scale),round(height*scale)
    font_path = findfont('DejaVu Sans')
    font = ImageFont.truetype(font_path,16)
    small = ImageFont.truetype(font_path,13)
    frames=[]
    for frame,rgb in sorted(data['frames'].items()):
        background=Image.new('RGB',(600,520),'#f7f8fa')
        photo=Image.fromarray(rgb).crop(bounds).resize((w,h),Image.Resampling.LANCZOS)
        ox,oy=(600-w)//2,65+(440-h)//2
        background.paste(photo,(ox,oy))
        draw=ImageDraw.Draw(background)
        repaired=bool(data['interpolated_crop'][frame])
        draw.text((16,9),Path(name).stem,fill='#182230',font=font)
        draw.text((16,33),f'Frame {frame} | '+('INTERPOLATED CROP' if repaired else 'Observed detector crop')+' | 6x slower',
                  fill='#a35f00' if repaired else '#344054',font=small)
        xy=(data['xy13'][frame]-[x0,y0])*scale+[ox,oy]
        box=(data['person_boxes'][frame]-[x0,y0,x0,y0])*scale+[ox,oy,ox,oy]
        draw.rectangle(tuple(box),outline='#ffb000' if repaired else '#eeeeee',width=2)
        for a,b,color in EDGES:
            points=[tuple(xy[a]),tuple(xy[b])]
            draw.line(points,fill='#182230',width=5)
            draw.line(points,fill=color,width=3)
        for j,(x,y) in enumerate(xy):
            color=HEAD if j==0 else LEFT if j%2 else RIGHT
            draw.ellipse((x-3,y-3,x+3,y+3),fill=color,outline='#182230',width=1)
        frames.append(background)
    dest=OUT/'animations'/Path(name).parent/(Path(name).stem+'.gif')
    dest.parent.mkdir(parents=True,exist_ok=True)
    frames[0].save(dest,save_all=True,append_images=frames[1:],duration=100,loop=0,optimize=False)
    return str(dest)


def main():
    result=json.loads((HERE/'results/crop_interpolation_trial_2026_12_01.json').read_text())
    if result['status']!='completed_review_pending':
        raise RuntimeError('Wait for completed inference')
    data=load_data(result)
    plt.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'#f7f8fa','text.color':'#182230'})
    representatives=[]; all_frames=[]
    for c in result['clips']:
        for gap in c['gaps']:
            representatives.append((c['video'],(gap['first']+gap['last'])//2,gap))
            all_frames.extend((c['video'],i,gap) for i in range(gap['first'],gap['last']+1))
    fig,axes=plt.subplots(3,3,figsize=(13.5,13.7),layout='constrained')
    for n,(ax,(name,frame,gap)) in enumerate(zip(axes.flat,representatives),1):
        split=name.split('/')[1].replace('_set','')
        panel(ax,data[name],frame,f"{n}  {Path(name).stem} [{split}]\nFrame {frame} · gap {gap['first']}–{gap['last']}")
    fig.suptitle('Recovered 2D poses · one midpoint frame from each of nine gaps\nDashed amber: interpolated box · cyan/magenta: left/right limbs · yellow: ear-midpoint head',fontsize=14)
    fig.savefig(OUT/'recovered_pose_overview.png',dpi=130);plt.close(fig)
    for page,offset in enumerate(range(0,len(all_frames),12),1):
        fig,axes=plt.subplots(3,4,figsize=(15.5,12.8),layout='constrained')
        for ax,(name,frame,gap) in zip(axes.flat,all_frames[offset:offset+12]):
            panel(ax,data[name],frame,f"{Path(name).stem}\nFrame {frame} · interpolated crop")
        fig.suptitle(f'All recovered frames · {offset+1}–{min(offset+12,len(all_frames))} of {len(all_frames)}\nRaw frozen ViTPose predictions; no joint interpolation or smoothing',fontsize=15)
        fig.savefig(OUT/f'all_recovered_frames_{page}.png',dpi=125);plt.close(fig)
    animations={name:make_gif(name,d) for name,d in data.items()}
    # Explicit before / repaired / after panels at the most demanding eight-frame gap.
    longest=max(representatives,key=lambda r:r[2]['frames'])
    name,middle,gap=longest
    fig,axes=plt.subplots(1,3,figsize=(13,4.8),layout='constrained')
    for ax,frame,kind in zip(axes,[gap['left'],middle,gap['right']],['Before: observed box','Recovered: interpolated box','After: observed box']):
        panel(ax,data[name],frame,f'{kind}\nFrame {frame}')
    fig.suptitle(f'Longest gap: {Path(name).stem} · {gap["frames"]} frames / {gap["frames"]/60:.3f} seconds',fontsize=15)
    fig.savefig(OUT/'longest_gap_context.png',dpi=130);plt.close(fig)
    (OUT/'visual_review_manifest.json').write_text(json.dumps({'representative_selection':'Fixed midpoint of every gap, not selected by visual quality',
        'all_repaired_frames_shown':len(all_frames),'animations':animations,
        'display_bounds':{n:d['display_bounds'] for n,d in data.items()},'training_data_changed':False},indent=2)+'\n')
    print(json.dumps({'recovered_frames_shown':len(all_frames),'gap_representatives':len(representatives),'animations':len(animations)}))


if __name__=='__main__':
    main()
