"""Wait for E04, then compare frozen checkpoints on identical personal inputs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'src/reconstruction/model.py').exists())
E04=HERE.parent
BASE=ROOT/'experiments/E02'
INPUT=BASE/'cache/personal_IMG_6066'
OUT=E04/'cache/personal_comparison'
SOURCE=ROOT/'IMG_6066.MOV'
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(E04))

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reconstruction.model import Reconstructor
from evaluate_final import predict

EDGES=[(0,1),(0,2),(1,2),(1,3),(3,5),(2,4),(4,6),(1,7),(2,8),(7,8),(7,9),(9,11),(8,10),(10,12)]
COLORS={'E02':'#2765ad','E04':'#b25d13'}
EVENTS=[(744,745),(756,757),(895,896)]


def read(path):return json.loads(Path(path).read_text())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def status(phase,**values):
    data={'phase':phase,'pid':os.getpid(),'updated_at_unix':time.time(),**values}
    save(OUT/'status.json',data);print(json.dumps(data),flush=True)


def wait_for_training():
    began=time.monotonic();last=None
    while True:
        launch=read(E04/'training_run.json');pipeline=read(E04/'pipeline_status.json')
        current=read(E04/'runs'/launch['id']/'status.json')
        if launch['status']=='completed' and pipeline['phase']=='completed':
            verified=read(E04/'runs'/launch['id']/'wandb_verification.json')
            if verified['status']!='completed' or verified['artifact_state']!='COMMITTED':
                raise ValueError('E04 completion provenance is not verified')
            return launch
        if launch['status']!='running' and launch['status']!='completed':
            raise RuntimeError('E04 stopped before successful completion; demo not launched')
        if pipeline['phase']=='needs_attention':raise RuntimeError('E04 pipeline needs attention; demo not launched')
        try:os.kill(pipeline['pid'],0)
        except ProcessLookupError:raise RuntimeError('E04 coordinator exited before completion')
        if time.monotonic()-began>12*3600:raise TimeoutError('E04 was not completed within the bounded wait')
        marker=(current['phase'],current['epoch'])
        status('waiting_for_E04',training_phase=current['phase'],training_update=current['update'],
               completed_epochs=current['epoch'],training_run=launch['id']) if marker!=last else None
        last=marker
        time.sleep(30)


def load_inputs():
    manifest=read(INPUT/'frontend_manifest.json');summary=read(INPUT/'summary.json')
    if sha(SOURCE)!=manifest['source_sha256'] or sha(INPUT/'frontend.npz')!=manifest['cache_sha256']:
        raise ValueError('Original video/detector cache identity changed')
    if summary['source_sha256']!=manifest['source_sha256']:raise ValueError('Baseline source mismatch')
    with np.load(INPUT/'frontend.npz',allow_pickle=False) as stored:f={k:stored[k].copy() for k in stored.files}
    with np.load(INPUT/'reconstruction.npz',allow_pickle=False) as stored:old={k:stored[k].copy() for k in stored.files}
    if not np.isfinite(f['x']).all() or f['x'].shape!=(898,13,3):raise ValueError('Unexpected personal inputs')
    np.testing.assert_array_equal(f['timestamps'],old['timestamps'])
    if not np.all(old['coverage']>0):raise ValueError('Personal baseline has uncovered frames')
    xy=(f['x'][...,:2]+[1,f['image_size'][1]/f['image_size'][0]])*f['image_size'][0]/2
    np.testing.assert_allclose(xy,f['xy13'],atol=.001,rtol=0)
    return f,old,{'source_sha256':manifest['source_sha256'],'frontend_sha256':sha(INPUT/'frontend.npz'),
                  'original_reconstruction_sha256':sha(INPUT/'reconstruction.npz')}


def describe(values):
    v=np.asarray(values,dtype=np.float64)
    return {'mean':float(v.mean()),'median':float(np.median(v)),'p95':float(np.percentile(v,95)),
            'p99':float(np.percentile(v,99)),'maximum':float(v.max())}


def diagnostics(f,predictions):
    t=f['timestamps'];dt=np.diff(t);result={}
    for name,pred in predictions.items():
        delta=np.diff(pred,axis=0);v=delta/dt[:,None,None]
        a=np.diff(v,axis=0)/((dt[1:]+dt[:-1])/2)[:,None,None]
        result[name]={'joint_step_mm':describe(np.linalg.norm(delta,axis=-1)*1000),
                      'joint_speed_m_s':describe(np.linalg.norm(v,axis=-1)),
                      'joint_acceleration_m_s2':describe(np.linalg.norm(a,axis=-1))}
    events=[]
    for before,after in EVENTS:
        joint=11 if before==895 else 5
        events.append({'time_before_s':float(t[before]),'time_after_s':float(t[after]),
            'joint':'left_ankle' if joint==11 else 'left_wrist',
            'input_step_px':float(np.linalg.norm(f['xy13'][after,joint]-f['xy13'][before,joint])),
            'predicted_step_mm':{name:float(np.linalg.norm(pred[after,joint]-pred[before,joint])*1000) for name,pred in predictions.items()}})
    return {'whole_clip':result,'fixed_events':events,'accuracy_available':False,
            'interpretation':'Predicted movement, not reference error. A smaller change can suppress a false jump or real motion.'}


def create_scene(f,predictions,epochs,layout=False):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'#f6f8fb',
        'axes.facecolor':'#f6f8fb','text.color':'#17243b','axes.labelcolor':'#526079'})
    fig=plt.figure(figsize=(16,9),dpi=120)
    grid=fig.add_gridspec(2,3,left=.045,right=.975,top=.86,bottom=.12,height_ratios=[3.25,1],wspace=.22,hspace=.34)
    ax=fig.add_subplot(grid[0,0]);ax.axis('off');w,h=map(int,f['image_size'])
    im=ax.imshow(np.zeros((h,w,3),np.uint8));ax.set_title('VIDEO + SAME ORIGINAL 2D INPUT')
    lines2=[ax.plot([],[],color='#00bfa6',lw=1.4,marker='o',ms=2.5)[0] for _ in EDGES]
    wrist2=ax.plot([],[],marker='o',ms=8,mfc='none',mec='#d62648',mew=1.8,ls='')[0]
    allposes=np.concatenate(list(predictions.values()),axis=0);display=allposes[:,:,[0,2,1]].copy();display[:,:,2]*=-1
    low=np.minimum(display.min(axis=(0,1))-.08,[-.75,-.75,-1.0]);high=np.maximum(display.max(axis=(0,1))+.08,[.75,.75,1.0])
    artists={}
    for col,name in enumerate(['E02','E04'],1):
        ax3=fig.add_subplot(grid[0,col],projection='3d')
        ax3.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),zlim=(low[2],high[2]),xlabel='camera x (m)',ylabel='depth (m)',zlabel='up (m)')
        ax3.set_box_aspect(high-low);ax3.view_init(elev=12,azim=-70);ax3.tick_params(labelsize=8,pad=0)
        subtitle='baseline' if name=='E02' else 'occlusion training'
        ax3.set_title(f'{name} · {subtitle}\nselected epoch {epochs[name]}',color=COLORS[name],weight='bold',pad=12)
        lines=[ax3.plot([],[],[],color=COLORS[name],lw=2.5,marker='o',ms=3.2)[0] for _ in EDGES]
        wrist=ax3.plot([],[],[],marker='o',ms=8,mfc='none',mec='#d62648',mew=1.8,ls='')[0]
        artists[name]=(lines,wrist)
    t=f['timestamps'];charts=[fig.add_subplot(grid[1,i]) for i in range(3)]
    charts[0].plot(t[1:],np.linalg.norm(np.diff(f['xy13'][:,5],axis=0),axis=-1),color='#008f7a',lw=1)
    charts[0].set(title='2D input · left-wrist step',ylabel='pixels / frame')
    for name,pred in predictions.items():
        step=np.linalg.norm(np.diff(pred,axis=0),axis=-1)*1000
        charts[1].plot(t[1:],step[:,5],color=COLORS[name],lw=1,label=name)
        charts[2].plot(t[1:],step.max(axis=1),color=COLORS[name],lw=1,label=name)
    charts[1].set(title='3D output · left-wrist step',ylabel='mm / frame')
    charts[2].set(title='3D output · largest joint step',ylabel='mm / frame')
    for chart in charts:
        chart.set(xlim=(0,t[-1]),ylim=(0,None),xlabel='Source time (seconds)');chart.grid(alpha=.15)
        chart.spines[['top','right']].set_visible(False)
    charts[1].legend(frameon=False,fontsize=8);charts[2].legend(frameon=False,fontsize=8)
    cursors=[chart.axvline(0,color='#d62648',lw=1.3) for chart in charts]
    fig.suptitle('LAYOUT CHECK · E04 not inferred' if layout else 'IMG_6066  /  E02 vs E04',x=.045,ha='left',y=.97,fontsize=21,weight='bold')
    fig.text(.045,.918,'Identical raw 2D inputs · fixed 27-frame models · no added interpolation or smoothing',fontsize=11)
    stamp=fig.text(.975,.918,'',ha='right',fontsize=11,weight='bold')
    fig.text(.045,.045,'No reference 3D: these curves show movement, not accuracy. Red rings highlight the left wrist.',fontsize=10,color='#855816')
    fig.text(.045,.023,'Same fixed 3D axes and camera · every source frame retained · hip-relative coordinates',fontsize=10,color='#526079')
    def update(frame,rgb):
        im.set_data(rgb)
        for edge,line in zip(EDGES,lines2):
            xy=f['xy13'][frame,list(edge)];line.set_data(xy[:,0],xy[:,1])
        wrist2.set_data([f['xy13'][frame,5,0]],[f['xy13'][frame,5,1]])
        for name,(lines,wrist) in artists.items():
            pred=predictions[name][frame]
            for edge,line in zip(EDGES,lines):
                v=pred[list(edge)];line.set_data_3d(v[:,0],v[:,2],-v[:,1])
            v=pred[5];wrist.set_data_3d([v[0]],[v[2]],[-v[1]])
        for cursor in cursors:cursor.set_xdata([t[frame],t[frame]])
        stamp.set_text(f'{t[frame]:.3f} / {t[-1]:.3f} s')
        fig.canvas.draw()
        return cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[...,:3],cv2.COLOR_RGB2BGR)
    return fig,update


def verify_video(path,frames,fps):
    cap=cv2.VideoCapture(str(path));count=0;observed_fps=float(cap.get(cv2.CAP_PROP_FPS))
    while cap.read()[0]:count+=1
    cap.release()
    if count!=frames or abs(observed_fps-fps)>.02:raise ValueError('Encoded video frame count/rate mismatch')
    return {'frames':count,'fps':observed_fps,'seconds':count/observed_fps,'sha256':sha(path)}


def render(f,predictions,epochs):
    fig,update=create_scene(f,predictions,epochs);fig.canvas.draw();size=fig.canvas.get_width_height()
    fps=float(f['fps']);full=OUT/'IMG_6066_E02_vs_E04.mp4';slow=OUT/'IMG_6066_jumps_half_speed.mp4'
    writers=[cv2.VideoWriter(str(full),cv2.VideoWriter_fourcc(*'avc1'),fps,size),
             cv2.VideoWriter(str(slow),cv2.VideoWriter_fourcc(*'avc1'),fps/2,size)]
    if not all(w.isOpened() for w in writers):raise RuntimeError('H.264 video writer unavailable')
    cap=cv2.VideoCapture(str(SOURCE));tail=0
    began=time.monotonic()
    try:
        for i,t in enumerate(f['timestamps']):
            ok,bgr=cap.read()
            if not ok or (bgr.shape[1],bgr.shape[0])!=tuple(f['image_size']):raise ValueError('Decoded frame mismatch')
            canvas=update(i,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));writers[0].write(canvas)
            if t>=24:
                writers[1].write(canvas);tail+=1
            if i in [745,757,896]:fig.savefig(OUT/f'comparison_frame_{i}.png',dpi=120)
            if (i+1)%100==0 or i+1==len(f['timestamps']):status('rendering',frames=i+1,total=len(f['timestamps']),elapsed_seconds=time.monotonic()-began)
        if cap.read()[0]:raise ValueError('Source contains extra frames')
    finally:
        cap.release()
        for writer in writers:writer.release()
        plt.close(fig)
    return {'full':verify_video(full,len(f['timestamps']),fps),'half_speed_ending':verify_video(slow,tail,fps/2),
            'render_seconds':time.monotonic()-began,'full_video':str(full),'ending_video':str(slow)}


def infer(f,old,launch):
    if not torch.backends.mps.is_available():raise RuntimeError('Mac GPU unavailable')
    torch.set_num_threads(4)
    paths={'E02':BASE/'runs/ba9b8d61/best.pt','E04':E04/'runs'/launch['id']/'best.pt'}
    identity={};predictions={};epochs={}
    for name,path in paths.items():
        saved=torch.load(path,map_location='cpu',weights_only=False);config=saved['config']
        expected=read(BASE/'results/run_1_completion_verification.json')['files']['best.pt']['sha256'] if name=='E02' else None
        if expected and sha(path)!=expected:raise ValueError('E02 checkpoint changed')
        key='src/reconstruction/model.py' if name=='E02' else 'frozen/model.py'
        if sha(ROOT/'src/reconstruction/model.py')!=saved['provenance']['source_sha256'][key]:raise ValueError('Model source changed')
        if name=='E04':
            for relative,digest in saved['provenance']['source_sha256'].items():
                candidate=ROOT/'src/reconstruction/model.py' if relative=='frozen/model.py' else (BASE/relative.removeprefix('frozen/') if relative.startswith('frozen/') else E04/relative)
                if sha(candidate)!=digest:raise ValueError('E04 executed source changed')
        args={k:config[k] for k in ['context','joints','width','heads','blocks','ffn_expansion']}
        if args!={'context':27,'joints':13,'width':128,'heads':4,'blocks':4,'ffn_expansion':4}:raise ValueError('Unexpected architecture')
        model=Reconstructor(**args);model.load_state_dict(saved['model']);model.eval().requires_grad_(False).to('mps')
        status('inference',model=name)
        predictions[name]=predict(model,f['x'],32)
        epochs[name]=int(saved['state']['best_epoch']);identity[name]={'checkpoint_sha256':sha(path),'epoch':epochs[name]}
        del model;torch.mps.empty_cache()
    delta=float(np.max(np.abs(predictions['E02']-old['prediction'])))
    if delta>1e-6:raise ValueError('E02 does not reproduce the original demo')
    selected=read(E04/'runs'/launch['id']/'results.json')['best_epoch']
    if selected!=epochs['E04']:raise ValueError('E04 is not the validation-selected checkpoint')
    np.savez_compressed(OUT/'predictions.npz',E02=predictions['E02'],E04=predictions['E04'],timestamps=f['timestamps'])
    return predictions,epochs,identity,delta


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--layout-check',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.layout_check:
        f,old,_=load_inputs();fig,update=create_scene(f,{'E02':old['prediction'],'E04':old['prediction']},{'E02':5,'E04':'pending'},True)
        cap=cv2.VideoCapture(str(SOURCE));cap.set(cv2.CAP_PROP_POS_FRAMES,757);ok,bgr=cap.read();cap.release()
        if not ok:raise ValueError('Layout frame unavailable')
        began=time.monotonic();update(757,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));fig.savefig(OUT/'layout_check.png',dpi=120);plt.close(fig)
        print(json.dumps({'layout_check':str(OUT/'layout_check.png'),'frame_render_seconds':time.monotonic()-began,'training_or_E04_inference':False}));return
    if (OUT/'completion.json').exists():raise ValueError('Comparison already complete')
    lock=(OUT/'job.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        launch=wait_for_training();f,old,input_identity=load_inputs()
        config=read(E04/'config.json');os.environ['WANDB_BASE_URL']=config['wandb_base_url']
        import wandb
        with wandb.init(entity=config['wandb_entity'],project=config['wandb_project'],group='E04',
                       id=uuid.uuid4().hex[:8],resume='never',job_type='personal-video-comparison',
                       name='E04 vs E02 — personal motion comparison',dir=str(OUT),
                       config={'context':27,'input_treatment':'identical_original_detections','training':False,'reference_3d':False},
                       settings=wandb.Settings(disable_git=True,init_timeout=90)) as run:
            save(OUT/'run.json',{'id':run.id,'url':run.url,'status':'running'})
            plan=wandb.Artifact('e04-personal-comparison-inputs',type='evaluation-provenance')
            for name in ['PLAN.md','compare.py']:plan.add_file(str(HERE/name),name=name)
            provenance={**input_identity,'script_sha256':sha(__file__),'plan_sha256':sha(HERE/'PLAN.md')}
            save(OUT/'input_identity.json',provenance);plan.add_file(str(OUT/'input_identity.json'),name='input_identity.json')
            saved=run.log_artifact(plan);saved.wait(timeout=90)
            run.use_artifact(launch['results_artifact']);run.use_artifact('nathanteverett/3d-reconstruction/e10-full-data-run-1-results:v0')
            predictions,epochs,identity,delta=infer(f,old,launch)
            result={'status':'inference_complete','frames':len(f['x']),'checkpoints':identity,'input_identity':input_identity,
                    'E02_reproduction_max_difference_m':delta,'motion_diagnostics':diagnostics(f,predictions)}
            save(OUT/'comparison.json',result)
            media=render(f,predictions,epochs)
            for name,expected in [('source_sha256',sha(SOURCE)),('frontend_sha256',sha(INPUT/'frontend.npz'))]:
                if input_identity[name]!=expected:raise ValueError('Input changed during comparison')
            result.update(status='completed',media_verification={k:v for k,v in media.items() if not k.endswith('video')},
                          url=run.url,training_performed=False,accuracy_available=False)
            save(OUT/'comparison.json',result);save(OUT/'media_manifest.json',media)
            lines=['# E04 vs E02 — personal video','',f"Same original 2D observations; E02 epoch {epochs['E02']} vs E04 epoch {epochs['E04']}. No added filter or interpolation.",'',
                   '| Source time | Joint | E02 predicted step | E04 predicted step |','| --- | --- | ---: | ---: |']
            for event in result['motion_diagnostics']['fixed_events']:
                v=event['predicted_step_mm'];lines.append(f"| {event['time_before_s']:.3f}–{event['time_after_s']:.3f} s | {event['joint'].replace('_',' ')} | {v['E02']:.1f} mm | {v['E04']:.1f} mm |")
            lines+=['','These are predicted displacements, not accuracy. Less movement can suppress an artifact or real motion. The ending includes joints outside the image. Review both videos before interpreting the change.','',
                    f"[Full comparison]({media['full_video']}) · [Ending at half speed]({media['ending_video']})",'',f'[W&B aggregate record]({run.url})']
            (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
            for name,metrics in result['motion_diagnostics']['whole_clip'].items():
                for family,values in metrics.items():
                    for k,v in values.items():run.summary['motion/'+name+'/'+family+'/'+k]=v
            artifact=wandb.Artifact('e04-personal-comparison-results',type='aggregate-motion-diagnostics')
            artifact.add_file(str(OUT/'comparison.json'),name='comparison.json')
            saved=run.log_artifact(artifact);saved.wait(timeout=90)
            completion={'status':'completed','url':run.url,'artifact':saved.qualified_name,'full_video':media['full_video'],'ending_video':media['ending_video']}
            run.summary.update({'status':'completed','accuracy_available':False,'results_artifact':saved.qualified_name,'media_kept_local':True})
            save(OUT/'completion.json',completion);save(OUT/'run.json',completion);status('completed',**{k:v for k,v in completion.items() if k!='status'})
    except BaseException as error:
        status('needs_attention',error=f'{type(error).__name__}: {error}')
        raise


if __name__=='__main__':main()
