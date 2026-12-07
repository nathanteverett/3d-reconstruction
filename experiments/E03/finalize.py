"""Finalize aggregate W&B reporting after local media verification; upload no footage."""
import os
from pathlib import Path
from evaluate import HERE, CACHE, read, save, sha


def main():
    result=read(HERE/'results/evaluation.json');summary=read(HERE/'results/summary.json')
    metadata=read(HERE/'results/run.json');config=read(HERE/'config.json')
    media=read(CACHE/'media_manifest.json')
    if len(media)!=len(result['cases']):raise ValueError('Missing comparison media')
    public_media=[]
    for m in media:
        if sha(m['video'])!=m['video_sha256']:raise ValueError('Video hash changed')
        public_media.append({k:m[k] for k in ['case_id','video_sha256','frames','fps','duration_seconds','source_frames']})
    save(HERE/'results/media_verification.json',{'all_videos_decoded':True,'videos':public_media,
        'footage_uploaded':False,'media_source_sha256':sha(HERE/'media.py')})
    os.environ['MPLCONFIGDIR']=str(HERE.parents[1]/'.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from media import COLORS,TITLES
    from filters import CONDITIONS
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,key,title,unit in zip(axes,['coordinate_rmse_mm','velocity_coordinate_rmse_mm_s'],
            ['Position error','Velocity error'],['Coordinate RMSE (mm)','Coordinate RMSE (mm/s)']):
        values=[summary['conditions'][n][key] for n in CONDITIONS]
        bars=ax.bar([TITLES[n].replace(' ONLY','') for n in CONDITIONS],values,color=[COLORS[n] for n in CONDITIONS],width=.6)
        ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=10)
        ax.axhline(values[0],color='#46586a',ls='--',lw=1,alpha=.5)
        ax.set(title=title,ylabel=unit,ylim=(0,max(values)*1.16));ax.spines[['top','right']].set_visible(False)
        ax.tick_params(axis='x',labelsize=8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('E03 · six selected validation clips · lower is better',fontsize=14,weight='bold')
    fig.supxlabel('One fixed recipe; no tuning or retraining. Selected cases are not full-validation performance.',fontsize=9)
    fig.savefig(HERE/'results/comparison.png',dpi=150);plt.close(fig)
    os.environ['WANDB_BASE_URL']=config['wandb_base_url']
    import wandb
    run=wandb.init(entity=config['wandb_entity'],project=config['wandb_project'],id=metadata['run_id'],resume='must',dir=str(HERE))
    table=wandb.Table(columns=['condition','position_rmse_mm','velocity_rmse_mm_s','p95_joint_error_mm'])
    for name,values in summary['conditions'].items():
        table.add_data(name,values['coordinate_rmse_mm'],values['velocity_coordinate_rmse_mm_s'],values['p95_joint_error_mm'])
        for k,v in values.items():run.summary[f'selected_validation/{name}/{k}']=v
    run.log({'aggregate_comparison':table,
        'position_comparison':wandb.plot.bar(table,'condition','position_rmse_mm',title='E03 selected validation — position RMSE'),
        'velocity_comparison':wandb.plot.bar(table,'condition','velocity_rmse_mm_s',title='E03 selected validation — velocity RMSE'),
        'comparison_chart':wandb.Image(str(HERE/'results/comparison.png'))})
    artifact=wandb.Artifact('e03-filter-pilot-results',type='inference-ablation-results')
    for relative in ['REPORT.md','PLAN.md','plan_revisions/01_executed.md','summarize.py','finalize.py',
        'results/evaluation.json','results/summary.json','results/verification.json','results/media_verification.json','results/comparison.png']:
        artifact.add_file(str(HERE/relative),name=relative)
    saved=run.log_artifact(artifact);saved.wait(timeout=90)
    run.summary.update({'status':'completed','comparison_videos_local':len(media),'training_performed':False,
        'tuning_performed':False,'filter_adopted':False,'cloud_spend_usd':0,'results_artifact':saved.qualified_name})
    run.finish()
    metadata.update(status='completed',results_artifact=saved.qualified_name)
    save(HERE/'results/run.json',metadata)
    # Read back the committed artifact and run status, without downloading private data.
    api=wandb.Api();remote=api.artifact(saved.qualified_name)
    saved_run=api.run(f"{config['wandb_entity']}/{config['wandb_project']}/{metadata['run_id']}")
    save(HERE/'results/wandb_verification.json',{'artifact':saved.qualified_name,
        'artifact_state':str(remote.state),'run_state':saved_run.state,'run_status':saved_run.summary.get('status')})
    print(metadata)


if __name__=='__main__':main()
