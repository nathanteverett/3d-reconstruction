"""Report and publish verified full-validation aggregates; no inference or tuning."""
import os
import time
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run import RESULTS,CACHE,E03,ROOT,CONDITIONS,read,save,sha
import numpy as np

COLORS={'control':'#46586a','kalman':'#1766d6','gate':'#bc6811','both':'#128074'}
LABELS={'control':'Control','kalman':'Kalman','gate':'Gate','both':'Both'}


def plots(result):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for row,(key,label) in enumerate([('coordinate_rmse','Coordinate RMSE'),('joint_error_sd','Joint-error SD')]):
        for col,(family,title,unit) in enumerate([('position_mm','Position','mm'),('velocity_mm_s','Velocity','mm/s')]):
            ax=axes[row,col];values=[result['conditions'][n][family][key] for n in CONDITIONS]
            bars=ax.bar([LABELS[n] for n in CONDITIONS],values,color=[COLORS[n] for n in CONDITIONS],width=.6)
            ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
            ax.axhline(values[0],ls='--',lw=1,color=COLORS['control'],alpha=.5)
            ax.set(title=f'{title} · {label}',ylabel=unit,ylim=(0,max(values)*1.18))
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle(f"E03 · complete validation · {result['clips']:,} clips / {result['frames']:,} frames",fontsize=15,weight='bold')
    fig.supxlabel('Lower is better. Unchanged filter settings and frozen E02; no tuning or retraining.',fontsize=10)
    fig.savefig(RESULTS/'comparison.png',dpi=145);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    q=np.asarray(result['plot_quantiles']['percentiles']);mask=q<=99.9
    for ax,family,title,unit in zip(axes,['position_mm','velocity_mm_s'],['Position error tail','Velocity error tail'],['Joint error (mm)','Joint velocity error (mm/s)']):
        for name in CONDITIONS:
            x=np.asarray(result['plot_quantiles'][family][name])
            ax.plot(x[mask],100-q[mask],color=COLORS[name],label=LABELS[name],lw=1.6)
        ax.set(yscale='log',ylim=(.1,100),xlabel=unit,ylabel='Observations above error (%)',title=title)
        ax.set_yticks([.1,1,10,100],labels=['0.1','1','10','100'])
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.legend(frameon=False)
    fig.suptitle('E03 · complete validation error tails',fontsize=15,weight='bold')
    fig.supxlabel('Empirical quantile curves through P99.9. Correlated frames/joints; no independence or significance claim.',fontsize=9)
    fig.savefig(RESULTS/'error_tails.png',dpi=145);plt.close(fig)
    actions=list(result['per_action']);treatments=['kalman','gate','both']
    fig,axes=plt.subplots(1,2,figsize=(11,8),layout='constrained')
    for ax,family,title in zip(axes,['position_mm','velocity_mm_s'],['Position RMSE change (%)','Velocity RMSE change (%)']):
        array=np.array([[100*(result['per_action'][a][n][family]['coordinate_rmse']/result['per_action'][a]['control'][family]['coordinate_rmse']-1) for n in treatments] for a in actions])
        bound=max(1,float(abs(array).max()))
        im=ax.imshow(array,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
        ax.set_xticks(range(3),labels=[LABELS[n] for n in treatments]);ax.set_yticks(range(len(actions)),labels=[a.replace('_',' ') for a in actions]);ax.set_title(title)
        for i in range(len(actions)):
            for j in range(3):ax.text(j,i,f'{array[i,j]:+.1f}',ha='center',va='center',fontsize=8,color='white' if abs(array[i,j])>.65*bound else '#17243b')
        fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle('E03 · movement breakdown against the unchanged control',fontsize=14,weight='bold')
    fig.supxlabel('Blue = lower error; red = higher error. Color scales differ between position and velocity.',fontsize=9)
    fig.savefig(RESULTS/'movement_changes.png',dpi=145);plt.close(fig)


def write_report(result):
    overall=result['conditions'];verification=read(RESULTS/'verification.json');run=read(RESULTS/'run.json')
    lines=['# E03 — Full-validation results','',
        f"Completed all **{result['clips']:,} clips / {result['frames']:,} frames / {result['recording_groups']} supplied recording groups** with the original four conditions. No training, tuning, training-set evaluation or test evaluation.",'',
        '**Finding:** every filtered condition worsens pooled position/velocity RMSE and error SD. Position RMSE also worsens in all 18 movement categories. The selected pilot\'s velocity/spread improvement does not hold across full validation. Keep the control as the reference; these results do not support adopting the current filter settings.','',
        '| Condition | Position RMSE (mm) ↓ | Velocity RMSE (mm/s) ↓ | Position error SD (mm) | Velocity error SD (mm/s) |',
        '| --- | ---: | ---: | ---: | ---: |']
    for name in CONDITIONS:
        p=overall[name]['position_mm'];v=overall[name]['velocity_mm_s']
        lines.append(f"| {LABELS[name]} | {p['coordinate_rmse']:.2f} | {v['coordinate_rmse']:.2f} | {p['joint_error_sd']:.2f} | {v['joint_error_sd']:.2f} |")
    lines+=['','SD describes Euclidean joint-error magnitudes; RMSE is per coordinate. Neither is the variation of actual motion.','',
        '| Condition | Position P99 (mm) | Velocity P99 (mm/s) | Position mean (mm) | Velocity mean (mm/s) |',
        '| --- | ---: | ---: | ---: | ---: |']
    for name in CONDITIONS:
        p=overall[name]['position_mm'];v=overall[name]['velocity_mm_s']
        lines.append(f"| {LABELS[name]} | {p['p99_joint_error']:.2f} | {v['p99_joint_error']:.2f} | {p['mean_joint_error']:.2f} | {v['mean_joint_error']:.2f} |")
    lines+=['','Changes against control:','']
    for name in CONDITIONS[1:]:
        def delta(family,key):return 100*(overall[name][family][key]/overall['control'][family][key]-1)
        comparisons=result['paired_comparisons'][name]
        lines.append(f"- **{LABELS[name]}:** position RMSE {delta('position_mm','coordinate_rmse'):+.2f}%; velocity RMSE {delta('velocity_mm_s','coordinate_rmse'):+.2f}%; velocity SD {delta('velocity_mm_s','joint_error_sd'):+.2f}%; velocity P99 {delta('velocity_mm_s','p99_joint_error'):+.2f}%. Position RMSE improved in {comparisons['position_mm_groups']['improved']}/{result['recording_groups']} groups; velocity RMSE in {comparisons['velocity_mm_s_groups']['improved']}/{result['recording_groups']}.")
    tails=result['paired_velocity_tail_mm_s']
    reduction=100*(1-tails['both']['mean_error_on_baseline_tail']/tails['control']['mean_error_on_baseline_tail'])
    lines+=['',f"**Why inspect the whole distribution:** both filters reduce mean velocity error on the control's fixed worst 1% by {reduction:.1f}%, but the fraction above the original P99 threshold rises from 1.00% to {100*tails['both']['fraction_above_baseline_p99']:.2f}%. Fixing some existing outliers is outweighed by regressions elsewhere. The mean error on the control's worst 1% position observations increases under every treatment."]
    lines+=['',f"Gate replaced {result['gate']['rejected_joint_frames']:,}/{result['gate']['input_joint_frames']:,} joint observations ({100*result['gate']['rejected_fraction']:.2f}%), with {result['gate']['forced_resets']:,} forced resets. Both gated conditions use the same decisions.",'',
        f"**Verification:** the control reproduces E02's 50.121564 mm validation RMSE (absolute difference {verification['baseline_absolute_difference_mm']:.3g} mm). All six overlapping pilot cases reproduce their inputs and predictions. All requested clips are accounted for; weights, filter settings and inference code are unchanged. Evaluation/aggregation elapsed time in the completing process was {result['elapsed_seconds_this_process']/60:.1f} minutes, excluding startup, benchmark and final report upload. Cloud spend: $0.",'',
        'These are paired descriptive comparisons over correlated frames and camera views. They do not establish statistical significance, unseen-athlete generalization, or performance on unlabeled personal footage. Detailed movement, joint, recording-group and paired baseline-tail metrics are retained. Review tradeoffs before tuning or adopting a filter.','',
        f"[W&B run]({run['url']}) · [exact metrics](results/evaluation.json) · [verification](results/verification.json) · [comparison chart](results/comparison.png) · [error tails](results/error_tails.png) · [movement changes](results/movement_changes.png)"]
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    result=read(RESULTS/'evaluation.json');verification=read(RESULTS/'verification.json')
    if sha(RESULTS/'evaluation.json')!=verification['result_sha256'] or not verification['coverage_complete']:
        raise ValueError('Verified result changed or incomplete')
    if result['clips']!=1154 or result['frames']!=293753:raise ValueError('Incomplete coverage')
    plots(result);write_report(result)
    # Freeze the executed plan before appending outcome notes.
    plan=HERE/'PLAN.md';snapshot=HERE/'plan_revisions/01_executed.md'
    if not snapshot.exists():
        if sha(plan)!=result['provenance']['plan_sha256']:raise ValueError('Executed plan changed')
        snapshot.parent.mkdir(exist_ok=True);snapshot.write_bytes(plan.read_bytes())
        plan.write_text(plan.read_text().replace('Revision 1 ·','Revision 2 ·')+
            '\n## Outcome\n\nFull coverage completed and verification passed. [REPORT.md](REPORT.md) records the complete comparison; executed revision 1 is preserved in `plan_revisions/01_executed.md` and the input Artifact. No filter settings, weights, test results or pilot results changed. No follow-up experiment or production filter was selected.\n')
    os.environ['WANDB_BASE_URL']=result['config']['wandb_base_url']
    import wandb
    metadata=read(RESULTS/'run.json')
    run=wandb.init(entity=result['config']['wandb_entity'],project=result['config']['wandb_project'],id=metadata['run_id'],resume='must',dir=str(HERE))
    columns=['category','condition','position_rmse_mm','velocity_rmse_mm_s','position_sd_mm','velocity_sd_mm_s','position_p99_mm','velocity_p99_mm_s','position_joint_observations']
    for label,groups in [('overall',{'all':result['conditions']}),('by_movement',result['per_action']),('by_joint',result['per_joint'])]:
        table=wandb.Table(columns=columns)
        for category,conditions in groups.items():
            for name,metrics in conditions.items():
                p=metrics['position_mm'];v=metrics['velocity_mm_s']
                table.add_data(category,name,p['coordinate_rmse'],v['coordinate_rmse'],p['joint_error_sd'],v['joint_error_sd'],p['p99_joint_error'],v['p99_joint_error'],p['joint_observations'])
        run.log({label:table})
    run.log({name:wandb.Image(str(RESULTS/f'{name}.png')) for name in ['comparison','error_tails','movement_changes']})
    artifact=wandb.Artifact('e03-full-validation-results',type='full-validation-results')
    for relative in ['REPORT.md','PLAN.md','plan_revisions/01_executed.md','report.py','test_metrics.py',
        'results/evaluation.json','results/verification.json','results/per_clip.json','results/benchmark.json',
        'results/comparison.png','results/error_tails.png','results/movement_changes.png']:
        artifact.add_file(str(HERE/relative),name=relative)
    logged=run.log_artifact(artifact);logged.wait(timeout=90)
    run.summary.update({'status':'completed','results_artifact':logged.qualified_name,'coverage_complete':True,
        'training':False,'tuning':False,'test_used':False,'cloud_spend_usd':0,'filter_adopted':False})
    summary_path=Path(run.dir)/'wandb-summary.json'
    run.finish();metadata.update(status='completed',results_artifact=logged.qualified_name)
    save(RESULTS/'run.json',metadata)
    for attempt in range(3):
        api=wandb.Api();r=api.run(f"{result['config']['wandb_entity']}/{result['config']['wandb_project']}/{metadata['run_id']}")
        if r.summary.get('status')=='completed':break
        time.sleep(2)
    if r.summary.get('status')!='completed' or r.summary.get('results_artifact')!=logged.qualified_name:
        # Some resumed-run uploads leave the public summary stale. Reconcile the
        # successfully synced local summary through the public API, not inference.
        r.summary.update({k:v for k,v in read(summary_path).items() if not k.startswith('_')})
        api=wandb.Api();r=api.run(f"{result['config']['wandb_entity']}/{result['config']['wandb_project']}/{metadata['run_id']}")
    artifact=api.artifact(logged.qualified_name)
    save(RESULTS/'wandb_verification.json',{'run_state':r.state,'run_status':r.summary.get('status'),
        'artifact':logged.qualified_name,'artifact_state':str(artifact.state)})
    if r.summary.get('status')!='completed' or str(artifact.state)!='COMMITTED':
        raise RuntimeError('Final W&B publication has not verified')
    save(CACHE/'status.json',{'phase':'completed','run_id':metadata['run_id'],'clips':result['clips']})
    print(metadata)


if __name__=='__main__':main()
