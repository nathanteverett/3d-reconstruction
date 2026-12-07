"""Post-hoc descriptive dispersion and paired-tail analysis of saved E03 predictions."""
import os
import numpy as np
from evaluate import HERE, BASE, CACHE, read, save, sha
from filters import CONDITIONS


def describe(x):
    x=np.asarray(x,dtype=np.float64)
    median=float(np.median(x))
    return {'count':int(x.size),'mean':float(x.mean()),'std_ddof0':float(x.std()),
            'median':median,'mad_unscaled':float(np.median(abs(x-median))),
            'iqr':float(np.percentile(x,75)-np.percentile(x,25)),
            'p95':float(np.percentile(x,95)),'p99':float(np.percentile(x,99)),
            'maximum':float(x.max())}


def compare(errors):
    baseline=errors['control']
    # Paired observations selected once using the baseline; no per-condition re-selection.
    indices=np.argsort(baseline,kind='stable')[-int(np.ceil(len(baseline)*.01)):]
    result={}
    for name,values in errors.items():
        stats=describe(values)
        stats['baseline_worst_one_percent']={
            'count':int(len(indices)), 'mean_error':float(values[indices].mean()),
            'mean_change_from_control':float((values[indices]-baseline[indices]).mean()),
            'fraction_improved':float((values[indices]<baseline[indices]).mean())}
        stats['fraction_above_control_p99']=float((values>np.percentile(baseline,99)).mean())
        result[name]=stats
    return result


def main():
    evaluation=read(HERE/'results/evaluation.json')
    positions={n:[] for n in CONDITIONS};velocities={n:[] for n in CONDITIONS}
    signed={n:[] for n in CONDITIONS};signed_v={n:[] for n in CONDITIONS}
    by_joint={j:{n:[] for n in CONDITIONS} for j in range(13)}
    per_case=[];hashes={};personal={}
    for case in evaluation['cases']:
        path=CACHE/f"{case['case_id']}.npz"
        if sha(path)!=case['output_sha256']:raise ValueError('Saved predictions changed')
        hashes[case['case_id']]=sha(path)
        with np.load(path) as d:
            t=d['timestamps'];dt=np.diff(t)[:,None,None]
            if case['case_id']=='personal':
                for name in CONDITIONS:
                    speeds=np.linalg.norm(np.diff(d['prediction_'+name],axis=0)/dt,axis=-1)
                    personal[name]=describe(speeds.ravel())
                continue
            valid=d['valid'];pairs=valid[1:]&valid[:-1]
            p={};v={}
            for name in CONDITIONS:
                residual=(d['prediction_'+name]-d['target'])*1000
                # Preserve the original scorer's operation order/dtypes exactly.
                vresidual=(np.diff(d['prediction_'+name],axis=0)/dt-np.diff(d['target'],axis=0)/dt)*1000
                p[name]=np.linalg.norm(residual,axis=-1)[valid]
                v[name]=np.linalg.norm(vresidual,axis=-1)[pairs]
                positions[name].append(p[name]);velocities[name].append(v[name])
                signed[name].append(residual[valid]);signed_v[name].append(vresidual[pairs])
                for joint in range(13):
                    by_joint[joint][name].append(np.linalg.norm(residual[:,joint],axis=-1)[valid[:,joint]])
            per_case.append({'case_id':case['case_id'],'role':case['role'],'action':case['action'],
                             'position_mm':compare(p),'velocity_mm_s':compare(v)})
    positions={n:np.concatenate(v) for n,v in positions.items()}
    velocities={n:np.concatenate(v) for n,v in velocities.items()}
    sums=read(HERE/'results/summary.json');decomposition={}
    for name in CONDITIONS:
        s=np.concatenate(signed[name]);sv=np.concatenate(signed_v[name])
        # Algebraic agreement with the original score guards metric/validity mismatch.
        np.testing.assert_allclose(np.sqrt(np.mean(s**2)),sums['conditions'][name]['coordinate_rmse_mm'],rtol=1e-12)
        np.testing.assert_allclose(np.sqrt(np.mean(sv**2)),sums['conditions'][name]['velocity_coordinate_rmse_mm_s'],rtol=1e-12)
        np.testing.assert_allclose(np.mean(s**2),np.mean(s.var(axis=0)+s.mean(axis=0)**2),rtol=1e-12)
        decomposition[name]={'signed_coordinate_bias_xyz_mm':s.mean(axis=0).tolist(),
                             'signed_coordinate_std_xyz_mm':s.std(axis=0).tolist()}
    pool=read(CACHE/'candidate_pool.json')
    pool_windows=sum(r['expected_frames_from_metadata']-26 for r in pool)
    manifest=read(BASE/'cache/clip_manifest.json')
    projections={}
    for partition in ('train_set','valid_set'):
        records=[r for r in manifest if r['partition']==partition]
        windows=sum(r['expected_frames_from_metadata']-26 for r in records)
        projections[partition]={'clips':len(records),'frames':sum(r['expected_frames_from_metadata'] for r in records),
                                'windows':windows,'four_condition_minutes':evaluation['screen_seconds']*windows/pool_windows*4/60}
    result={'scope':'Post-hoc analysis of the same six deliberately selected validation clips; no new inference, filtering or tuning.',
        'definitions':{'position_mm':'Euclidean 3D joint error, pooled across valid joints/frames.',
                       'velocity_mm_s':'Euclidean error of adjacent-frame, timestamp-normalized 3D velocity.',
                       'std_ddof0':'Descriptive population standard deviation of error magnitudes, not prediction spread or an independent-sample uncertainty estimate.',
                       'mad_unscaled':'Median absolute deviation about the median; no Gaussian scaling.',
                       'paired_tail':'Worst ceil(1% * observation count) control observations, held fixed across conditions.',
                       'limits':'Correlated frames and selected cases; pooled spread also mixes different joints and recordings. Per-case and per-joint summaries included. No significance claim.'},
        'provenance':{'evaluation_sha256':sha(HERE/'results/evaluation.json'),'cache_sha256':hashes,'analysis_source_sha256':sha(__file__)},
        'position_mm':compare(positions),'velocity_mm_s':compare(velocities),
        'per_case':per_case,'per_joint_position_mm':{str(j):{n:describe(np.concatenate(v)) for n,v in arms.items()} for j,arms in by_joint.items()},
        'signed_coordinate_decomposition':decomposition,
        'personal_predicted_speed_m_s':{'warning':'Unlabeled motion diagnostic, not error or accuracy. Reducing this spread may suppress real motion.','conditions':personal},
        'runtime_projection':{'basis':'Linear scaling of the 49-clip cached baseline screen by full-window counts, times four. Approximation, not a fresh full-set benchmark; excludes frontend extraction/rendering and extra filter work.',
                              'partitions':projections}}
    save(HERE/'results/tail_analysis.json',result)
    os.environ.setdefault('MPLCONFIGDIR',str(HERE.parents[1]/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from media import COLORS,TITLES
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    # Survival curves focus on tail frequencies down to 0.1%; maxima remain in the table.
    for ax,errors,title,unit in zip(axes,[positions,velocities],['3D position error','3D velocity error'],['Joint-distance error (mm)','Joint-velocity error (mm/s)']):
        for name in CONDITIONS:
            x=np.sort(errors[name]);survival=(len(x)-np.arange(len(x)))/len(x)*100
            ax.plot(x,survival,color=COLORS[name],label=TITLES[name],lw=1.6)
        ax.set(yscale='log',ylim=(.1,100),xlim=(0,np.percentile(errors['control'],99.9)*1.05),
               xlabel=unit,ylabel='Observations above error (%)',title=title)
        ax.set_yticks([.1,1,10,100],labels=['0.1','1','10','100'])
        ax.axhline(1,color='#aaa',ls=':',lw=1);ax.axhline(5,color='#aaa',ls=':',lw=1)
        ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=8)
    fig.suptitle('E03 · error tails on six selected validation clips',weight='bold',fontsize=14)
    fig.supxlabel('Lower curves indicate fewer large errors. Descriptive selected sample; no significance or personal-video accuracy claim.',fontsize=9)
    fig.savefig(HERE/'results/error_tails.png',dpi=150);plt.close(fig)
    for what in ('position_mm','velocity_mm_s'):
        print(what)
        for n,s in result[what].items():print(n,{k:round(s[k],3) for k in ['mean','std_ddof0','p95','p99','maximum']},s['baseline_worst_one_percent'])
    print('projections',projections)


if __name__=='__main__':main()
