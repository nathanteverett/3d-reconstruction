"""Visualize local diagnostic scores and boxes without changing inference policy."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/e10-review-matplotlib')
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE/'cache/local_failure_retry_2026-12-01'
REVIEW = HERE/'cache/failure_review_2026-12-01'


def main():
    result = json.loads((HERE/'results/local_failure_retry_2026_12_01.json').read_text())
    if result['status'] != 'completed':
        raise RuntimeError('Wait for the local scan to complete')
    clips = [c for c in json.loads((REVIEW/'review_manifest.json').read_text())['clips'] if 'frames' in c]
    bounds = {c['video']: c['display_only_bounds_xyxy'] for c in json.loads((REVIEW/'display_crops.json').read_text())}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'figure.facecolor': '#f7f8fa', 'text.color': '#182230'})
    fig, axes = plt.subplots(2, 4, figsize=(14, 8.5), layout='constrained')
    for i, (ax, clip) in enumerate(zip(axes.flat, clips), 1):
        name = clip['video']; frame = clip['failed_frame_index_zero_based']
        with np.load(OUT/'diagnostics'/Path(name).parent/Path(name).stem/'detector.npz') as d:
            score, box = float(d['max_person_score'][frame]), d['top_person_boxes'][frame]
        b = bounds[name]
        original = Image.open(clip['frames'][str(frame)])
        outside = (not np.isfinite(box).all() or box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
        if outside:
            b = [0, 0, original.width, original.height]
        ax.imshow(original.crop(b))
        color = '#00814a' if score > .3 else '#d92d20'
        if np.isfinite(box).all():
            ax.add_patch(Rectangle((box[0]-b[0], box[1]-b[1]), box[2]-box[0], box[3]-box[1],
                                   fill=False, linewidth=2.0, edgecolor=color))
            if outside:
                ax.annotate('Top candidate', xy=((box[0]+box[2])/2, (box[1]+box[3])/2),
                            xytext=(.13, .78), textcoords='axes fraction', color=color, fontsize=9,
                            arrowprops={'arrowstyle': '->', 'color': color, 'lw': 1.5},
                            bbox={'facecolor': 'white', 'alpha': .9, 'edgecolor': 'none'})
        ax.set_xlim(0, b[2]-b[0]); ax.set_ylim(b[3]-b[1], 0)
        note = ' · full view' if outside else ''
        ax.set_title(f"{i}  {Path(name).stem}\nFrame {frame} · local score {score:.3f}{note}", fontsize=10.5, loc='left', pad=9)
        ax.axis('off')
    axes.flat[-1].axis('off')
    axes.flat[-1].text(.04, .88, 'Local diagnostic only', fontsize=15, weight='bold', transform=axes.flat[-1].transAxes)
    axes.flat[-1].text(.04, .73, 'Box = highest-score person\ncandidate on the Mac.\n\nRed: below the 0.30 cutoff.\nGreen: above the cutoff.\n\nThese are detector scores,\nnot joint confidences.\n\nNo fallback or threshold\nchange has been applied.', fontsize=12, va='top', linespacing=1.5, transform=axes.flat[-1].transAxes)
    fig.suptitle('What the detector sees below the cutoff', fontsize=18, weight='bold')
    fig.savefig(OUT/'local_candidate_boxes.png', dpi=140); plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(13, 12), layout='constrained')
    for ax, clip in zip(axes.flat, result['clips']):
        name = clip['video']
        with np.load(OUT/'diagnostics'/Path(name).parent/Path(name).stem/'detector.npz') as d:
            score = d['max_person_score'].copy()
        ax.plot(np.arange(len(score)), score, color='#175cd3', lw=1.2)
        missing = np.flatnonzero(score <= .3)
        ax.scatter(missing, score[missing], s=9, color='#d92d20', zorder=3)
        ax.axhline(.3, color='#d92d20', ls='--', lw=1)
        if 'original_cuda_first_failure_frame' in clip:
            ax.axvline(clip['original_cuda_first_failure_frame'], color='#667085', ls=':', lw=1)
        ax.set_title(f"{Path(name).stem} · {clip['missing_person_frames']}/{clip['frames']} missed frames", fontsize=11)
        ax.set_ylim(0, 1); ax.set_xlabel('Frame (zero-based)'); ax.set_ylabel('Top person score')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.12)
    fig.suptitle('Full local scans · dashed red = 0.30 cutoff · dotted gray = first reported CUDA failure', fontsize=13)
    fig.savefig(OUT/'score_timelines.png', dpi=120); plt.close(fig)
    print(OUT/'local_candidate_boxes.png')


if __name__ == '__main__':
    main()
