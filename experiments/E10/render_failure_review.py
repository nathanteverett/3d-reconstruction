"""Display-only crops chosen after inspecting full frames; never detector inputs."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/e10-review-matplotlib')
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE/'cache/failure_review_2026-12-01'
# Manual display bounds, based on the original full-frame overview. No labels or
# model predictions are used to replace inputs, crops, boxes, or missing points.
REGIONS = [(820, 570, 1310, 990), (330, 450, 830, 850), (480, 470, 1000, 930),
           (240, 430, 740, 870), (1300, 510, 1810, 990), (320, 310, 800, 810),
           (750, 450, 1250, 900)]


def main():
    clips = [c for c in json.loads((OUT/'review_manifest.json').read_text())['clips'] if 'frames' in c]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'figure.facecolor': '#f7f8fa', 'text.color': '#182230'})
    fig, axes = plt.subplots(2, 4, figsize=(14, 8.3), layout='constrained')
    for i, (ax, c, bounds) in enumerate(zip(axes.flat, clips, REGIONS), 1):
        frame = c['failed_frame_index_zero_based']
        ax.imshow(Image.open(c['frames'][str(frame)]).crop(bounds))
        split = {'train_set': 'TRAIN', 'valid_set': 'VALIDATION', 'test_set': 'TEST'}[c['video'].split('/')[1]]
        ax.set_title(f"{i}  {Path(c['video']).stem}\n{split} · frame {frame} · {frame/c['fps']:.2f}s", fontsize=10.5, loc='left', pad=9)
        ax.axis('off')
    ax = axes.flat[-1]
    ax.axis('off')
    ax.text(.04, .86, 'What these frames show', fontsize=14, weight='bold', transform=ax.transAxes)
    ax.text(.04, .72, 'First logged failure in each clip.\n\nNo person box passed the\nexisting 0.30 detector cutoff.\n\nFrame numbers start at zero.\nZooms are for display only.\nThe model saw full frames.', fontsize=12, linespacing=1.6, va='top', transform=ax.transAxes)
    fig.suptitle('Seven frames where person detection stopped extraction', fontsize=18, weight='bold')
    fig.savefig(OUT/'failed_detection_frames.png', dpi=140)
    plt.close(fig)

    for section, indices in [('1_4', range(4)), ('5_7', range(4, 7))]:
        fig, axes = plt.subplots(len(indices), 3, figsize=(12, 3.2*len(indices)), layout='constrained')
        for row, i in enumerate(indices):
            c, bounds = clips[i], REGIONS[i]
            for col, frame in enumerate(sorted(map(int, c['frames']))):
                ax = axes[row, col]
                ax.imshow(Image.open(c['frames'][str(frame)]).crop(bounds))
                failed = frame == c['failed_frame_index_zero_based']
                label = 'LOGGED FAILURE' if failed else ('5 frames earlier' if col == 0 else '5 frames later')
                ax.set_title(f"{i+1}  {Path(c['video']).stem}\nFrame {frame} · {label}", fontsize=10, color='#b42318' if failed else '#182230')
                ax.axis('off')
        fig.suptitle('Temporal context: ±5 frames (±83 ms at 60 FPS)\nNeighbor images are for inspection; their detector status has not been re-tested.', fontsize=13)
        fig.savefig(OUT/f'neighbor_frames_{section}.png', dpi=120)
        plt.close(fig)
    (OUT/'display_crops.json').write_text(json.dumps([{'video': c['video'], 'display_only_bounds_xyxy': r} for c, r in zip(clips, REGIONS)], indent=2)+'\n')
    print(OUT/'failed_detection_frames.png')


if __name__ == '__main__':
    main()
