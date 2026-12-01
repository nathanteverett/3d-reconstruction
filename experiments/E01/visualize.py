"""Render local reconstruction inspection and scalar learning curves after the run."""
import numpy as np
import cv2
import argparse
from common import ROOT, HERE, AUDIT, EDGES, read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default=None, help='Explicit saved run ID; defaults to latest completed run')
    args = parser.parse_args()
    out = HERE / 'runs' / args.run if args.run else ROOT / read(HERE / 'latest_run.json')['directory']
    result = read(out / 'metrics.json')
    history = read(out / 'history.json')
    evaluations = read(out / 'evaluations.json')
    config = read(out / 'config.json')
    data = np.load(out / 'reconstruction.npz', allow_pickle=False)
    cached = np.load(HERE / 'cache/detected_training_clip.npz', allow_pickle=False)
    predicted, reference = data['prediction'], data['target']
    fig, ax = plt.subplots(figsize=(8, 4.3), layout='constrained')
    ax.plot([r['update'] for r in history], [r['training/batch_rmse_mm'] for r in history],
            color='#98b8e4', alpha=.6, linewidth=1, label='Sampled training batch')
    ax.plot([r['update'] for r in evaluations], [r['coordinate_rmse_mm'] for r in evaluations],
            'o-', color='#175ed2', linewidth=2.5, label='Entire training clip, after window averaging')
    ax.axhline(result['baselines']['constant_mean_pose_rmse_mm'], color='#c87519', linestyle='--',
               label='Constant training-mean pose')
    ax.set(xlabel='Training update', ylabel='Coordinate RMSE (mm)',
           title='E01 • Can the model fit one real training clip?')
    ax.set_yscale('log')
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.savefig(out / 'learning_curve.png', dpi=150)
    plt.close(fig)

    # Render every third frame at 20 FPS: preserve original playback speed.
    selected = list(range(0, len(predicted), 3))
    cap = cv2.VideoCapture(str(AUDIT / 'samples/raw' / (config['clip'] + '.mp4')))
    frames = {}
    index = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if index in selected:
            frames[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        index += 1
    cap.release()
    if len(frames) != len(selected):
        raise RuntimeError('Animation video frame coverage mismatch')
    fig = plt.figure(figsize=(11, 6.4))
    fig.subplots_adjust(left=.03, right=.91, bottom=.16, top=.82, wspace=.08)
    video_ax = fig.add_subplot(121)
    pose_ax = fig.add_subplot(122, projection='3d')
    image_artist = video_ax.imshow(frames[0])
    detections = [video_ax.plot([], [], color='#00d7eb', linewidth=1.5)[0] for _ in EDGES]
    video_ax.axis('off')
    video_ax.set_title('Frozen 2D detections')
    predicted_lines = [pose_ax.plot([], [], [], color='#175ed2', lw=2.5, marker='o', markersize=3.5)[0] for _ in EDGES]
    reference_lines = [pose_ax.plot([], [], [], color='#353b47', alpha=.55, lw=1.3, marker='o', markersize=2)[0] for _ in EDGES]
    # Display camera x, camera z, and -camera y so upright motion appears upright.
    pose_ax.set(xlim=(-.9, .9), ylim=(-.9, .9), zlim=(-1., 1.),
                xlabel='Camera x (m)', ylabel='Camera z (m)', zlabel='−Camera y (m)')
    pose_ax.set_box_aspect((1, 1, 1.2))
    pose_ax.view_init(elev=15, azim=-65)
    pose_ax.set_title('3D reconstruction • hip-relative')
    pose_ax.legend([Line2D([0], [0], color='#175ed2', lw=2.5), Line2D([0], [0], color='#353b47', lw=1.3)],
                   ['Prediction', 'Released reference'], loc='upper right', fontsize=8)
    label = fig.suptitle('')

    def update(frame):
        image_artist.set_data(frames[frame])
        box = cached['boxes'][frame]
        video_ax.set_xlim(max(0, box[0]-60), min(frames[frame].shape[1], box[2]+60))
        video_ax.set_ylim(min(frames[frame].shape[0], box[3]+60), max(0, box[1]-60))
        for edge, detected, pred_line, true_line in zip(EDGES, detections, predicted_lines, reference_lines):
            points = cached['xy'][frame, list(edge)]
            detected.set_data(points[:, 0], points[:, 1])
            for values, line in [(predicted, pred_line), (reference, true_line)]:
                xyz = values[frame, list(edge)]
                line.set_data_3d(xyz[:, 0], xyz[:, 2], -xyz[:, 1])
        label.set_text(f'E01 • TRAINING CLIP ONLY • {frame/float(data["fps"]):.2f}s\n'
                       f'27-frame context · final coordinate RMSE {result["final"]["coordinate_rmse_mm"]:.1f} mm')
        return [image_artist, label] + detections + predicted_lines + reference_lines

    update(selected[len(selected)//2])
    fig.savefig(out / 'reconstruction_preview.png', dpi=130)
    animation = FuncAnimation(fig, update, frames=selected, interval=50, blit=False)
    animation.save(out / 'reconstruction.gif', writer=PillowWriter(fps=float(data['fps'])/3), dpi=90)
    plt.close(fig)
    print(f'Local animation and learning curve saved to {out}', flush=True)


if __name__ == '__main__':
    main()
