"""Append the completed review to the existing E01 run; never starts training."""
import os
import wandb
from common import ROOT, HERE, read, save, sha256, artifact


def main():
    latest = read(HERE / 'latest_run.json')
    out = ROOT / latest['directory']
    config = read(out / 'config.json')
    os.environ['WANDB_BASE_URL'] = config['wandb_base_url']
    media = [out / 'reconstruction.gif', out / 'reconstruction_preview.png',
             out / 'reconstruction.npz', HERE / 'cache/detector_audit.png']
    save(out / 'local_media_manifest.json',
         {'files': {str(p.relative_to(ROOT)): sha256(p) for p in media},
          'policy': 'Media and coordinate arrays remain local; only hashes uploaded.'})
    with wandb.init(entity=config['wandb_entity'], project=config['wandb_project'],
                    id=latest['run_id'], resume='must', mode='online', dir=str(HERE),
                    settings=wandb.Settings(disable_git=True, init_timeout=90)) as run:
        run.log({'review/learning_curve': wandb.Image(str(out / 'learning_curve.png'))})
        verification = read(out / 'verification.json')
        run.summary.update({f'review/{k}': v for k, v in verification.items()})
        run.summary['review/conclusion'] = 'Learns one clip, but fit remains rough. No held-out accuracy claim.'
        run.summary['review/proposed_next_step'] = 'Longer training with the same 27-frame configuration; not started.'
        plan = artifact(run, 'e01-plan', 'plan', [HERE / 'PLAN.md', ROOT / 'ROADMAP.md', HERE / 'config.json'],
                        {'reason': 'Post-run outcome record; training used e01-plan:v0.'})
        review = artifact(run, 'e01-review', 'review', [HERE / 'REPORT.md', out / 'verification.json',
                          out / 'learning_curve.png', out / 'local_media_manifest.json',
                          HERE / 'visualize.py', HERE / 'publish_review.py'],
                          {'executed_plan': 'e01-plan:v0', 'training_run': latest['run_id']})
        save(out / 'review_artifacts.json', {'outcome_plan': plan, 'review': review, 'run_url': run.url})
        print(f'Review synced to existing run: {run.url}', flush=True)


if __name__ == '__main__':
    main()
