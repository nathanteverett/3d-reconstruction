"""Command line: `motion setup | probe | run | list | doctor | download-models | mcp`."""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path


def _emit_jsonl(event: dict) -> None:
    sys.stdout.write(json.dumps(event, allow_nan=False) + '\n')
    sys.stdout.flush()


def _emit_text(event: dict) -> None:
    kind = event.get('event')
    if kind == 'progress':
        eta = event.get('eta_s')
        eta_text = f', about {eta:.0f} s left' if eta else ''
        print(f"  2D joints: frame {event['frame']}/{event['total']}{eta_text}", file=sys.stderr, flush=True)
    elif kind == 'stage':
        print(f"{event['stage'].replace('_', ' ')}: {event['state']}", file=sys.stderr, flush=True)
    elif kind == 'done':
        print(f"Done in {event['elapsed_s']:.1f} s. Clip id {event['clip_id']}.", file=sys.stderr, flush=True)


MODELS_SIZE_TEXT = 'about 500 MB'


def _repo_model_cache() -> Path | None:
    """A development checkout's own model cache (`<repo>/.cache/huggingface`), if it holds models."""
    cache = Path(__file__).resolve().parents[2] / '.cache' / 'huggingface'
    return cache if (cache / 'hub').is_dir() else None


def _ask(question: str) -> bool:
    while True:
        answer = input(f'{question} [y/n] ').strip().lower()
        if answer in ('y', 'yes'):
            return True
        if answer in ('n', 'no'):
            return False


def cmd_setup(args) -> int:
    """Record this Python for the app, then offer to download the 2D models."""
    from motion_tool.paths import DEFAULT_MODEL, app_home

    home = app_home()
    settings_file = home / 'settings.json'
    try:
        settings = json.loads(settings_file.read_text())
    except (OSError, ValueError):
        settings = {}

    # Before anything imports huggingface_hub, which reads HF_HOME once at import.
    hf_home = (settings.get('hf_home') or '').strip() or os.environ.get('HF_HOME', '')
    if not hf_home and (repo_cache := _repo_model_cache()):
        hf_home = str(repo_cache)
    if hf_home:
        os.environ['HF_HOME'] = hf_home

    print('Motion Study setup')
    try:
        import cv2, torch, transformers  # noqa: E401,F401
    except ImportError as error:
        print(f'  Python packages: missing ({error}). Run ./install.sh from the project folder.')
        return 1
    print(f'  Python: {sys.executable}')

    if args.model is not None:
        settings['lifter'] = args.model
    if args.model_path is not None:
        settings['lifter_path'] = str(Path(args.model_path).expanduser().resolve()) if args.model_path else ''
    if args.checkpoint is not None:
        checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None
        if checkpoint is not None and not checkpoint.is_file():
            print(f'  3D checkpoint not found: {checkpoint}')
            return 1
        settings['checkpoint'] = str(checkpoint) if checkpoint else ''
    settings.update(python=sys.executable, hf_home=hf_home)
    if not (settings.get('lifter') or '').strip():
        settings['lifter'] = DEFAULT_MODEL
    # Upgrade the old empty demo and experiment-helper installs. Explicit developer
    # overrides (including --model none) continue to work.
    if args.model is None and settings['lifter'] in ('none', 'e08_adapter:create', 'motion_tool.e08:create'):
        settings['lifter'] = DEFAULT_MODEL
        settings['lifter_path'] = ''
        if args.checkpoint is None:
            settings['checkpoint'] = ''
    settings.setdefault('lifter_path', '')
    settings.setdefault('checkpoint', '')
    settings.setdefault('device', 'auto')
    if settings['lifter'] == DEFAULT_MODEL:
        from motion_tool.e11 import resolve_checkpoint, verify_checkpoint
        try:
            checkpoint = resolve_checkpoint(settings=settings)
            verify_checkpoint(checkpoint)
        except (OSError, ValueError) as error:
            print(f'  Model setup is incomplete: {error}')
            return 1
        settings['checkpoint'] = str(checkpoint.resolve())
    home.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps(settings, indent=2) + '\n')

    from motion_tool.frontend import download_weights, pins, weights_cached

    ready = all(weights_cached().values())
    if ready:
        print('  2D pose models: already downloaded')
    else:
        names = ', '.join(pin['name'] for pin in pins().values())
        if args.yes:
            wanted = True
        elif not sys.stdin.isatty():
            print('  2D pose models: not downloaded (no terminal to ask; pass --yes to download)')
            wanted = False
        else:
            print(f'  2D pose models: not downloaded ({names})')
            wanted = _ask(f'  Download them from Hugging Face ({MODELS_SIZE_TEXT})?')
        if wanted:
            def show(event):
                if event.get('state') == 'started':
                    print(f"  Downloading {event['model']}...", flush=True)
            try:
                download_weights(show)
            except Exception as error:
                print(f'  Download failed: {error}')
                return 1
            ready = True
            print('  2D pose models: downloaded')
        else:
            print('  Skipped. Videos can\'t be processed until the models are downloaded; '
                  'run setup again to download them.')

    lifter = settings['lifter'] or 'none'
    print(f"  3D model: {'none connected' if lifter == 'none' else lifter}")
    if settings['checkpoint']:
        print(f"  Local checkpoint: {settings['checkpoint']}")
    # Check the default model actually loads before declaring the install ready.
    if ready and settings['lifter'] == DEFAULT_MODEL:
        try:
            from motion_tool.e11 import E11Lifter
            E11Lifter(settings['checkpoint'])
        except Exception as error:
            print(f'  Model setup is incomplete: {error}')
            return 1
    print('Setup is done. Open Motion Study.' if ready else 'Setup is not finished.')
    return 0 if ready else 1


def cmd_probe(args) -> int:
    from motion_tool.probe import probe

    result = probe(args.video)
    print(json.dumps(result, indent=None if args.json else 2))
    return 0 if result['ok'] else 2


def cmd_run(args) -> int:
    from motion_tool.pipeline import EngineError, run

    emit = _emit_jsonl if args.progress == 'jsonl' else _emit_text
    try:
        summary = run(args.video, library=args.library, lifter_spec=args.lifter, device=args.device, emit=emit)
    except EngineError as error:
        emit({'event': 'error', 'code': error.code, 'message': error.message})
        return 2
    except Exception as error:  # report anything else in the same shape the app understands
        traceback.print_exc(file=sys.stderr)
        emit({'event': 'error', 'code': 'internal', 'message': f'Processing stopped: {error}'})
        return 1
    if args.progress != 'jsonl':
        print(json.dumps(summary, indent=2))
    return 0


def cmd_list(args) -> int:
    from motion_tool.library import list_clips

    print(json.dumps(list_clips(args.library), indent=None if args.json else 2))
    return 0


def cmd_doctor(args) -> int:
    from motion_tool.paths import app_home, library_dir

    report = {'python': sys.version.split()[0], 'executable': sys.executable, 'app_home': str(app_home()),
              'library': str(library_dir(args.library)), 'checks': []}

    def check(key, label, fn):
        try:
            detail = fn()
            report['checks'].append({'key': key, 'label': label, 'ok': True, 'detail': detail})
        except Exception as error:
            report['checks'].append({'key': key, 'label': label, 'ok': False, 'detail': str(error)})

    def packages():
        import cv2, numpy, torch, transformers  # noqa: E401
        return f'torch {torch.__version__}, transformers {transformers.__version__}, OpenCV {cv2.__version__}'

    def device():
        from motion_tool.frontend import pick_device
        return pick_device('auto')

    def weights():
        from motion_tool.frontend import pins, weights_cached
        status = weights_cached()
        missing = [pins()[k]['name'] for k, ok in status.items() if not ok]
        if missing:
            raise RuntimeError('Not downloaded yet: ' + ', '.join(missing))
        return 'Both frontend models are downloaded'

    def model():
        from motion_tool.lifting import load_lifter
        lifter = load_lifter(args.lifter)
        return {'name': lifter.name, 'label': lifter.label, 'is_reconstruction': lifter.is_reconstruction}

    check('packages', 'Python packages', packages)
    check('device', 'Compute device', device)
    check('weights', '2D frontend models', weights)
    check('model', '3D model', model)
    report['ok'] = all(c['ok'] for c in report['checks'])
    print(json.dumps(report, indent=None if args.json else 2))
    return 0 if report['ok'] else 1


def cmd_download(args) -> int:
    from motion_tool.frontend import download_weights

    try:
        download_weights(_emit_jsonl)
    except Exception as error:
        _emit_jsonl({'event': 'error', 'code': 'download', 'message': f'Download failed: {error}'})
        return 1
    _emit_jsonl({'event': 'done'})
    return 0


def cmd_agent_setup(args) -> int:
    from motion_tool.agent_setup import open_installer, server_config, setup_details

    server = server_config()
    if args.client:
        try:
            open_installer(args.client, server)
        except (OSError, RuntimeError) as error:
            print(json.dumps({'error': str(error)}))
            return 1
        print(json.dumps({'opened': True}))
    else:
        print(json.dumps(setup_details(server)))
    return 0


def cmd_mcp(args) -> int:
    from motion_tool.mcp_server import serve

    serve(args.library)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='motion', description='Video to joint positions over time.')
    parser.add_argument('--library', type=Path, default=None, help='Library folder (default: the app\'s library)')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('setup', help='Set up the engine for the app and download the 2D models')
    p.add_argument('--yes', action='store_true', help='Download the 2D models without asking')
    p.add_argument('--model', default=None,
                   help="3D model for the app: 'none', 'debug-flat', or 'module:factory'")
    p.add_argument('--model-path', default=None, help='Folder containing the 3D model module')
    p.add_argument('--checkpoint', default=None, help='Local 3D checkpoint for the app; pass an empty string to clear')
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser('probe', help='Check whether a video can be processed')
    p.add_argument('video')
    p.add_argument('--json', action='store_true', help='Single-line JSON')
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser('run', help='Process a video into the library')
    p.add_argument('video')
    p.add_argument('--lifter', default=None,
                   help="Developer model override: 'none', 'debug-flat', or 'module:factory'. "
                        'Defaults to the installed E11 model; also reads MOTION_STUDY_LIFTER.')
    p.add_argument('--device', default='auto', choices=['auto', 'mps', 'cuda', 'cpu'])
    p.add_argument('--progress', default='text', choices=['text', 'jsonl'])
    p.set_defaults(func=cmd_run)

    p = sub.add_parser('list', help='List processed clips')
    p.add_argument('--json', action='store_true')
    p.set_defaults(func=cmd_list)

    p = sub.add_parser('doctor', help='Check the environment, models and library')
    p.add_argument('--lifter', default=None)
    p.add_argument('--json', action='store_true')
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser('download-models', help='Download the pinned 2D frontend models')
    p.set_defaults(func=cmd_download)

    p = sub.add_parser('agent-setup', help='Show MCP settings or open a desktop client installer')
    p.add_argument('--open', dest='client', choices=['claude-desktop', 'cursor'])
    p.set_defaults(func=cmd_agent_setup)

    p = sub.add_parser('mcp', help='Run the MCP server on stdio')
    p.set_defaults(func=cmd_mcp)

    args = parser.parse_args(argv)
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if args.command != 'setup':
        from motion_tool.paths import read_settings
        settings = read_settings()
        if settings.get('hf_home'):
            os.environ.setdefault('HF_HOME', settings['hf_home'])
    return args.func(args)
