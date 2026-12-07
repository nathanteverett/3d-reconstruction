#!/usr/bin/env python3
"""Build the local macOS demo with E08 and a prebuilt app; never upload it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import plistlib
import stat
import struct
import tomllib
import zipfile

from build_source_release import ROOT, source_files

INFERENCE_SHA256 = 'c8db41faf9a572551514c0eabc5d2fa37f150785cf4baabe6229fc072bad409b'
TRAINING_SHA256 = 'f195ed820e7818d6f0f485b0b49538d2c25bc7e5a463ebbfbcf7f86b22573e2d'
WEIGHTS = Path('src/motion_tool/weights/e08.pt')
DEFAULT_APP = ROOT / 'app/src-tauri/target/release/bundle/macos/Motion Study.app'


def collect(app: Path) -> dict[str, tuple[bytes, int]]:
    weights = ROOT / WEIGHTS
    if not weights.is_file() or weights.is_symlink():
        raise ValueError('Compact E08 weights are missing; run scripts/export_e08_inference.py first')
    payload = weights.read_bytes()
    if hashlib.sha256(payload).hexdigest() != INFERENCE_SHA256:
        raise ValueError('Compact E08 checkpoint identity differs from the verified export')
    executable = app / 'Contents/MacOS/motion-study'
    if not executable.is_file():
        raise ValueError('Build Motion Study.app before packaging this demo')
    with executable.open('rb') as handle:
        magic, cpu = struct.unpack('<II', handle.read(8))
    if (magic, cpu) != (0xFEEDFACF, 0x0100000C):
        raise ValueError('The local demo expects the Apple-silicon macOS app build')
    info = plistlib.loads((app / 'Contents/Info.plist').read_bytes())
    if info.get('CFBundleIdentifier') != 'dev.motionstudy.app':
        raise ValueError('The selected app is not Motion Study')

    content = {str(p.relative_to(ROOT)): (p.read_bytes(), 0o755 if p.name in
               ('install.sh', 'Install Motion Study.command') else 0o644)
               for p in source_files(ROOT)}
    content[str(WEIGHTS)] = (payload, 0o644)
    metadata = weights.with_suffix('.json')
    if not metadata.is_file() or metadata.is_symlink():
        raise ValueError('The compact checkpoint needs its exported identity metadata')
    identity = json.loads(metadata.read_bytes())
    expected_identity = {'sha256': INFERENCE_SHA256, 'bytes': len(payload),
                         'training_checkpoint_sha256': TRAINING_SHA256,
                         'run_id': '5d16a15b', 'epoch': 5, 'inference_only': True}
    if any(identity.get(key) != value for key, value in expected_identity.items()):
        raise ValueError('The compact checkpoint metadata does not match its verified identity')
    content[str(metadata.relative_to(ROOT))] = (metadata.read_bytes(), 0o644)
    if app.is_symlink():
        raise ValueError('The app bundle must not be a symlink')
    for path in sorted(app.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Unexpected symlink inside app: {path.relative_to(app)}')
        if path.is_file():
            name = str(Path('Motion Study.app') / path.relative_to(app))
            content[name] = (path.read_bytes(), 0o755 if path.stat().st_mode & 0o111 else 0o644)
    return dict(sorted(content.items()))


def build(app: Path, output: Path) -> dict:
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    prefix = f'Motion Study {project["version"]}'
    contents = collect(app)
    records = [{'path': name, 'bytes': len(data), 'mode': oct(mode),
                'sha256': hashlib.sha256(data).hexdigest()}
               for name, (data, mode) in contents.items()]
    manifest = {'project': project['name'], 'version': project['version'],
                'kind': 'local-macos-arm64-demo', 'published': False,
                'checkpoint': {'run': '5d16a15b', 'epoch': 5, 'inference_only': True,
                               'sha256': INFERENCE_SHA256, 'training_sha256': TRAINING_SHA256},
                'files': records}
    contents['DEMO_MANIFEST.json'] = (json.dumps(manifest, indent=2).encode() + b'\n', 0o644)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, (data, mode) in contents.items():
                entry = zipfile.ZipInfo(f'{prefix}/{name}', date_time=(1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = (stat.S_IFREG | mode) << 16
                entry.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(entry, data)
        with zipfile.ZipFile(temporary) as archive:
            expected = {f'{prefix}/{name}' for name in contents}
            if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
                raise ValueError('Unexpected or duplicate demo archive paths')
            for name, (data, mode) in contents.items():
                entry = archive.getinfo(f'{prefix}/{name}')
                if archive.read(entry) != data or (entry.external_attr >> 16) & 0o777 != mode:
                    raise ValueError(f'Demo archive verification failed: {name}')
            if archive.testzip() is not None:
                raise ValueError('Demo archive checksum validation failed')
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_name(output.name + '.sha256').write_text(f'{digest}  {output.name}\n')
    return {'archive': str(output), 'files': len(records), 'bytes': output.stat().st_size,
            'sha256': digest, 'checkpoint_sha256': INFERENCE_SHA256,
            'app_bundle': str(app), 'verified': True, 'uploaded': False}


def main() -> None:
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-bundle', type=Path, default=DEFAULT_APP)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist' /
                        f'Motion-Study-{project["version"]}-macos-arm64-local-demo.zip')
    args = parser.parse_args()
    print(json.dumps(build(args.app_bundle.expanduser().absolute(),
                           args.output.expanduser().absolute()), indent=2))


if __name__ == '__main__':
    main()
