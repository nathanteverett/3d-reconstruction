#!/usr/bin/env python3
"""Build a deterministic demo-source archive without local research assets.

Only the paths below are eligible. No Git staging, model download or upload occurs.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    '.gitignore', 'README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'CITATION.cff',
    'pyproject.toml', 'MANIFEST.in', 'install.sh', 'Install Motion Study.command',
    'docs/MODEL.md', 'docs/DISTRIBUTION.md', 'docs/RELEASE.md', 'docs/RESEARCH.md', 'scripts/build_source_release.py',
    'scripts/build_demo_release.py', 'scripts/export_e08_inference.py', 'scripts/export_e11_inference.py',
    'src/motion_tool/agent_guide.md', 'src/motion_tool/frontend_versions.json',
    'app/.gitignore', 'app/package.json', 'app/package-lock.json',
    'app/svelte.config.js', 'app/tsconfig.json', 'app/vite.config.js',
    'app/static/favicon.png', 'app/src-tauri/.gitignore',
    'app/src-tauri/Cargo.toml', 'app/src-tauri/Cargo.lock',
    'app/src-tauri/build.rs', 'app/src-tauri/tauri.conf.json',
    'app/src-tauri/capabilities/default.json', 'app/tests/overlay.test.mjs',
    'app/tests/markdown.test.mjs', 'app/tests/videoSync.test.mjs', 'tests/test_body_evaluation.py',
    'tests/test_motion_tool.py', 'tests/test_reconstruction.py', 'tests/test_e08_lifter.py', 'tests/test_e11_lifter.py',
)
TREES = {
    'src/motion_tool': {'.py'},
    'src/reconstruction': {'.py'},
    'app/src': {'.svelte', '.ts', '.js', '.css', '.html'},
    'app/src-tauri/src': {'.rs'},
    'app/src-tauri/icons': {'.png', '.ico', '.icns'},
}


def source_files(root: Path) -> list[Path]:
    """Reject symlinked sources instead of following them outside the allowlist."""
    candidates = {root / name for name in FILES}
    for folder, suffixes in TREES.items():
        base = root / folder
        if not base.is_dir():
            raise ValueError(f'Missing source directory: {folder}')
        for path in base.rglob('*'):
            if path.is_symlink():
                raise ValueError(f'Symlink is not a release source: {path.relative_to(root)}')
            if path.is_file() and path.suffix in suffixes:
                candidates.add(path)
    for path in candidates:
        relative = path.relative_to(root)
        if any((root / Path(*relative.parts[:count])).is_symlink()
               for count in range(1, len(relative.parts) + 1)):
            raise ValueError(f'Symlink is not a release source: {relative}')
        if not path.is_file():
            raise ValueError(f'Missing required source file: {relative}')
        if '__pycache__' in relative.parts or any(part.startswith('.env') for part in relative.parts):
            raise ValueError(f'Local file is not a release source: {relative}')
    return sorted(candidates)


def write_member(archive: tarfile.TarFile, name: str, data: bytes, executable=False) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o755 if executable else 0o644
    info.mtime = 0
    archive.addfile(info, io.BytesIO(data))


def verify_archive(path: Path, prefix: str, records: list[dict]) -> None:
    expected = {f'{prefix}/{item["path"]}': item for item in records}
    with tarfile.open(path, 'r:gz') as archive:
        members = archive.getmembers()
        names = [item.name for item in members]
        manifest_name = f'{prefix}/SOURCE_MANIFEST.json'
        if len(names) != len(set(names)) or set(names) != set(expected) | {manifest_name}:
            raise ValueError('Unexpected or duplicate archive paths')
        for member in members:
            if not member.isfile() or '..' in Path(member.name).parts:
                raise ValueError(f'Unsafe archive member: {member.name}')
            data = archive.extractfile(member).read()
            if member.name == manifest_name:
                if json.loads(data)['files'] != records:
                    raise ValueError('Archive manifest mismatch')
                continue
            record = expected[member.name]
            if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError(f'Archive content mismatch: {member.name}')


def build(output: Path) -> dict:
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    prefix = f'{project["name"]}-{project["version"]}'
    sources = source_files(ROOT)
    contents = {str(path.relative_to(ROOT)): path.read_bytes() for path in sources}
    records = [{'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
               for name, data in contents.items()]
    manifest = json.dumps({'project': project['name'], 'version': project['version'],
                           'kind': 'demo-source-without-weights-or-data', 'files': records},
                          indent=2).encode() + b'\n'
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    try:
        with temporary.open('wb') as raw:
            with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode='w', format=tarfile.PAX_FORMAT) as archive:
                    for name, data in contents.items():
                        write_member(archive, f'{prefix}/{name}', data,
                                     executable=name in ('install.sh', 'Install Motion Study.command'))
                    write_member(archive, f'{prefix}/SOURCE_MANIFEST.json', manifest)
        verify_archive(temporary, prefix, records)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    checksum = output.with_name(output.name + '.sha256')
    checksum.write_text(f'{digest}  {output.name}\n')
    return {'archive': str(output), 'files': len(records), 'bytes': output.stat().st_size,
            'sha256': digest, 'verified': True}


def main() -> None:
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist' /
                        f'{project["name"]}-{project["version"]}-source.tar.gz')
    args = parser.parse_args()
    print(json.dumps(build(args.output.expanduser().resolve()), indent=2))


if __name__ == '__main__':
    main()
