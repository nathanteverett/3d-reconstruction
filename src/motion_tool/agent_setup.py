"""Prepare local MCP client setup using the same interpreter and library as the app."""
import base64
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from zipfile import ZipFile

from motion_tool import __version__
from motion_tool.paths import app_home


def server_config():
    env = {'MOTION_STUDY_HOME': str(app_home().absolute())}
    if cache := os.environ.get('HF_HOME'):
        env['HF_HOME'] = cache
    return {'command': sys.executable, 'args': ['-m', 'motion_tool', 'mcp'], 'env': env}


def claude_extension(server, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / 'Motion Study.mcpb'
    # Claude runs this launcher with the interpreter from the Motion Study installation.
    launcher = 'exec ' + shlex.join([server['command'], *server['args']]) + '\n'
    manifest = {
        'manifest_version': '0.3', 'name': 'motion-study', 'display_name': 'Motion Study',
        'version': __version__, 'author': {'name': 'Motion Study'},
        'description': 'Inspect processed motion clips and show moments in the Motion Study viewer.',
        'server': {'type': 'binary', 'entry_point': 'server.sh', 'mcp_config': {
            'command': '/bin/sh', 'args': ['${__dirname}/server.sh'], 'env': server['env'],
        }},
        'tools_generated': True,
    }
    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with ZipFile(temporary, 'w') as bundle:
            bundle.writestr('manifest.json', json.dumps(manifest))
            bundle.writestr('server.sh', launcher)
        # Keep one complete package available while the client is opening it.
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def setup_details(server):
    launch = ['--', server['command'], *server['args']]
    env_flags = [arg for k, v in server['env'].items() for arg in ('--env', f'{k}={v}')]
    return {
        'json': {'mcpServers': {'motion-study': server}},
        'claude_code': shlex.join(['claude', 'mcp', 'add', 'motion-study', *env_flags, *launch]),
        'codex': shlex.join(['codex', 'mcp', 'add', 'motion-study', *env_flags, *launch]),
    }


def open_installer(client, server):
    if client == 'claude-desktop':
        bundle = claude_extension(server, app_home() / 'extensions')
        target = ['-b', 'com.anthropic.claudefordesktop', str(bundle)]
    elif client == 'cursor':
        encoded = base64.b64encode(json.dumps(server).encode()).decode()
        query = urlencode({'name': 'motion-study', 'config': encoded})
        target = [f'cursor://anysphere.cursor-deeplink/mcp/install?{query}']
    else:
        raise ValueError('Unknown desktop client')
    result = subprocess.run(['/usr/bin/open', *target], capture_output=True)
    if result.returncode:
        name = 'Claude Desktop' if client == 'claude-desktop' else 'Cursor'
        raise RuntimeError(f'Could not open {name}. Check that it is installed, or use manual setup.')
