"""Client side of the app bridge: lets the MCP server move the open app to a moment.

The running app listens on 127.0.0.1 and writes {"port", "token", "pid"} to bridge.json in its
app-data folder. Requests must carry that token, so only processes that can read the user's
app-data folder can drive the app.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from motion_tool.paths import bridge_file


class BridgeUnavailable(Exception):
    pass


def _endpoint() -> tuple[str, str]:
    path = bridge_file()
    if not path.exists():
        raise BridgeUnavailable('The Motion Study app is not running, so the moment could not be shown.')
    info = json.loads(path.read_text())
    pid = info.get('pid')
    if pid:
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            raise BridgeUnavailable('The Motion Study app is not running, so the moment could not be shown.')
        except PermissionError:
            pass
    return f"http://127.0.0.1:{int(info['port'])}", str(info['token'])


def send(path: str, payload: dict, timeout: float = 3.0) -> dict:
    base, token = _endpoint()
    request = urllib.request.Request(base + path, data=json.dumps(payload).encode(), method='POST',
                                     headers={'Content-Type': 'application/json', 'X-Motion-Token': token})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read() or b'{}')
    except urllib.error.HTTPError as error:
        raise BridgeUnavailable(f'The app refused the request ({error.code}).') from error
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        raise BridgeUnavailable('The Motion Study app did not answer; it may have been closed.') from error


def show_moment(clip_id: str, t: float, joints=None, note=None) -> dict:
    return send('/show_moment', {'clip_id': clip_id, 't': float(t), 'joints': list(joints or []),
                                 'note': note or ''})
