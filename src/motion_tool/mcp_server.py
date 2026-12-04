"""MCP server: read-only tools over the motion library, plus show_moment for the app."""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from motion_tool import bridge, library

MAX_ROWS = 400


def guide() -> str:
    return resources.files('motion_tool').joinpath('agent_guide.md').read_text()


def _cell(value: float, decimals: int) -> str:
    return f'{value:.{decimals}f}' if np.isfinite(value) else ''


class MotionTools:
    """Tool logic, independent of the MCP transport so it can be tested directly."""

    def __init__(self, root=None, max_rows: int = MAX_ROWS):
        self.root = root
        self.max_rows = max_rows

    def list_motions(self) -> str:
        clips = library.list_clips(self.root)
        if not clips:
            return 'No clips yet. Process a video in the Motion Study app first.'
        lines = ['id,title,duration_s,frames,fps,3d_positions,model']
        for c in clips:
            lines.append(','.join([c['id'], c['title'].replace(',', ' '), f"{c['duration_s']:.2f}",
                                   str(c['frame_count']), f"{c['fps']:.2f}",
                                   'yes' if c.get('has_3d') else 'no', c['model']['label'].replace(',', ' ')]))
        return '\n'.join(lines)

    def describe_motion(self, clip: str) -> str:
        summary = library.resolve(clip, self.root)
        motion = library.load_motion(summary['id'], self.root)
        header = motion.header()
        header = {'clip_id': summary['id'], 'title': summary['title'], **header}
        return json.dumps(header, indent=2)

    def get_positions(self, clip: str, joints=None, start_s=None, end_s=None, every: int = 1,
                      include_2d: bool = False) -> str:
        summary = library.resolve(clip, self.root)
        motion = library.load_motion(summary['id'], self.root)
        names, frames = motion.select(joints, start_s, end_s, every)
        columns = ['t']
        for name in names:
            columns += [f'{name}.x', f'{name}.y', f'{name}.z']
            if include_2d:
                columns += [f'{name}.u_px', f'{name}.v_px']
        note = []
        if not motion.has_3d:
            note.append('# No 3D model was connected for this clip: x/y/z are blank. '
                        + ('2D pixel columns follow.' if include_2d else 'Use include_2d=true for 2D pixels.'))
        total = len(frames)
        if total > self.max_rows:
            frames = frames[:self.max_rows]
            last = motion.t[frames[-1]]
            note.append(f'# Showing the first {self.max_rows} of {total} rows (to t={last:.4f} s). '
                        'Narrow start_s/end_s, request fewer joints, or raise every.')
        indices = [motion.joints.index(n) for n in names]
        lines = note + [','.join(columns)]
        for i in frames:
            row = [f'{motion.t[i]:.4f}']
            for j in indices:
                row += [_cell(v, 4) for v in motion.positions[i, j]]
                if include_2d:
                    pair = motion.image_2d[i, j] if motion.image_2d is not None else (np.nan, np.nan)
                    row += [_cell(v, 1) for v in pair]
            lines.append(','.join(row))
        if total == 0:
            lines.append('# No frames in that interval. The clip spans '
                         f'0 to {motion.t[-1]:.4f} s.')
        return '\n'.join(lines)

    def show_moment(self, clip: str, t: float, joints=None, note=None) -> str:
        summary = library.resolve(clip, self.root)
        motion = library.load_motion(summary['id'], self.root)
        unknown = [j for j in (joints or []) if j not in motion.joints]
        if unknown:
            raise KeyError(f"Unknown joint(s): {', '.join(unknown)}")
        frame = motion.frame_at(float(t))
        snapped = float(motion.t[frame])
        try:
            bridge.show_moment(summary['id'], snapped, joints, note)
        except bridge.BridgeUnavailable as error:
            return f'{error} Frame {frame} is at t={snapped:.4f} s.'
        return f"Showing {summary['title']} at t={snapped:.4f} s (frame {frame}) in the app."


def build_server(root=None):
    from mcp.server.mcpserver import MCPServer

    tools = MotionTools(root)
    server = MCPServer(name='motion-study', title='Motion Study',
                       instructions=guide())

    @server.tool(title='List clips')
    def list_motions() -> str:
        """List processed clips with their id, title, duration, frame count and whether 3D positions exist."""
        return tools.list_motions()

    @server.tool(title='Describe a clip')
    def describe_motion(clip: str) -> str:
        """Clip metadata, coordinate axes, joints, skeleton edges, limits and data availability (no arrays).
        Read this before answering questions about a clip. `clip` is an id or title from list_motions."""
        return tools.describe_motion(clip)

    @server.tool(title='Get joint positions')
    def get_positions(clip: str, joints: list[str] | None = None, start_s: float | None = None,
                      end_s: float | None = None, every: int = 1, include_2d: bool = False) -> str:
        """Joint positions over time as a CSV table: t (s), then x,y,z (m, hip-relative; y up, z toward camera)
        per joint. Blank = unavailable. Limit to the joints and interval you need; `every` keeps every Nth
        frame. Long results are truncated with a note. include_2d adds pixel coordinates."""
        return tools.get_positions(clip, joints, start_s, end_s, every, include_2d)

    @server.tool(title='Show a moment in the app')
    def show_moment(clip: str, t: float, joints: list[str] | None = None, note: str | None = None) -> str:
        """Move the user's open Motion Study app to time t (s), highlight joints, and add a timeline marker
        with a short note. Use it for the moment an answer refers to so the user can check it."""
        return tools.show_moment(clip, t, joints, note)

    @server.resource('motion://agent-guide', name='agent-guide', title='Guide for agents',
                     mime_type='text/markdown')
    def agent_guide() -> str:
        """How to read clips, the coordinate axes, and what the data cannot answer."""
        return guide()

    return server


def serve(root=None) -> None:
    build_server(root).run('stdio')
