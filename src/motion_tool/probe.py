"""Decide whether a video can be processed, before any model loads.

Accepted: .mp4, .mov, .m4v containing H.264 or HEVC video. Both decode in OpenCV's
bundled FFmpeg and play natively in the macOS webview, so nothing is transcoded.
"""
from __future__ import annotations

from pathlib import Path

ACCEPTED_EXTENSIONS = ('.mp4', '.mov', '.m4v')
ACCEPTED_CODECS = {'avc1': 'H.264', 'h264': 'H.264', 'x264': 'H.264', 'avc3': 'H.264',
                   'hvc1': 'HEVC', 'hev1': 'HEVC', 'hevc': 'HEVC'}
KNOWN_CODECS = {'apcn': 'ProRes', 'apch': 'ProRes', 'apcs': 'ProRes', 'apco': 'ProRes', 'ap4h': 'ProRes',
                'ap4x': 'ProRes', 'prores': 'ProRes', 'mp4v': 'MPEG-4 Part 2', 'fmp4': 'MPEG-4 Part 2',
                'mjpg': 'Motion JPEG', 'jpeg': 'Motion JPEG', 'av01': 'AV1', 'av1': 'AV1',
                'vp09': 'VP9', 'vp9': 'VP9', 'vp80': 'VP8', 'vp8': 'VP8', 'dvh1': 'Dolby Vision HEVC'}
MIN_FRAMES = 28  # one full 27-frame window plus one
LONG_CLIP_SECONDS = 60.0
FRONTEND_FRAMES_PER_SECOND = 3.2  # measured on an M1 (ROADMAP inference timing, 2026-12-02)
FIXED_OVERHEAD_SECONDS = 20.0  # model loading and writing, rough


def describe_codec(tag: str) -> str:
    key = tag.strip().lower()
    return ACCEPTED_CODECS.get(key) or KNOWN_CODECS.get(key) or (tag.strip() or 'unknown')


def estimate_seconds(frame_count: int) -> float:
    return FIXED_OVERHEAD_SECONDS + frame_count / FRONTEND_FRAMES_PER_SECOND


def _reject(result: dict, reason: str, message: str) -> dict:
    result.update(ok=False, reason=reason, message=message)
    return result


def probe(path) -> dict:
    path = Path(path).expanduser()
    result = {'ok': True, 'reason': None, 'message': None, 'warning': None, 'path': str(path),
              'name': path.name, 'extension': path.suffix.lower()}
    if not path.exists():
        return _reject(result, 'missing', "The file doesn't exist or can't be opened.")
    if path.suffix.lower() not in ACCEPTED_EXTENSIONS:
        return _reject(result, 'extension', "This file type isn't supported. Use an MP4 or MOV video.")

    import cv2  # deferred so `motion probe` on a bad extension stays instant

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return _reject(result, 'unreadable', "The video couldn't be read. It may be damaged or not a video.")
        tag = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, 'little').decode('latin-1').strip('\x00 ')
        codec = describe_codec(tag)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        rotation = float(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)
        result.update(codec_tag=tag, codec=codec, fps=fps, frame_count=frames, rotation_degrees=rotation)
        if tag.lower() not in ACCEPTED_CODECS:
            return _reject(result, 'codec', f"This video uses a codec the app can't read (found: {codec}). "
                                            'Export it as H.264 or HEVC.')
        ok, frame = cap.read()
        if not ok or frame is None:
            return _reject(result, 'unreadable', "The video couldn't be read. It may be damaged or not a video.")
        height, width = frame.shape[:2]  # display orientation: OpenCV applies rotation metadata
        duration = frames / fps if fps > 0 else 0.0
        result.update(width=width, height=height, duration_s=round(duration, 3),
                      estimated_seconds=round(estimate_seconds(frames)))
        if frames < MIN_FRAMES:
            return _reject(result, 'too_short', 'The video is shorter than one second of motion. '
                                                'Use a clip of at least a second.')
        if duration > LONG_CLIP_SECONDS:
            minutes = max(1, round(result['estimated_seconds'] / 60))
            result['warning'] = f'Long clip: processing will take about {minutes} minutes.'
        return result
    finally:
        cap.release()
