"""Render the Motion Study social demo from an editable TOML script.

All on-screen words, timings and scene order live in the script
(default: demo/video/script.toml). This file only draws what it says.

    .venv/bin/python scripts/make_demo_video.py [script.toml] [--stills]

--stills writes one PNG per scene plus a contact sheet instead of the MP4.
Needs ffmpeg on PATH for the MP4. Display-only smoothing is applied to the
2D skeleton drawn on footage; motion data is never modified.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PLATE = (0x2F, 0x33, 0x37)
WHITE = (0xF2, 0xF3, 0xEE)
SILVER = (0xC9, 0xCC, 0xC6)
SIDE = {"left": (0xE0, 0x70, 0x3A), "right": (0x3F, 0xB6, 0xC8), "centre": WHITE}
GOLD = (0xF0, 0xC6, 0x4A)


def path(p: str) -> Path:
    q = Path(p).expanduser()
    return q if q.is_absolute() else ROOT / q


def side(joint: str) -> str:
    return "left" if joint.startswith("left_") else "right" if joint.startswith("right_") else "centre"


# ── text ────────────────────────────────────────────────────────────────
class Type:
    def __init__(self, cfg: dict):
        font = cfg.get("font", "/System/Library/Fonts/SFNS.ttf")
        self.big = ImageFont.truetype(font, cfg.get("text_size", 64))
        self.small = ImageFont.truetype(font, cfg.get("small_size", 36))
        self.pill = ImageFont.truetype(font, 30)
        for f, weight in ((self.big, 640), (self.small, 450), (self.pill, 590)):
            try:  # set weight by axis name; leave width, optical size etc. at defaults
                axes = f.get_variation_axes()
                f.set_variation_by_axes([
                    weight if a["name"] in (b"Weight", "Weight", b"wght") else
                    min(a["maximum"], max(a["minimum"], f.size * 0.75)) if a["name"] in (b"Optical Size", "Optical Size") else
                    a["default"] for a in axes])
            except Exception:
                pass  # static fonts have no axes

    @staticmethod
    def wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
        lines: list[str] = []
        for para in text.split("\n"):
            line = ""
            for word in para.split():
                trial = f"{line} {word}".strip()
                if draw.textlength(trial, font=font) <= width or not line:
                    line = trial
                else:
                    lines.append(line)
                    line = word
            lines.append(line)
        return lines


def caption_layer(W: int, H: int, ty: Type, text: str, small: str, where: str, label: str = "") -> Image.Image:
    """Transparent RGBA layer with the caption block and an optional corner pill."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    margin = 72
    big_lines = ty.wrap(d, text, ty.big, W - 2 * margin) if text else []
    small_lines = ty.wrap(d, small, ty.small, W - 2 * margin) if small else []
    lh_big = int(ty.big.size * 1.18)
    lh_small = int(ty.small.size * 1.3)
    block = len(big_lines) * lh_big + (18 + len(small_lines) * lh_small if small_lines else 0)
    if where == "center":
        y = (H - block) // 2
    elif where == "top":
        y = 110
    else:  # bottom, over footage: add a soft dark gradient for legibility
        y = H - block - 120
        grad_h = block + 320
        alpha = (np.linspace(0, 1, grad_h) ** 1.6 * 190).astype(np.uint8)
        g = np.zeros((grad_h, W, 4), np.uint8)
        g[..., :3] = 12
        g[..., 3] = alpha[:, None]
        layer.alpha_composite(Image.fromarray(g, "RGBA"), (0, H - grad_h))
    align_center = where in ("center", "top")
    for line in big_lines:
        x = (W - d.textlength(line, font=ty.big)) / 2 if align_center else margin
        d.text((x, y), line, font=ty.big, fill=WHITE + (255,))
        y += lh_big
    if small_lines:
        y += 18
        for line in small_lines:
            x = (W - d.textlength(line, font=ty.small)) / 2 if align_center else margin
            d.text((x, y), line, font=ty.small, fill=SILVER + (255,))
            y += lh_small
    if label:
        tw = d.textlength(label, font=ty.pill)
        x1, y0 = W - 48, 48
        d.rounded_rectangle((x1 - tw - 40, y0, x1, y0 + 56), radius=28, fill=(20, 22, 24, 200))
        d.text((x1 - tw - 20, y0 + 11), label, font=ty.pill, fill=WHITE + (255,))
    return layer


# ── source footage + skeleton ───────────────────────────────────────────
class Footage:
    def __init__(self, clip: Path, motion: Path, W: int, H: int, zoom: float = 0.78):
        cap = cv2.VideoCapture(str(clip))
        self.frames: list[bytes] = []
        self.times: list[float] = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            self.times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            self.frames.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        if not self.frames:
            sys.exit(f"Could not decode {clip}")
        self.times = np.array(self.times)
        self.src_h, self.src_w = cv2.imdecode(np.frombuffer(self.frames[0], np.uint8), cv2.IMREAD_COLOR).shape[:2]

        m = json.loads(motion.read_text())
        self.t = np.array(m["t"], dtype=float)
        self.joints = m["skeleton"]["joints"]
        self.edges = [tuple(e) for e in m["skeleton"]["edges"]]
        pts = np.full((len(self.t), len(self.joints), 2), np.nan)
        for j, name in enumerate(self.joints):
            for i, p in enumerate(m["image_2d"][name]):
                if p is not None:
                    pts[i, j] = p
        self.pts = self._smooth(pts, sigma=1.2)

        # Portrait crop that follows the hips horizontally; fixed vertical framing.
        self.W, self.H = W, H
        ch = int(self.src_h * zoom)
        cw = int(ch * W / H)
        self.crop_size = (cw, ch)
        hips = np.nanmean(self.pts[:, [self.joints.index("left_hip"), self.joints.index("right_hip")], 0], axis=1)
        hips = np.where(np.isnan(hips), np.nanmean(hips), hips)
        self.cx = self._smooth(hips[:, None, None], sigma=6)[:, 0, 0]
        body_y = np.nanmean(self.pts[..., 1])
        # body sits in the upper part of the frame, leaving grass below for the caption
        self.cy = float(np.clip(body_y + ch * 0.14, ch / 2, self.src_h - ch / 2))

    @staticmethod
    def _smooth(a: np.ndarray, sigma: float) -> np.ndarray:
        r = int(3 * sigma)
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        out = np.full_like(a, np.nan)
        for i in range(len(a)):
            lo, hi = max(0, i - r), min(len(a), i + r + 1)
            w = k[lo - i + r: hi - i + r][:, None, None]
            win = a[lo:hi]
            valid = ~np.isnan(win)
            num = np.nansum(win * w, axis=0)
            den = np.sum(valid * w, axis=0)
            out[i] = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        out[np.isnan(a)] = np.nan  # display smoothing never invents missing joints
        return out

    def render(self, t_src: float, skeleton: bool, highlight: list[str]) -> np.ndarray:
        fi = int(np.argmin(np.abs(self.times - t_src)))
        mi = int(np.argmin(np.abs(self.t - t_src)))
        img = cv2.imdecode(np.frombuffer(self.frames[fi], np.uint8), cv2.IMREAD_COLOR)
        cw, ch = self.crop_size
        cx = float(np.clip(self.cx[mi], cw / 2, self.src_w - cw / 2))
        x0, y0 = int(cx - cw / 2), int(self.cy - ch / 2)
        crop = img[y0:y0 + ch, x0:x0 + cw]
        s = self.W / cw
        out = cv2.resize(crop, (self.W, self.H), interpolation=cv2.INTER_CUBIC)
        out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        if not skeleton:
            return out
        # soften the footage slightly so the skeleton reads
        out = (out * 0.72 + np.array(PLATE) * 0.28).astype(np.uint8)
        P = (self.pts[mi] - [x0, y0]) * s
        canvas = out.copy()
        lw = max(4, int(5 * s / 1.6))
        for a, b in self.edges:
            pa, pb = P[self.joints.index(a)], P[self.joints.index(b)]
            if np.isnan(pa).any() or np.isnan(pb).any():
                continue
            sa, sb = side(a), side(b)
            col = SIDE[sa if sa == sb else "centre"]
            cv2.line(canvas, tuple(map(int, pa)), tuple(map(int, pb)), col, lw, cv2.LINE_AA)
        for j, name in enumerate(self.joints):
            p = P[j]
            if np.isnan(p).any():
                continue
            cv2.circle(canvas, tuple(map(int, p)), lw + 2, SIDE[side(name)], -1, cv2.LINE_AA)
            if name in highlight:
                cv2.circle(canvas, tuple(map(int, p)), lw * 5, GOLD, 4, cv2.LINE_AA)
        return canvas


# ── screen recordings ───────────────────────────────────────────────────
def probe_duration(file: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(file)],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


class Clip:
    """A cropped, sped-up, constant-frame-rate proxy of recording segments.

    Screen recordings are variable frame rate, so frames are cut by timestamp
    with ffmpeg rather than by frame index. Proxies are cached next to the script.
    """

    def __init__(self, file: Path, segs, speed: float, crop, fps: int, cache: Path):
        import hashlib
        self.fps = fps
        key = hashlib.sha1(json.dumps([str(file), file.stat().st_mtime, segs, speed, crop, fps]).encode()).hexdigest()[:12]
        self.path = cache / f"{file.stem}-{key}.mp4"
        if not self.path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            parts = []
            vf_crop = f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}," if crop else ""
            for a, b in segs:
                parts.append(f"[0:v]trim=start={a}:end={b},setpts=(PTS-STARTPTS)/{speed},{vf_crop}fps={fps}[s{len(parts)}]")
            graph = ";".join(parts) + ";" + "".join(f"[s{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1[out]"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(file), "-filter_complex", graph, "-map", "[out]",
                            "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p", str(self.path)], check=True)
        self.cap = cv2.VideoCapture(str(self.path))
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.n / fps
        self._pos, self._last = -1, None

    def frame(self, t: float) -> np.ndarray:
        idx = min(self.n - 1, max(0, int(t * self.fps)))
        if idx < self._pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self._pos = idx - 1
        while self._pos < idx:
            ok, f = self.cap.read()
            if not ok:
                break
            self._pos += 1
            self._last = f
        return cv2.cvtColor(self._last, cv2.COLOR_BGR2RGB)


def still_frame(file: Path, t: float, crop, masks) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(file), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    w, h = (int(x) for x in subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(file)],
        capture_output=True, text=True).stdout.strip().split(","))
    frame = np.frombuffer(out, np.uint8)[: w * h * 3].reshape(h, w, 3).copy()
    for x, y, mw, mh in masks:  # paint over e.g. a stray cursor with the colour just left of it
        frame[y:y + mh, x:x + mw] = frame[y + mh // 2, max(0, x - 4)]
    if crop:
        x, y, cw, ch = map(int, crop)
        frame = frame[y:y + ch, x:x + cw]
    return frame


# ── look: background, floating app window, motion ───────────────────────
def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ease_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def backdrop(W: int, H: int) -> np.ndarray:
    """Plate colour with a soft light falloff from the top, so flat areas aren't dead."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((x - W / 2) / W) ** 2 + ((y - H * 0.18) / H) ** 2)
    lift = np.clip(1 - d * 1.6, 0, 1)[..., None] ** 2
    base = np.array(PLATE, np.float32)
    return np.clip(base * 0.86 + lift * np.array([22, 24, 26], np.float32), 0, 255).astype(np.uint8)


_card_cache: dict = {}


def window_card(W: int, H: int, nw: int, nh: int, x0: int, y0: int, radius: int = 22):
    """Anti-aliased rounded mask for the app window and a soft drop shadow."""
    key = (W, H, nw, nh, x0, y0)
    if key not in _card_cache:
        m = Image.new("L", (nw * 2, nh * 2), 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, nw * 2 - 1, nh * 2 - 1), radius * 2, fill=255)
        mask = np.asarray(m.resize((nw, nh), Image.LANCZOS), np.float32)[..., None] / 255
        sh = np.zeros((H, W), np.float32)
        sh[y0 + 18:y0 + nh + 18, x0 + 6:x0 + nw - 6] = 1
        sh = cv2.GaussianBlur(sh, (0, 0), 26)[..., None] * 0.55
        _card_cache[key] = (mask, sh)
    return _card_cache[key]


def place_app(frame: np.ndarray, W: int, H: int, top: int, bottom: int, bg: np.ndarray):
    """Scale the recording into the free area and float it as a rounded window."""
    box_w, box_h = W - 2 * 56, H - top - bottom
    fh, fw = frame.shape[:2]
    s = min(box_w / fw, box_h / fh)
    nw, nh = int(fw * s), int(fh * s)
    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC).astype(np.float32)
    x0, y0 = (W - nw) // 2, top + (box_h - nh) // 2
    mask, shadow = window_card(W, H, nw, nh, x0, y0)
    out = bg.astype(np.float32) * (1 - shadow)
    region = out[y0:y0 + nh, x0:x0 + nw]
    out[y0:y0 + nh, x0:x0 + nw] = region * (1 - mask) + img * mask
    # hairline edge so the window reads against the backdrop
    edge = np.clip(mask - cv2.erode(mask[..., 0], np.ones((3, 3), np.uint8))[..., None], 0, 1)
    out[y0:y0 + nh, x0:x0 + nw] += edge * 38
    return np.clip(out, 0, 255).astype(np.uint8), (x0 + nw / 2, y0 + nh / 2)


def zoom(img: np.ndarray, z: float, centre) -> np.ndarray:
    if abs(z - 1) < 1e-4:
        return img
    cx, cy = centre
    M = np.float32([[z, 0, (1 - z) * cx], [0, z, (1 - z) * cy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def shift_layer(layer: np.ndarray, dy: int, alpha: float) -> np.ndarray:
    """Move an RGBA caption layer down by dy px and scale its opacity."""
    out = np.zeros_like(layer)
    if dy > 0:
        out[dy:] = layer[:-dy]
    else:
        out[:] = layer
    out = out.astype(np.float32)
    out[..., 3] *= alpha
    return out


def over_arr(frame: np.ndarray, layer: np.ndarray) -> np.ndarray:
    a = layer[..., 3:4] / 255
    return (frame * (1 - a) + layer[..., :3] * a).astype(np.uint8)


class Scene:
    """One scene: a base picture over time, a caption that animates in, and a camera push."""

    def __init__(self, n, kind, dur, base, layer, centre, push, transition):
        self.n, self.kind, self.dur, self.base = n, kind, dur, base
        self.layer = np.asarray(layer) if layer is not None else None
        self.centre, self.push, self.transition = centre, push, transition

    def frame(self, t: float, extra_zoom: float = 1.0) -> np.ndarray:
        img = self.base(t)
        z = (1 + self.push * ease(t / max(self.dur, 1e-6))) * extra_zoom
        img = zoom(img, z, self.centre)
        if self.layer is not None:
            e = ease_out((t - 0.12) / 0.5)
            img = over_arr(img, shift_layer(self.layer, int((1 - e) * 34), e))
        return img


# ── scenes ──────────────────────────────────────────────────────────────
def build(script: Path):
    cfg = tomllib.loads(script.read_text())
    v = cfg["video"]
    W, H, fps = v["width"], v["height"], v["fps"]
    ty = Type(v)
    bg = backdrop(W, H)
    footage = None
    scenes: list[Scene] = []
    for n, sc in enumerate(cfg["scene"], 1):
        kind = sc["kind"]
        text, small, label = sc.get("text", ""), sc.get("small", ""), sc.get("label", "")
        trans = sc.get("transition", "zoom")  # how this scene comes in: zoom | fade | cut
        if kind == "card":
            layer = caption_layer(W, H, ty, text, small, "center")
            scenes.append(Scene(n, kind, sc["seconds"], lambda t: bg, layer, (W / 2, H / 2), 0.03, trans))
        elif kind == "footage":
            footage = footage or Footage(path(v["clip"]), path(v["motion"]), W, H, v.get("zoom", 0.78))
            layer = caption_layer(W, H, ty, text, small, "bottom", label)
            sk, hl = sc.get("skeleton", False), sc.get("highlight", [])
            centre = (W / 2, H * 0.42)
            if "freeze_at" in sc:
                fr = footage.render(sc["freeze_at"], sk, hl)
                scenes.append(Scene(n, kind, sc["seconds"], lambda t, f=fr: f, layer, centre, sc.get("push", 0.06), trans))
            else:
                a, b, sp = sc["start"], sc["end"], sc.get("speed", 1.0)
                scenes.append(Scene(n, kind, (b - a) / sp, lambda t, a=a, sp=sp, sk=sk, hl=hl: footage.render(a + t * sp, sk, hl),
                                    layer, centre, sc.get("push", 0.03), trans))
        elif kind == "app":
            file = path(sc["file"])
            layer = caption_layer(W, H, ty, text, small, "top", label)
            # measure caption height so the recording sits below it
            d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
            nl = len(ty.wrap(d, text, ty.big, W - 144)) if text else 0
            ns = len(ty.wrap(d, small, ty.small, W - 144)) if small else 0
            top = 110 + nl * int(ty.big.size * 1.18) + (18 + ns * int(ty.small.size * 1.3) if ns else 0) + 56
            if not file.exists() or probe_duration(file) == 0:
                missing = caption_layer(W, H, ty, f"Recording missing:\n{Path(sc['file']).name}", text, "center", label)
                scenes.append(Scene(n, kind, sc.get("seconds", 3.0), lambda t: (bg * 0.7 + np.array([60, 20, 20])).astype(np.uint8),
                                    missing, (W / 2, H / 2), 0, trans))
                continue
            crop, masks = sc.get("crop"), sc.get("mask", [])
            push = sc.get("push", 0.045)
            if "hold_at" in sc:  # freeze one frame of the recording
                fr, centre = place_app(still_frame(file, sc["hold_at"], crop, masks), W, H, top, 70, bg)
                scenes.append(Scene(n, kind, sc.get("seconds", 3.0), lambda t, f=fr: f, layer, centre, push, trans))
                continue
            sp = sc.get("speed", 1.0)
            segs = sc.get("segments") or [[sc.get("start", 0.0), sc.get("end", 0) or probe_duration(file)]]
            clip = Clip(file, segs, sp, crop, fps, path(v["output"]).parent / ".cache")
            _, centre = place_app(clip.frame(0), W, H, top, 70, bg)
            scenes.append(Scene(n, kind, clip.duration,
                                lambda t, c=clip, top=top: place_app(c.frame(t), W, H, top, 70, bg)[0],
                                layer, centre, push, trans))
        else:
            sys.exit(f"Scene {n}: unknown kind {kind!r}")
    return v, W, H, fps, scenes


def timeline(scenes: list[Scene], overlap: float):
    """Start time of each scene; scenes that don't 'cut' in overlap the previous one."""
    starts, t = [], 0.0
    for i, sc in enumerate(scenes):
        if i and sc.transition != "cut":
            t -= min(overlap, scenes[i - 1].dur / 2, sc.dur / 2)
        starts.append(t)
        t += sc.dur
    return starts, t


def compose(scenes: list[Scene], starts: list[float], T: float, overlap: float) -> np.ndarray:
    active = [i for i, s in enumerate(starts) if s <= T < s + scenes[i].dur]
    if not active:
        active = [len(scenes) - 1]
    if len(active) == 1:
        i = active[0]
        return scenes[i].frame(min(T - starts[i], scenes[i].dur - 1e-6))
    a, b = active[-2], active[-1]  # outgoing, incoming
    span = starts[a] + scenes[a].dur - starts[b]
    p = ease((T - starts[b]) / max(span, 1e-6))
    if scenes[b].transition == "zoom":  # push through: old scales up as it fades, new settles in
        out = scenes[a].frame(T - starts[a], 1 + 0.08 * p)
        inc = scenes[b].frame(T - starts[b], 0.94 + 0.06 * p)
    else:
        out = scenes[a].frame(T - starts[a])
        inc = scenes[b].frame(T - starts[b])
    return (out * (1 - p) + inc * p).astype(np.uint8)


def add_music(video: Path, v: dict, total: float) -> None:
    music = path(v["music"])
    if not music.exists():
        print(f"Music file not found, skipping: {music}")
        return
    vol = v.get("music_volume", 0.6)
    start = v.get("music_start", 0.0)
    fade_out = v.get("music_fade_out", 2.0)
    tmp = video.with_suffix(".music.mp4")
    af = (f"afade=t=in:st=0:d={v.get('music_fade_in', 0.8)},"
          f"afade=t=out:st={max(0.0, total - fade_out)}:d={fade_out},volume={vol}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-ss", str(start), "-i", str(music),
                    "-map", "0:v", "-map", "1:a", "-af", af, "-t", f"{total:.3f}",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(video)
    print(f"Mixed in {music.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("script", nargs="?", default=str(ROOT / "demo/video/script.toml"))
    ap.add_argument("--stills", action="store_true", help="one PNG per scene + contact sheet, no MP4")
    args = ap.parse_args()
    v, W, H, fps, scenes = build(Path(args.script))
    overlap = v.get("transition_seconds", 0.45)
    starts, total = timeline(scenes, overlap)
    print(f"{len(scenes)} scenes, {total:.1f} s")

    if args.stills:
        out_dir = path(v["output"]).with_suffix("").parent / "stills"
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("scene-*.png"):
            old.unlink()
        thumbs = []
        for sc in scenes:
            img = Image.fromarray(sc.frame(sc.dur * 0.6))
            img.save(out_dir / f"scene-{sc.n:02d}-{sc.kind}.png")
            thumbs.append(img.resize((W // 4, H // 4)))
        cols = 5
        rows = math.ceil(len(thumbs) / cols)
        sheet = Image.new("RGB", (cols * (W // 4 + 12) + 12, rows * (H // 4 + 12) + 12), (20, 20, 20))
        for i, th in enumerate(thumbs):
            sheet.paste(th, (12 + (i % cols) * (W // 4 + 12), 12 + (i // cols) * (H // 4 + 12)))
        sheet.save(out_dir / "contact-sheet.png")
        print(f"Stills in {out_dir}")
        return

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg not found: brew install ffmpeg")
    out = path(v["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
         "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE,
    )
    n_frames = round(total * fps)
    for i in range(n_frames):
        proc.stdin.write(compose(scenes, starts, i / fps, overlap).tobytes())
    proc.stdin.close()
    proc.wait()
    if v.get("music"):
        add_music(out, v, total)
    print(f"Wrote {out} ({total:.1f} s)")


if __name__ == "__main__":
    main()
