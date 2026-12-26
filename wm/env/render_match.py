"""Drawing around the board for recorded frames: the ramp the puck drops from, the countdown, the score header
and the message after a round."""
from __future__ import annotations

import functools

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wm.env.render_iso import _Cam

TILT_DEG = 35.0
_FONT_FRAC = {"countdown": 13 / 64, "banner": 7 / 64, "ui": 9 / 64}

_OUTLINE_COLOR = (255, 178, 90)  # orange outline on all on-screen text, for visibility
_TEXT_COLOUR = (255, 213, 140)
_ISO_FLOOR_COLOR = (34, 39, 54)

RAMP_SIZE_FRAC = 3.5  # ramp square side, in puck radii
DROP_START_FRAC = 2.5  # how far outside the field (in puck radii) the puck visually starts

# (text, hold_seconds) for the "3, 2, 1, GO!" in front of a match
COUNTDOWN_SEQUENCE = [("3", 0.6), ("2", 0.6), ("1", 0.6), ("GO!", 0.5)]


@functools.lru_cache(maxsize=None)
def _fonts_for(frame_size):
    return {name: ImageFont.load_default(size=max(1, round(frame_size * frac)))
            for name, frac in _FONT_FRAC.items()}


def _ramp_polygon_world(cfg, puck_y=None):
    """A square chute straddling the centerline, sitting just outside the
    field above y=0 — same footprint used for its render and for the puck's
    pre-roll path in drop_preroll_frames()."""
    side = cfg.puck_radius * RAMP_SIZE_FRAC
    midx = cfg.width * 0.5
    top = -side
    bottom = 0.0 if puck_y is None else min(0.0, puck_y - cfg.puck_radius * 1.15)
    if bottom <= top:
        return None
    return [(midx - side / 2, top), (midx + side / 2, top),
            (midx + side / 2, bottom), (midx - side / 2, bottom)]


def draw_ramp_iso(draw, cfg, agent_idx, px, puck_y=None):
    poly = _ramp_polygon_world(cfg, puck_y)
    if poly is None:
        return
    cam = _Cam(cfg, agent_idx, px, px, tilt_deg=TILT_DEG)
    pts = [cam.project(x, y)[:2] for x, y in poly]
    draw.polygon(pts, fill=_ISO_FLOOR_COLOR, outline=(60, 66, 86), width=2)


def drop_preroll_frames(o, snap, speed):
    cfg = o.cfg
    midx = cfg.width * 0.5
    entry_y = cfg.puck_radius * 1.3
    start_y = -cfg.puck_radius * DROP_START_FRAC
    dy = max(1.0, speed * cfg.dt)
    n = max(1, int(np.ceil((entry_y - start_y) / dy)))

    saved_pos, saved_vel = o.puck.position, o.puck.velocity
    frames = []
    for i in range(n):
        y = min(entry_y, start_y + dy * i)
        o.puck.position = (midx, y)
        frames.append(snap())
    o.puck.position, o.puck.velocity = saved_pos, saved_vel
    return frames


def _draw_overlay_text(im: Image.Image, text: str, font) -> None:
    """Center `text` on `im` in place, with the standard glow/outline
    styling shared by every on-frame overlay (score header excluded --
    that's panel_frame's own header bar, not this)."""
    dd = ImageDraw.Draw(im, "RGBA")
    l, t, r, b = dd.textbbox((0, 0), text, font=font, stroke_width=1)
    tw, th = r - l, b - t
    cx, cy = im.width / 2, im.height / 2
    dd.text((cx - tw / 2 - l, cy - th / 2 - t), text, fill=(255, 236, 140, 255),
             font=font, stroke_width=1, stroke_fill=_OUTLINE_COLOR)


def panel_frame(arr: np.ndarray, cfg, header_text: str, header_color=_TEXT_COLOUR,
                 overlay_text: str = "", overlay_font=None) -> Image.Image:
    """One view with a header bar above it (score, centered) and, for the message after a round, centered
    text drawn straight on the frame."""
    S = cfg.frame_size
    fonts = _fonts_for(S)
    header_h = max(fonts["ui"].size + 2, round(S * 11 / 64))
    overlay_font = overlay_font or fonts["banner"]

    im = Image.fromarray(arr, "RGB")
    if overlay_text:
        _draw_overlay_text(im, overlay_text, overlay_font)

    out = Image.new("RGB", (S, header_h + S), (10, 11, 15))
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, S, header_h], fill=(22, 25, 34))
    tw = d.textlength(header_text, font=fonts["ui"])
    d.text((S / 2 - tw / 2, 1), header_text, fill=header_color, font=fonts["ui"],
           stroke_width=1, stroke_fill=_OUTLINE_COLOR)
    out.paste(im, (0, header_h))
    return out


def countdown_frames_raw(board: np.ndarray, cfg, fps: float) -> list:
    """The countdown held over one already-rendered view."""
    fonts = _fonts_for(cfg.frame_size)
    out = []
    for text, secs in COUNTDOWN_SEQUENCE:
        im = Image.fromarray(board, "RGB")
        _draw_overlay_text(im, text, fonts["countdown"])
        out += [np.array(im, dtype=np.uint8)] * max(1, round(fps * secs))
    return out
