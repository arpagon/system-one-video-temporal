"""Render a synchronized 1080p30 System One Video Temporal HUD demo from a clip + Modal JSON results.

Usage:
    python3 scripts/demo/render_xqc_epic.py \\
        --video path/to/input_clip.mp4 \\
        --results path/to/modal_results.json \\
        --output path/to/output_1080p.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess as sp
import time
from pathlib import Path

import cairo as ca
import numpy as np
from scipy.interpolate import PchipInterpolator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 1080p30 synchronized System One Video Temporal HUD.")
    parser.add_argument("--video", type=Path, default=Path("xqc_poses_left.mp4"), help="Cropped input MP4 (638x600).")
    parser.add_argument("--results", type=Path, default=Path("modal_results.json"), help="JSON output from Modal /predict-video.")
    parser.add_argument("--output", type=Path, default=Path("system_one_demo_1080p.mp4"), help="Destination MP4 path.")
    parser.add_argument("--title", type=str, default="SYSTEM ONE VIDEO TEMPORAL", help="Top header title.")
    parser.add_argument("--stage-label", type=str, default="xQc  /  Mocap poses", help="Left stage label.")
    parser.add_argument("--preview-frames", type=int, nargs="*", default=[], help="Optional frame indices to dump as PNGs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src = str(args.video)
    output = str(args.output)
    W, H, FPS = 1920, 1080, 30
    HOLD = 54

    probe = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames",
                "-of",
                "json",
                src,
            ],
            text=True,
        )
    )["streams"][0]
    src_w = int(probe["width"])
    src_h = int(probe["height"])
    N = int(probe["nb_frames"])

    data = json.loads(args.results.read_text())
    keys = ["front_kick", "squat", "back_to_cam", "holds_dustpan", "neg_armor"]
    queries = [next(q for q in data["queries"] if q["_key"] == k) for k in keys]
    D = float(queries[0]["duration"])
    times = [float(q["forward_ms"]) for q in queries]
    total = sum(times)
    thresh = float(queries[0]["thresholds"]["active_high"])

    white = "F7FAFF"
    muted = "A4B2C7"
    sub = "C7D2E4"
    ink = "080A0F"
    palette = ["38BDF8", "34D399", "FBBF24", "C084FC", "94A3B8"]
    blue, mint, gold, purple, slate = palette
    mono = "FiraCode Nerd Font"
    cal = "Cal Sans"
    body = "Lato"

    vx, vy, vw = 46, 201, 798
    vh = vw * src_h / src_w
    rx, rw = 880, 994
    gx, ge = rx + 23, rx + rw - 23
    top, step, ch = 225, 165, 154

    c: ca.Context

    def xat(t: float) -> float:
        return gx + (ge - gx) * t / D

    def rgb(h: str) -> tuple[float, float, float]:
        b = bytes.fromhex(h)
        return (b[0] / 255.0, b[1] / 255.0, b[2] / 255.0)

    def color(h: str, a: float = 1.0) -> None:
        c.set_source_rgba(*rgb(h), a)

    def grad(g: ca.Gradient, stops: list[tuple[float, str, float]]) -> None:
        for pos, col, a in stops:
            g.add_color_stop_rgba(pos, *rgb(col), a)
        c.set_source(g)

    def rr(x: float, y: float, w: float, h: float, r: float) -> None:
        r = min(r, w / 2, h / 2)
        c.new_sub_path()
        for X, Y, A in [(x + w - r, y + r, -0.5), (x + w - r, y + h - r, 0), (x + r, y + h - r, 0.5), (x + r, y + r, 1)]:
            c.arc(X, Y, r, math.pi * A, math.pi * (A + 0.5))
        c.close_path()

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        r: float,
        col: str | None,
        a: float = 1.0,
        border: str | None = None,
        ba: float = 1.0,
        bw: float = 1.0,
    ) -> None:
        rr(x, y, w, h, r)
        if col:
            color(col, a)
            c.fill_preserve()
        if border:
            color(border, ba)
            c.set_line_width(bw)
            c.stroke()
        else:
            c.new_path()

    def line(x: float, y: float, u: float, v: float, col: str, a: float = 1.0, w: float = 1.0) -> None:
        c.move_to(x, y)
        c.line_to(u, v)
        color(col, a)
        c.set_line_width(w)
        c.stroke()

    def disk(x: float, y: float, r: float, col: str, a: float = 1.0) -> None:
        c.arc(x, y, r, 0, 2 * math.pi)
        color(col, a)
        c.fill()

    def halo(x: float, y: float, r: float, col: str, a: float) -> None:
        grad(ca.RadialGradient(x, y, 0, x, y, r), [(0, col, a), (0.35, col, a * 0.48), (1, col, 0)])
        c.arc(x, y, r, 0, math.pi * 2)
        c.fill()

    def font(sz: float, f: str, b: bool = False) -> None:
        c.select_font_face(f, ca.FONT_SLANT_NORMAL, ca.FONT_WEIGHT_BOLD if b else ca.FONT_WEIGHT_NORMAL)
        c.set_font_size(sz)

    def width(s: str, sz: float, f: str = cal, b: bool = False) -> float:
        font(sz, f, b)
        return float(c.text_extents(s).x_advance)

    def txt(
        s: str,
        x: float,
        y: float,
        sz: float,
        col: str = white,
        f: str = cal,
        align: float = 0.0,
        b: bool = False,
        a: float = 1.0,
    ) -> float:
        w = width(s, sz, f, b)
        c.move_to(round(x - w * align), round(y))
        color(col, a)
        c.show_text(s)
        return w

    def glowbox(x: float, y: float, w: float, h: float, r: float, col: str, a: float) -> None:
        if a < 0.001:
            return
        for blur, opacity in [(22, 0.025), (14, 0.045), (8, 0.065), (4, 0.15)]:
            box(x, y, w, h, r, None, border=col, ba=a * opacity, bw=blur)

    def new_surface() -> ca.ImageSurface:
        nonlocal c
        surf = ca.ImageSurface(ca.FORMAT_RGB24, W, H)
        c = ca.Context(surf)
        opts = ca.FontOptions()
        opts.set_antialias(ca.ANTIALIAS_GRAY)
        opts.set_hint_style(ca.HINT_STYLE_SLIGHT)
        opts.set_hint_metrics(ca.HINT_METRICS_OFF)
        c.set_font_options(opts)
        return surf

    def backdrop() -> ca.ImageSurface:
        surf = new_surface()
        color(ink)
        c.paint()
        halo(355, 65, 1020, "183D61", 0.45)
        halo(1650, 700, 1010, "312258", 0.22)
        for x in range(0, W, 36):
            line(x + 0.5, 0, x + 0.5, H, "C3D9FF", 0.033)
        for y in range(0, H, 36):
            line(0, y + 0.5, W, y + 0.5, "C3D9FF", 0.033)
        c.save()
        c.translate(86, 65)
        c.transform(ca.Matrix(1, 0, -0.23, 1, 0, 0))
        for i, (h_bar, co) in enumerate(zip([29, 54, 84, 61, 36], ["4EDDF9", "48C5FF", "639DFF", "9988FF", "C084FC"])):
            box((i - 2) * 15 - 5.5, -h_bar / 2, 11, h_bar, 5.5, co)
        c.restore()
        txt(args.title, 150, 71, 56)
        model_name = data["health"]["model"].split("/")[-1]
        txt(f"{model_name}   ·   1 Forward Pass   ·   0 Decoding Tokens", 152, 106, 25, sub, body, b=True)
        end = 1874
        for i, (s, co, w_pill) in enumerate(
            [("Modal B200", "C4B5FD", 222), ("0 TOKENS", mint, 204), (f"{min(times):.0f}–{max(times):.0f} ms / query", blue, 315)]
        ):
            start = end - w_pill
            glowbox(start, 36, w_pill, 58, 29, co, 0.35)
            box(start, 36, w_pill, 58, 29, "101621", 1, co, 0.36, 1.4)
            box(start, 36, w_pill, 58, 29, co, 0.065)
            x = start + 33
            y = 65
            if i == 0:
                box(x - 11, y - 11, 22, 22, 4, None, border=co, bw=2)
                box(x - 5, y - 5, 10, 10, 2, co)
                for j in (-6, 0, 6):
                    for k in (-1, 1):
                        line(x + j, y + k * 11, x + j, y + k * 15, co, 1, 2)
                        line(x + k * 11, y + j, x + k * 15, y + j, co, 1, 2)
            elif i == 1:
                for k in (0, 6, 12):
                    c.move_to(x - 12, y - 6 + k)
                    c.line_to(x, y + k)
                    c.line_to(x + 12, y - 6 + k)
                    color(co)
                    c.set_line_width(2)
                    c.stroke()
                c.move_to(x - 12, y - 6)
                c.line_to(x, y - 12)
                c.line_to(x + 12, y - 6)
                color(co)
                c.stroke()
            else:
                halo(x, y, 20, co, 0.34)
                for dx, dy in [(2, -16), (-11, 2), (-2, 2), (-5, 16), (11, -3), (2, -3)]:
                    c.line_to(x + dx, y + dy)
                c.close_path()
                color(co)
                c.fill()
            txt(s, (start + end) / 2 + 17, 74, 26, co, cal, 0.5)
            end = start - 18
        line(46, 130.5, 1874, 130.5, sub, 0.16)
        c.move_to(47, 154)
        c.line_to(47, 178)
        c.line_to(66, 166)
        c.close_path()
        color(white)
        c.fill()
        w_lbl = txt(args.stage_label, 82, 176, 31)
        box(82 + w_lbl + 21, 149, 140, 34, 8, "1C2A3E", 1, "608ABC", 0.5)
        txt("ZERO-SHOT", 82 + w_lbl + 91, 173, 20, "C3DFFF", mono, 0.5, True)
        txt(f"/ {D:.1f}s", vw + vx, 175, 23, muted, mono, 1)
        c.save()
        c.translate(vx + 16, 1021)
        c.move_to(-16, 0)
        c.curve_to(-7, -14, 7, -14, 16, 0)
        c.curve_to(7, 14, -7, 14, -16, 0)
        color(sub)
        c.set_line_width(2.2)
        c.stroke()
        disk(0, 0, 5, sub)
        c.restore()
        txt("MODEL INPUT", vx + 46, 1028, 19, muted, mono, b=True)
        line(vx + 201, 1009, vx + 201, 1033, muted, 0.45)
        txt("ZERO ACTION LABELS   ·   ZERO AUDIO   ·   PURE 1-FPS VISION", vx + vw, 1028, 19, white, body, 1, True)
        for j, h_bar in enumerate((11, 24, 17, 30, 13)):
            box(rx + j * 6, 165 - h_bar / 2, 3.6, h_bar, 2, blue)
        txt("EventRanges", rx + 42, 175, 31)
        txt(f"{len(queries)} queries  ·  {total:.0f} ms total GPU", rx + 254, 173, 21, sub, mono)
        c.set_dash([5, 4])
        line(1635, 165.5, 1671, 165.5, muted, 0.9, 1.5)
        c.set_dash([])
        txt(f"{thresh:.2f} threshold", 1873, 173, 21, muted, mono, 1)
        for i in range(1, 22):
            x = xat(i)
            if i % 5:
                line(x, 204, x, 212, muted, 0.44, 1.2)
        for t_tick in [0, 5, 10, 15, 20, D]:
            x = xat(t_tick)
            txt(f"{t_tick}s" if t_tick != D else f"{D:.1f}s", x if t_tick != D else x + 15, 211, 19, sub, mono, 0.5 if t_tick != D else 1)
        return surf

    def ease(k: float) -> float:
        k = min(max(k, 0.0), 1.0)
        return k * k * (3 - 2 * k)

    def velocity(t: float, s: dict) -> float:
        start, end = float(s["start"]), float(s["end"])
        if t < start and start > 1 / FPS:
            return 0.0
        return (1.0 if start < 1 / FPS else ease((t - start) / 0.15)) * ease((end - t) / 0.15)

    def pill(s: str, x: float, y: float, co: str, intensity: float = 0.0, sz: float = 19, f: str = mono) -> float:
        w = width(s, sz, f, True) + 22
        box(x, y, w, 28, 7, co, 0.115 + 0.15 * intensity, co, 0.25 + 0.42 * intensity)
        txt(s, x + 11, y + 21, sz, co if intensity < 0.45 else white, f, b=True)
        return x + w + 10

    class Track:
        def __init__(self, i: int, q: dict):
            self.i = i
            self.q = q
            self.y = top + step * i
            self.co = palette[i]
            self.fn = PchipInterpolator(
                [0.0, *q["timestamps"], D],
                [q["frame_active_probs"][0], *q["frame_active_probs"], q["frame_active_probs"][-1]],
            )
            ts = np.linspace(0.0, D, 501)
            self.pts = [(xat(float(t)), self.py(float(p))) for t, p in zip(ts, self.fn(ts).clip(0, 1))]

        def py(self, p: float) -> float:
            return self.y + 129 - 57 * p

        def shape(self) -> None:
            c.new_path()
            for x, y in self.pts:
                c.line_to(x, y)

        def render(self, t: float, a: float, hold: float) -> float:
            q = self.q
            co = self.co
            y = self.y
            xp = xat(t)
            p = max(0.0, min(1.0, float(self.fn(t))))
            if self.i == 4 and hold > 0:
                co2, light = mint, hold * 0.74
            else:
                co2, light = co, a
            glowbox(rx, y, rw, ch, 18, co2, light)
            box(rx, y, rw, ch, 18, "10141D", 1, "313A49", 1, 1.2)
            if light:
                rr(rx, y, rw, ch, 18)
                grad(ca.LinearGradient(rx, y, rx + rw, y + ch), [(0, co2, 0.125 * light), (0.55, co2, 0.05 * light), (1, co2, 0.1 * light)])
                c.fill()
                box(rx, y, rw, ch, 18, None, border=co2, ba=0.92 * light, bw=2.2)
            box(rx + 20, y + 14, 5, 44, 2.5, co, 0.86)
            txt(q["query"], rx + 39, y + 30, 30, white)
            left = rx + 39
            if not q["spans"]:
                left = pill("[]  CLEAN ABSTENTION", left, y + 38, mint, hold, 18)
            if len(q["spans"]) > 1:
                left = pill(f"{len(q['spans'])}×  MULTI-SPAN", left, y + 38, co, a, 18)
            for s in q["spans"]:
                left = pill(f"[{s['start']:.1f}s, {s['end']:.1f}s)", left, y + 38, co, velocity(t, s), 18)
            for j, (label, val) in enumerate(
                [("p_present", f"{q['p_present']:.2f}"), ("FORWARD", f"{q['forward_ms']:.0f} ms"), ("p(t)", f"{p:.2f}")]
            ):
                mx = rx + 680 + 118 * j
                line(mx - 59, y + 13, mx - 59, y + 57, muted, 0.24)
                txt(label, mx, y + 24, 17 if j < 2 else 19, muted if j < 2 else co, mono, 0.5, True)
                txt(val, mx, y + 54, 24 if j < 2 else 29, sub if j < 2 else co, mono, 0.5, True)
            for tick in [0, 5, 10, 15, 20, D]:
                line(xat(tick), y + 71, xat(tick), y + 139, muted, 0.18)
            c.set_dash([6, 6])
            line(gx, self.py(thresh), ge, self.py(thresh), muted, 0.4, 1.25)
            c.set_dash([])
            c.save()
            c.set_line_join(ca.LINE_JOIN_ROUND)
            self.shape()
            color(co, 0.5)
            c.set_line_width(2.6)
            c.stroke()
            c.rectangle(gx - 1, y + 64, xp - gx + 1, 69)
            c.clip()
            self.shape()
            c.line_to(ge, y + 130)
            c.line_to(gx, y + 130)
            c.close_path()
            grad(ca.LinearGradient(0, y + 72, 0, y + 131), [(0, co, 0.43), (0.75, co, 0.15), (1, co, 0.03)])
            c.fill()
            self.shape()
            for w_s, alpha in [(12, 0.055), (8, 0.12), (5, 0.2), (3.2, 1.0)]:
                color(co, alpha)
                c.set_line_width(w_s)
                c.stroke_preserve()
            c.new_path()
            c.restore()
            box(gx, y + 138, ge - gx, 6, 3, "26303E")
            for s in q["spans"]:
                l_x = xat(s["start"])
                r_x = xat(s["end"])
                v = velocity(t, s)
                box(l_x, y + 137, r_x - l_x, 8, 4, co, 0.48 + 0.52 * v)
                if xp > l_x:
                    box(l_x, y + 137, min(xp, r_x) - l_x, 8, 4, co, 0.74)
                glowbox(l_x, y + 137, r_x - l_x, 8, 4, co, v * 0.74)
            return self.py(p)

    bg = backdrop()
    tracks = [Track(i, q) for i, q in enumerate(queries)]

    def hud(track: Track, idx: int, cy: float, a: float) -> None:
        q = track.q
        co = track.co
        s = q["query"] + (f"  ({idx + 1}/{len(q['spans'])})" if len(q["spans"]) > 1 else "")
        w = width(s, 27) + 222
        x = vx + (vw - w) / 2
        box(x, cy - 29, w, 58, 29, "070C15", 0.945 * a, co, a, 2)
        halo(x + 29, cy, 17, co, 0.45 * a)
        disk(x + 29, cy, 6, co, a)
        txt("DETECTED", x + 48, cy + 8, 21, co, mono, b=True, a=a)
        line(x + 169, cy - 12, x + 169, cy + 12, sub, 0.5 * a)
        txt(s, x + 190, cy + 9, 27, white, a=a)

    def stage(frame: bytearray, t: float, active: list[tuple[Track, int, float]], hold: float) -> None:
        accent = [(tr.co, v) for tr, _, v in active]
        for col, a in accent:
            glowbox(vx - 2, vy - 2, vw + 4, vh + 4, 20, col, a)
        c.save()
        rr(vx, vy, vw, vh, 18)
        c.clip()
        c.save()
        c.translate(vx, vy)
        c.scale(vw / src_w, vw / src_w)
        surf = ca.ImageSurface.create_for_data(frame, ca.FORMAT_RGB24, src_w, src_h)
        c.set_source_surface(surf, 0, 0)
        c.get_source().set_filter(ca.FILTER_BILINEAR)
        c.get_source().set_extend(ca.EXTEND_PAD)
        c.paint()
        c.restore()
        if active or hold:
            grad(
                ca.LinearGradient(0, vy + vh - 180, 0, vy + vh),
                [(0, ink, 0), (1, ink, 0.52 * max(hold, max([a for _, a in accent], default=0.0)))],
            )
            c.paint()
        if hold:
            color(ink, 0.35 * hold)
            c.paint()
        c.restore()
        box(vx - 1, vy - 1, vw + 2, vh + 2, 19, None, border="7F8FA6", ba=0.6, bw=2)
        if accent:
            rr(vx - 1, vy - 1, vw + 2, vh + 2, 19)
            grad(ca.LinearGradient(vx, 0, vx + vw, 0), [(0, *accent[0]), (1, *accent[-1])])
            c.set_line_width(4)
            c.stroke()
            for tr, idx, a in active:
                cy = vy + vh - 52
                if tr.i == 1 and tracks[2].q["spans"]:
                    cy -= 68 * ease((t - tracks[2].q["spans"][0]["start"] + 0.19) / 0.19)
                hud(tr, idx, cy + 6 * (1 - a), a * (1 - hold))
        txt(f"{t:04.1f}s", vx + vw - 114, 175, 28, white, mono, 1, True)
        n_bars = int(queries[0]["num_frames"])
        for i in range(n_bars):
            x = vx + i * vw / n_bars
            box(x, 976, vw / n_bars - 4, 6, 3, "323B49")
            portion = min(max(t / D * n_bars - i, 0.0), 1.0)
            if portion > 0:
                box(x, 976, (vw / n_bars - 4) * portion, 6, 3, "DDE9F8")
        if hold:
            x = vx + vw / 2
            cy = vy + vh - 129 + 24 * (1 - hold)
            box(vx + 22, cy - 102, vw - 44, 204, 24, ink, 0.965 * hold, mint, 0.65 * hold, 1.6)
            txt("Knight armor?", x - 142, cy - 39, 38, white, cal, 0.5, a=hold)
            box(x + 4, cy - 74, 296, 44, 10, mint, 0.16 * hold, mint, 0.48 * hold)
            txt("[] CLEAN ABSTENTION", x + 152, cy - 44, 22, mint, mono, 0.5, True, hold)
            line(vx + 56, cy - 7, vx + vw - 56, cy - 7, sub, 0.2 * hold)
            txt(f"{len(queries)} queries  ·  {total:.0f} ms total GPU", x, cy + 38, 36, white, cal, 0.5, a=hold)
            txt("0 decoding tokens   ·   zero action labels", x, cy + 76, 26, sub, body, 0.5, True, hold)

    def render(frame: bytearray, n: int) -> ca.ImageSurface:
        surf = new_surface()
        c.set_source_surface(bg, 0, 0)
        c.paint()
        t = n / FPS if n < N else D
        hold = ease((n - N + 1) / 10)
        active: list[tuple[Track, int, float]] = []
        points: list[float] = []
        for tr in tracks:
            a = 0.0
            for idx, s in enumerate(tr.q["spans"]):
                v = velocity(t, s) * (1 - hold)
                if v > 0:
                    active.append((tr, idx, v))
                a = max(v, a)
            points.append(tr.render(t, a, hold))
        stage(frame, t, active, hold)
        x = xat(t)
        for j, tr in enumerate(tracks):
            y = tr.y
            line(x, y - 9, x, y + 68, "DAF0FF", 0.14, 1.8)
            for w_l, a_l in [(14, 0.05), (7, 0.09), (3, 0.26), (1.75, 0.9)]:
                line(x, y + 68, x, y + ch + 1, "C6E6FF", a_l, w_l)
            py = points[j]
            co = tr.co
            halo(x, py, 22, co, 0.8)
            disk(x, py, 8, ink)
            disk(x, py, 6.6, co)
            disk(x, py, 3.6, white)
        c.move_to(x - 8, 216)
        c.line_to(x + 8, 216)
        c.line_to(x, 226)
        c.close_path()
        color(white)
        c.fill()
        surf.flush()
        return surf

    preview = set(args.preview_frames)
    start_t = time.monotonic()
    decoder = sp.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", src, "-an", "-vf", "scale=in_color_matrix=bt709", "-f", "rawvideo", "-pix_fmt", "bgra", "-"],
        stdout=sp.PIPE,
    )
    enc = None
    if not preview:
        enc = sp.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-s",
                f"{W}x{H}",
                "-r",
                str(FPS),
                "-pix_fmt",
                "bgra",
                "-i",
                "-",
                "-i",
                src,
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-vf",
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-af",
                f"apad,atrim=duration={(N + HOLD) / FPS:.9f}",
                "-ar",
                "48000",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                output,
            ],
            stdin=sp.PIPE,
        )

    assert decoder.stdout is not None
    frame = bytearray(src_w * src_h * 4)
    surf: ca.ImageSurface | None = None
    for n in range(N + HOLD):
        if n < N:
            assert decoder.stdout.readinto(frame) == len(frame)
        if preview and n not in preview:
            continue
        if n <= N + 10 or preview:
            surf = render(frame, n)
        assert surf is not None
        if preview:
            surf.write_to_png(f"proof_{n}.png")
        else:
            assert enc is not None and enc.stdin is not None
            enc.stdin.write(surf.get_data())
            if n % 100 == 0:
                print(f"frame {n}/{N + HOLD} ({time.monotonic() - start_t:.1f}s)", flush=True)

    assert decoder.wait() == 0
    if enc is not None and enc.stdin is not None:
        enc.stdin.close()
        assert enc.wait() == 0
    print(f"Rendered {output} in {time.monotonic() - start_t:.1f}s")


if __name__ == "__main__":
    main()
