"""Live Gradio 7 Native WebRTC Demo for System One Qwen4-35B-A3B Temporal Event Decisions.

Architecture:
  Browser Webcam --(Gradio 7 WebRTC, transport="webrtc", per-session queue)-->
  AsyncVideoStreamHandler (16s 1-fps ring buffer per session) --(non-blocking HTTP)-->
  Modal 1xB200 Serverless API (Qwen/Qwen4-35B-A3B + arpagon/qwen4-35b-a3b-temporal-s1, ~180 ms, 0 decoding tokens) -->
  Live calibrated HUD overlaid back over WebRTC + structured JSON telemetry.

No visitor sign-in required: TURN relay credentials are issued server-side using the Space's
encrypted HF_TURN_TOKEN secret (falling back cleanly to public STUN if unavailable).
"""

from __future__ import annotations

import asyncio
import base64
import html
import io
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import httpx
import numpy as np
from gradio.streaming import AsyncVideoStreamHandler
from PIL import Image

MODAL_API_BASE = os.environ.get(
    "MODAL_API_BASE",
    "https://s-28179--halo-qwen4-temporal-s1.us-east.modal.run",
).rstrip("/")
WRITEUP_SPACE_URL = "https://huggingface.co/spaces/arpagon/qwen4-temporal-s1"
MODEL_REPO_URL = "https://huggingface.co/arpagon/qwen4-35b-a3b-temporal-s1"
DATASET_REPO_URL = "https://huggingface.co/datasets/arpagon/halo-temporal-s1-dataset"

RING_BUFFER_MAX_FRAMES = 16
SAMPLE_INTERVAL_S = 1.0
POLL_INTERVAL_S = 1.35

PRESET_QUERIES = [
    "person raises both hands",
    "person waves at the camera",
    "person drinks from a cup or bottle",
    "person holds up a phone",
    "person stands up or leaves the frame",
    "person smiles and gives a thumbs up",
]

STUN_FALLBACK: dict[str, Any] = {
    "iceServers": [
        {"urls": ["stun:stun.cloudflare.com:3478", "stun:stun.l.google.com:19302"]},
    ]
}


async def get_turn_credentials() -> dict[str, Any]:
    """Fetch short-lived Cloudflare TURN/STUN credentials server-side (no visitor login needed)."""
    if not os.environ.get("SPACE_ID") and not os.environ.get("FORCE_TURN"):
        return {}
    token = os.environ.get("HF_TURN_TOKEN") or os.environ.get("HF_TOKEN")
    if not token:
        return STUN_FALLBACK
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                "https://fastrtc-turn-service.hf.space/credentials",
                headers={"Authorization": f"Bearer {token}"},
                params={"ttl": 600},
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("iceServers"):
                return data
    except Exception:
        pass
    return STUN_FALLBACK


def _encode_frame_b64(frame_rgb: np.ndarray, *, max_side: int = 280, quality: int = 75) -> str:
    h, w = frame_rgb.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
        resized = cv2.resize(
            frame_rgb,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = frame_rgb
    buf = io.BytesIO()
    Image.fromarray(resized).save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_hud(
    frame_rgb: np.ndarray,
    *,
    query: str,
    buf_len: int,
    status: str,
    result: dict[str, Any] | None,
    active_threshold: float,
) -> np.ndarray:
    """Render crisp, legible System One telemetry HUD directly onto the outgoing WebRTC RGB frame."""
    out = frame_rgb.copy()
    h, w = out.shape[:2]
    if h < 120 or w < 180:
        return out

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_sm = max(0.38, min(0.55, w / 1150.0))
    scale_md = max(0.46, min(0.68, w / 920.0))

    # --- Top translucent header bar ---
    top_h = max(46, int(h * 0.13))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, top_h), (18, 19, 22), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0.0, out)

    p_pres = float(result["p_present"]) if result else None
    present = bool(result["present"]) if result else False
    fwd_ms = float(result["forward_ms"]) if result else None

    if result is None:
        badge_bg = (55, 65, 81)
        badge_txt = f"BUFFER {buf_len}/{RING_BUFFER_MAX_FRAMES}s" if buf_len < 2 else status[:24]
    elif present:
        badge_bg = (15, 118, 110)  # emerald-teal
        badge_txt = f"DETECTED  p={p_pres:.2f}"
    else:
        badge_bg = (71, 85, 105)
        badge_txt = f"ABSENT  p={p_pres:.2f}"

    q_display = query if len(query) <= 44 else (query[:41] + "...")
    cv2.putText(
        out,
        f'SYSTEM ONE  |  Query: "{q_display}"',
        (12, int(top_h * 0.42)),
        font,
        scale_sm,
        (244, 244, 240),
        1,
        cv2.LINE_AA,
    )

    lat_str = f"{fwd_ms:.0f} ms (0 tok)" if fwd_ms is not None else status
    cv2.putText(
        out,
        f"Qwen4-35B-A3B on Modal B200  |  Window: {buf_len}s  |  {lat_str}",
        (12, int(top_h * 0.82)),
        font,
        scale_sm * 0.92,
        (203, 213, 225),
        1,
        cv2.LINE_AA,
    )

    # Right-aligned state pill
    (tw, th), _ = cv2.getTextSize(badge_txt, font, scale_md * 0.86, 2)
    pill_w = tw + 20
    pill_h = max(24, th + 12)
    px1 = max(10, w - pill_w - 12)
    py1 = max(6, (top_h - pill_h) // 2)
    cv2.rectangle(out, (px1, py1), (px1 + pill_w, py1 + pill_h), badge_bg, -1)
    cv2.putText(
        out,
        badge_txt,
        (px1 + 10, py1 + pill_h - 8),
        font,
        scale_md * 0.86,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # --- Bottom calibrated probability sparkline & spans bar ---
    bot_h = max(58, int(h * 0.18))
    y0 = h - bot_h
    overlay2 = out.copy()
    cv2.rectangle(overlay2, (0, y0), (w, h), (18, 19, 22), -1)
    cv2.addWeighted(overlay2, 0.76, out, 0.24, 0.0, out)

    pad_x = 14
    plot_x0 = pad_x
    plot_x1 = w - pad_x
    plot_y0 = y0 + 18
    plot_y1 = h - 18
    plot_w = max(1, plot_x1 - plot_x0)
    plot_h = max(10, plot_y1 - plot_y0)

    # Subtle frame and threshold line
    cv2.rectangle(out, (plot_x0, plot_y0), (plot_x1, plot_y1), (60, 64, 72), 1)
    thr_y = int(round(plot_y1 - active_threshold * plot_h))
    cv2.line(out, (plot_x0, thr_y), (plot_x1, thr_y), (180, 120, 60), 1, cv2.LINE_AA)

    if result and result.get("frame_active_probs"):
        probs = result["frame_active_probs"]
        dur = max(float(result.get("duration") or 1.0), 1e-3)
        ts_list = result.get("timestamps") or [i for i in range(len(probs))]

        # Shade predicted half-open intervals [start, end)
        for sp in result.get("spans", []):
            sx = plot_x0 + int(round((float(sp["start"]) / dur) * plot_w))
            ex = plot_x0 + int(round((float(sp["end"]) / dur) * plot_w))
            sx = max(plot_x0, min(plot_x1, sx))
            ex = max(sx + 2, min(plot_x1, ex))
            span_ov = out.copy()
            cv2.rectangle(span_ov, (sx, plot_y0), (ex, plot_y1), (15, 118, 110), -1)
            cv2.addWeighted(span_ov, 0.42, out, 0.58, 0.0, out)
            cv2.rectangle(out, (sx, plot_y0), (ex, plot_y1), (45, 212, 191), 1)

        # Draw calibrated p_active(t) curve
        pts = []
        for t_val, p_val in zip(ts_list, probs):
            x = plot_x0 + int(round((float(t_val) / dur) * plot_w))
            y = plot_y1 - int(round(max(0.0, min(1.0, float(p_val))) * plot_h))
            pts.append([max(plot_x0, min(plot_x1, x)), max(plot_y0, min(plot_y1, y))])
        if len(pts) >= 2:
            cv2.polylines(out, [np.array(pts, dtype=np.int32)], False, (251, 146, 60), 2, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(out, (px, py), 2, (254, 215, 170), -1)

        spans = result.get("spans", [])
        if spans:
            span_txt = ", ".join(f"[{s['start']:.1f}s, {s['end']:.1f}s) p={s['p']:.2f}" for s in spans[:3])
        else:
            span_txt = "[] (no event above threshold in rolling window)"
        cv2.putText(
            out,
            f"Rolling {dur:.0f}s calibrated p_active(t)  |  Spans: {span_txt}",
            (pad_x, y0 + 13),
            font,
            scale_sm * 0.85,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            out,
            f"Collecting rolling 1-fps frames ({buf_len}s) — {status}",
            (pad_x, y0 + 13),
            font,
            scale_sm * 0.85,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        out,
        f"t=0s (oldest)",
        (pad_x, h - 4),
        font,
        scale_sm * 0.78,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"now",
        (w - pad_x - 30, h - 4),
        font,
        scale_sm * 0.78,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    return out


def _format_telemetry_md(status: str, result: dict[str, Any] | None, query: str) -> str:
    if result is None:
        return f"**Status:** `{status}`\n\nQuery: *\"{query}\"*\n\nWaiting for at least 2 seconds of rolling webcam frames (or Modal B200 cold start on first request, ~45s)."
    badge = "🟢 **EVENT PRESENT**" if result["present"] else "⚪ **ABSENT (Clean Abstention)**"
    spans = result.get("spans", [])
    if spans:
        span_lines = "\n".join(
            f"- `[{s['start']:.2f}s, {s['end']:.2f}s)` — confidence `{s['p']:.3f}`"
            for s in spans
        )
    else:
        span_lines = "- `[]` *(no intervals above threshold)*"
    return (
        f"{badge} · `p_present = {result['p_present']:.3f}`\n\n"
        f"**Query:** *\"{result['query']}\"*\n\n"
        f"**Intervals in rolling {result['duration']:.1f}s window:**\n{span_lines}\n\n"
        f"**Latency:** GPU forward `{result['forward_ms']:.1f} ms` · end-to-end `{result['total_ms']:.1f} ms` · "
        f"**Decoding tokens:** `0` · **Frames:** `{result['num_frames']}`"
    )


class TemporalS1StreamHandler(AsyncVideoStreamHandler):
    """Stateful per-session Gradio 7 WebRTC handler backed by Modal 1xB200 System One."""

    def __init__(self) -> None:
        super().__init__(fps=15)
        self.latest_frame: np.ndarray | None = None
        self.ring_buffer: deque[tuple[float, str]] = deque(maxlen=RING_BUFFER_MAX_FRAMES)
        self.last_sample_ts: float = 0.0
        self.query: str = PRESET_QUERIES[0]
        self.presence_threshold: float = 0.60
        self.active_threshold: float = 0.65
        self.status: str = "Starting stream..."
        self.last_result: dict[str, Any] | None = None
        self.telemetry_dirty: bool = True
        self._client: httpx.AsyncClient | None = None
        self._poll_task: asyncio.Task[None] | None = None
        self._closed: bool = False

    async def start_up(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0))
        self.status = "Connected · buffering frames"
        self.telemetry_dirty = True
        self._poll_task = asyncio.create_task(self._inference_loop())

    async def video_receive(
        self,
        frame: np.ndarray,
        query: str = PRESET_QUERIES[0],
        presence_threshold: float = 0.60,
        active_threshold: float = 0.65,
    ) -> None:
        self.latest_frame = frame
        q_clean = (query or "").strip() or PRESET_QUERIES[0]
        if q_clean != self.query:
            self.query = q_clean
            self.telemetry_dirty = True
        self.presence_threshold = float(presence_threshold)
        self.active_threshold = float(active_threshold)

        now = time.monotonic()
        if now - self.last_sample_ts >= SAMPLE_INTERVAL_S:
            self.last_sample_ts = now
            b64 = _encode_frame_b64(frame, max_side=280, quality=74)
            self.ring_buffer.append((now, b64))

    async def _inference_loop(self) -> None:
        assert self._client is not None
        while not self._closed:
            await asyncio.sleep(POLL_INTERVAL_S)
            if len(self.ring_buffer) < 2:
                continue
            snapshot = list(self.ring_buffer)
            t0 = snapshot[0][0]
            timestamps = [round(t - t0, 2) for t, _ in snapshot]
            duration = max(timestamps[-1] + 1.0, float(len(snapshot)))
            frames_b64 = [b for _, b in snapshot]
            payload = {
                "query": self.query,
                "frames_b64": frames_b64,
                "timestamps": timestamps,
                "duration": duration,
                "presence_threshold": self.presence_threshold,
                "active_threshold": self.active_threshold,
            }
            if self.last_result is None:
                self.status = "Waking Modal B200..."
                self.telemetry_dirty = True
            try:
                resp = await self._client.post(f"{MODAL_API_BASE}/predict-frames", json=payload)
                resp.raise_for_status()
                self.last_result = resp.json()
                self.status = f"LIVE · {self.last_result['forward_ms']:.0f} ms"
                self.telemetry_dirty = True
            except httpx.ReadTimeout:
                self.status = "B200 cold start still warming..."
                self.telemetry_dirty = True
            except Exception as exc:
                self.status = f"API retry: {type(exc).__name__}"
                self.telemetry_dirty = True

    async def video_emit(self) -> Any:
        if self.latest_frame is None:
            return None
        annotated = _draw_hud(
            self.latest_frame,
            query=self.query,
            buf_len=len(self.ring_buffer),
            status=self.status,
            result=self.last_result,
            active_threshold=self.active_threshold,
        )
        if self.telemetry_dirty:
            self.telemetry_dirty = False
            md = _format_telemetry_md(self.status, self.last_result, self.query)
            js = self.last_result or {"status": self.status, "buffered_frames": len(self.ring_buffer)}
            return (annotated, md, js)
        return (annotated, gr.skip(), gr.skip())

    async def shutdown(self) -> None:
        self._closed = True
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        if self._client is not None:
            await self._client.aclose()


async def wake_modal_gpu() -> str:
    """Ping Modal B200 /health to warm the scale-to-zero container before streaming."""
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.get(f"{MODAL_API_BASE}/health")
            resp.raise_for_status()
            d = resp.json()
        dt = time.perf_counter() - t0
        return (
            f"🟢 **Modal `1×B200` Ready** ({dt:.1f}s ping) · Model: `{d['model']}` + `{d['adapter']}` · "
            f"Warmup forward pass: `{d['warmup_ms']:.1f} ms` (`0` decoding tokens) · Served: `{d['requests_served']}`"
        )
    except Exception as exc:
        return f"🟠 **GPU Wake Error:** `{exc}` — try again in a few seconds."


def _render_clip_timeline_html(res: dict[str, Any]) -> str:
    dur = max(float(res.get("duration") or 1.0), 1e-3)
    ts = res.get("timestamps", [])
    probs = res.get("frame_active_probs", [])
    spans = res.get("spans", [])
    thr = float(res.get("thresholds", {}).get("active_high", 0.65))
    w, h = 760, 150
    pad_l, pad_r, pad_t, pad_b = 42, 16, 18, 28
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    span_rects = []
    for sp in spans:
        x1 = pad_l + (float(sp["start"]) / dur) * pw
        x2 = pad_l + (float(sp["end"]) / dur) * pw
        span_rects.append(
            f'<rect x="{x1:.1f}" y="{pad_t}" width="{max(3.0, x2 - x1):.1f}" height="{ph}" '
            f'fill="rgba(15,118,110,0.22)" stroke="#0f766e" stroke-width="1.5" rx="3"/>'
        )
    pts = " ".join(
        f"{pad_l + (float(t) / dur) * pw:.1f},{pad_t + (1.0 - float(p)) * ph:.1f}"
        for t, p in zip(ts, probs)
    )
    thr_y = pad_t + (1.0 - thr) * ph
    thumbs_html = ""
    if res.get("thumbnails"):
        cards = "".join(
            f'<div style="flex:0 0 auto;text-align:center;">'
            f'<img src="data:image/jpeg;base64,{th["b64"]}" style="height:64px;border-radius:5px;border:1px solid var(--border-color-primary, #3f3f46);display:block;"/>'
            f'<div style="font-family:monospace;font-size:11px;color:var(--body-text-color-subdued, #a1a1aa);margin-top:2px;">{th["t"]:.1f}s</div></div>'
            for th in res["thumbnails"]
        )
        thumbs_html = f'<div style="display:flex;gap:6px;overflow-x:auto;padding-bottom:8px;margin-bottom:10px;">{cards}</div>'

    badge = (
        f'<span style="background:#0f766e;color:#ffffff !important;padding:3px 9px;border-radius:999px;font-weight:600;font-size:12px;">'
        f'PRESENT · p={res["p_present"]:.3f}</span>'
        if res["present"]
        else f'<span style="background:#475569;color:#ffffff !important;padding:3px 9px;border-radius:999px;font-weight:600;font-size:12px;">'
        f'ABSENT · p={res["p_present"]:.3f}</span>'
    )
    q_esc = html.escape(str(res.get("query", "")))
    return f"""
    <div class="clip-card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <div>{badge} <span style="margin-left:8px;font-size:14px;color:var(--body-text-color);">Query: <strong style="color:var(--body-text-color);">&ldquo;{q_esc}&rdquo;</strong></span></div>
        <div style="font-family:monospace;font-size:12px;color:var(--body-text-color-subdued);">
          GPU forward: <strong style="color:var(--body-text-color);">{res["forward_ms"]:.1f} ms</strong> · 0 tokens · {res["num_frames"]} frames / {dur:.1f}s
        </div>
      </div>
      {thumbs_html}
      <svg viewBox="0 0 {w} {h}" class="clip-svg">
        {''.join(span_rects)}
        <line x1="{pad_l}" y1="{thr_y:.1f}" x2="{w - pad_r}" y2="{thr_y:.1f}" stroke="#ea580c" stroke-dasharray="4 4" stroke-width="1"/>
        <text x="6" y="{thr_y + 4:.1f}" font-size="10" fill="#ea580c" font-family="monospace">{thr:.2f}</text>
        <text x="8" y="{pad_t + 8}" font-size="10" fill="#9ca3af" font-family="monospace">1.0</text>
        <text x="8" y="{pad_t + ph}" font-size="10" fill="#9ca3af" font-family="monospace">0.0</text>
        <polyline fill="none" stroke="#f97316" stroke-width="2.4" points="{pts}"/>
        <text x="{pad_l}" y="{h - 8}" font-size="10" fill="#9ca3af" font-family="monospace">0.0s</text>
        <text x="{w - pad_r - 36}" y="{h - 8}" font-size="10" fill="#9ca3af" font-family="monospace">{dur:.1f}s</text>
      </svg>
    </div>
    """


async def analyze_uploaded_clip(
    video_path: str | None,
    query: str,
    presence_threshold: float,
    active_threshold: float,
) -> tuple[str, dict[str, Any]]:
    if not video_path:
        return "<p style='color:#b91c1c;'>Please upload a short video clip first (MP4/WebM/MOV, max 25 MB).</p>", {}
    q = (query or "").strip()
    if not q:
        return "<p style='color:#b91c1c;'>Please enter an event query.</p>", {}
    p = Path(video_path)
    raw = p.read_bytes()
    if len(raw) > 25 * 1024 * 1024:
        return "<p style='color:#b91c1c;'>Clip exceeds 25 MB limit.</p>", {}
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(
                f"{MODAL_API_BASE}/predict-video",
                files={"video": (p.name, raw, "application/octet-stream")},
                data={
                    "query": q,
                    "fps": "1.0",
                    "max_frames": "32",
                    "presence_threshold": str(presence_threshold),
                    "active_threshold": str(active_threshold),
                    "include_thumbnails": "true",
                },
            )
            resp.raise_for_status()
            res = resp.json()
        html_out = _render_clip_timeline_html(res)
        clean_json = {k: v for k, v in res.items() if k != "thumbnails"}
        return html_out, clean_json
    except Exception as exc:
        return f"<p style='color:#b91c1c;'>Inference error: {html.escape(str(exc))}</p>", {"error": str(exc)}


CUSTOM_CSS = """
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.hero-banner {
    background: var(--background-fill-secondary, #18181b) !important;
    border: 1px solid var(--border-color-primary, #27272a) !important;
    border-left: 4px solid #ea580c !important;
    border-radius: 12px !important;
    padding: 20px 24px !important;
    margin-bottom: 12px !important;
    color: var(--body-text-color, #f4f4f5) !important;
}
.hero-banner h1 {
    margin: 0 0 8px 0 !important;
    font-size: 1.48rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    color: var(--body-text-color, #f4f4f5) !important;
    line-height: 1.25 !important;
}
.hero-banner p {
    margin: 0 0 14px 0 !important;
    color: var(--body-text-color-subdued, #a1a1aa) !important;
    font-size: 0.94rem !important;
    line-height: 1.55 !important;
}
.hero-banner strong {
    color: var(--body-text-color, #f4f4f5) !important;
    font-weight: 600 !important;
}
.hero-banner code {
    background: var(--background-fill-primary, #09090b) !important;
    color: #fb923c !important;
    border: 1px solid var(--border-color-primary, #27272a) !important;
    padding: 1px 6px !important;
    border-radius: 5px !important;
    font-size: 0.85em !important;
}
.hero-pills {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
    font-size: 0.82rem !important;
}
.hero-pills a,
.hero-pills span {
    display: inline-flex !important;
    align-items: center !important;
    background: var(--background-fill-primary, #09090b) !important;
    border: 1px solid var(--border-color-primary, #3f3f46) !important;
    border-radius: 999px !important;
    padding: 5px 12px !important;
    color: var(--body-text-color, #e4e4e7) !important;
    text-decoration: none !important;
    font-weight: 500 !important;
    transition: border-color 0.15s ease, background 0.15s ease !important;
}
.hero-pills a:hover {
    border-color: #ea580c !important;
    color: #fb923c !important;
    text-decoration: none !important;
}
.hero-pills a.primary-link {
    background: #c2410c !important;
    border-color: #c2410c !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
.hero-pills a.primary-link:hover {
    background: #9a3412 !important;
    border-color: #9a3412 !important;
    color: #ffffff !important;
}
.clip-card {
    background: var(--background-fill-secondary, #18181b) !important;
    border: 1px solid var(--border-color-primary, #27272a) !important;
    border-radius: 12px !important;
    padding: 16px !important;
    font-family: system-ui, -apple-system, sans-serif !important;
    color: var(--body-text-color, #f4f4f5) !important;
}
.clip-svg {
    width: 100%;
    height: auto;
    display: block;
    background: var(--background-fill-primary, #09090b);
    border-radius: 8px;
    border: 1px solid var(--border-color-primary, #27272a);
}
.preset-row button {
    font-size: 0.82rem !important;
}
"""

with gr.Blocks(title="System One Qwen4-35B-A3B · Gradio 7 WebRTC") as demo:
    gr.HTML(
        f"""
        <div class="hero-banner">
          <h1>System One Video Temporal Event Decisions · Live Gradio 7 WebRTC</h1>
          <p>
            <strong>Qwen4-35B-A3B</strong> post-trained in <strong>Halo</strong> to detect arbitrary natural-language events
            and emit calibrated <code>[start, end)</code> intervals in <strong>one forward pass (~180 ms, 0 decoding tokens)</strong>
            on a serverless <strong>Modal 1&times;B200</strong> GPU &mdash; streamed live over <strong>Gradio 7 native WebRTC</strong>
            (<code>AsyncVideoStreamHandler</code> + per-session turn queue, no sign-in required).
          </p>
          <div class="hero-pills">
            <a class="primary-link" href="{WRITEUP_SPACE_URL}" target="_blank">Full Writeup &amp; Sealed Explorer &rarr;</a>
            <a href="{MODEL_REPO_URL}" target="_blank">HF Model (LoRA + Head)</a>
            <a href="{DATASET_REPO_URL}" target="_blank">HF Dataset</a>
            <span>Team lead: @arpagon</span>
            <span>Platforms: Modal &middot; Hugging Face</span>
          </div>
        </div>
        """
    )

    with gr.Row(equal_height=False):
        wake_btn = gr.Button("Wake Modal B200 GPU (~45s cold / ~180 ms warm)", variant="secondary", scale=1)
        gpu_status = gr.Markdown(
            "⚪ **Modal `1×B200` serverless** (`min_containers=0`, `scaledown_window=180s`). Click **Wake** or start streaming directly."
        )
    wake_btn.click(fn=wake_modal_gpu, outputs=[gpu_status])

    with gr.Tabs():
        with gr.Tab("Live Webcam Stream (Gradio 7 Native WebRTC)"):
            gr.Markdown(
                "Turn on your webcam and type any action. Each visitor gets a stateful 16-second 1-fps ring buffer "
                "scheduled on **Gradio 7's native WebRTC per-session queue** (`concurrency_limit=1`, `time_limit=90s`)."
            )
            with gr.Row():
                with gr.Column(scale=3):
                    webcam = gr.Image(
                        label="Live Webcam + System One Calibrated HUD (WebRTC)",
                        sources=["webcam"],
                        streaming=True,
                    )
                with gr.Column(scale=2):
                    query_box = gr.Textbox(
                        label="Event Query (update live while streaming)",
                        value=PRESET_QUERIES[0],
                        placeholder="e.g., person raises both hands",
                    )
                    gr.Markdown("**Quick presets:**")
                    with gr.Row(elem_classes=["preset-row"]):
                        p_btns = [gr.Button(q, size="sm") for q in PRESET_QUERIES[:3]]
                    with gr.Row(elem_classes=["preset-row"]):
                        p_btns += [gr.Button(q, size="sm") for q in PRESET_QUERIES[3:]]
                    for btn, q_text in zip(p_btns, PRESET_QUERIES):
                        btn.click(fn=lambda s=q_text: s, outputs=[query_box])

                    with gr.Accordion("Calibration Thresholds (Validated Defaults)", open=False):
                        pres_slider = gr.Slider(
                            label="Presence threshold (p_present)",
                            minimum=0.10,
                            maximum=0.90,
                            step=0.05,
                            value=0.60,
                        )
                        act_slider = gr.Slider(
                            label="Active interval threshold (p_active)",
                            minimum=0.10,
                            maximum=0.90,
                            step=0.05,
                            value=0.65,
                        )

                    telemetry_md = gr.Markdown("**Status:** Ready — click the webcam record icon to begin WebRTC stream.")
                    raw_json = gr.JSON(label="Live System One Output Contract (0 decoding tokens)")

            webcam.stream(
                fn=TemporalS1StreamHandler,
                inputs=[webcam, query_box, pres_slider, act_slider],
                outputs=[webcam, telemetry_md, raw_json],
                transport=gr.WebRTCOptions(
                    rtc_configuration=get_turn_credentials,
                    video_bitrate={"min": 800, "start": 1400, "max": 2500},
                    output_every=0.25,
                ),
                time_limit=90,
                concurrency_limit=1,
            )

        with gr.Tab("Upload Short Video Clip (No Webcam Needed)"):
            gr.Markdown(
                "Upload any short `.mp4` / `.webm` / `.mov` clip (<= 25 MB) and query any natural-language event. "
                "Runs the exact single-forward-pass System One model on Modal `1×B200`."
            )
            with gr.Row():
                with gr.Column(scale=2):
                    clip_in = gr.Video(label="Short Video Clip (<= 25 MB)")
                    clip_query = gr.Textbox(
                        label="Event Query",
                        value="person opens a door",
                        placeholder="Describe any event (even absent ones to test abstention)",
                    )
                    with gr.Row():
                        clip_pres = gr.Slider(0.10, 0.90, value=0.60, step=0.05, label="Presence threshold")
                        clip_act = gr.Slider(0.10, 0.90, value=0.65, step=0.05, label="Active threshold")
                    clip_btn = gr.Button("Run System One on Modal B200 (~180 ms warm)", variant="primary")
                with gr.Column(scale=3):
                    clip_html = gr.HTML(label="Calibrated Temporal Timeline")
                    clip_json = gr.JSON(label="Structured JSON Output")
            clip_btn.click(
                fn=analyze_uploaded_clip,
                inputs=[clip_in, clip_query, clip_pres, clip_act],
                outputs=[clip_html, clip_json],
            )

if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS)
