/* Interactive Sealed OOD Explorer + Live Modal 1xB200 Inference + Verified Charts */
(function () {
  "use strict";

  const MODAL_API = "https://s-28179--halo-qwen4-temporal-s1.us-east.modal.run";
  let showcaseItems = [];
  let currentIdx = 0;
  let liveOverride = null;

  const el = (id) => document.getElementById(id);

  function escHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatSpans(spans, showConf) {
    if (!spans || spans.length === 0) {
      return '<code style="color:var(--ink-3);">[] (absent)</code>';
    }
    return spans
      .map((sp) => {
        const conf = showConf && sp.p != null ? ` <span style="color:var(--ink-3);">p=${Number(sp.p).toFixed(2)}</span>` : "";
        return `<div style="font-family:var(--mono);font-size:0.81rem;margin:2px 0;">[${Number(sp.start).toFixed(2)}s, ${Number(sp.end).toFixed(2)}s)${conf}</div>`;
      })
      .join("");
  }

  function timeInSpans(t, spans) {
    return (spans || []).some((s) => t >= s.start - 0.6 && t <= s.end + 0.6);
  }

  function renderTimelineSvg(svgEl, opts) {
    const {
      duration,
      timestamps,
      activeProbs,
      goldSpans,
      arm4Spans,
      baseSpans,
      activeThr = 0.65,
      compact = false,
    } = opts;

    const W = 880;
    const H = compact ? 185 : 245;
    const padL = 74;
    const padR = 20;
    const padT = 18;
    const curveH = compact ? 92 : 106;
    const plotW = W - padL - padR;
    const dur = Math.max(Number(duration) || 1.0, 1e-3);
    const xOf = (t) => padL + Math.max(0, Math.min(1, Number(t) / dur)) * plotW;
    const yOf = (p) => padT + (1 - Math.max(0, Math.min(1, Number(p)))) * curveH;

    const parts = [];
    // Grid lines
    for (const g of [0.0, 0.5, 1.0]) {
      const y = yOf(g);
      parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e4e2da" stroke-width="1"/>`);
      parts.push(`<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10" fill="#78766f">${g.toFixed(1)}</text>`);
    }
    // Threshold hairline
    const yThr = yOf(activeThr);
    parts.push(`<line x1="${padL}" y1="${yThr.toFixed(1)}" x2="${W - padR}" y2="${yThr.toFixed(1)}" stroke="#c2410c" stroke-width="1" stroke-dasharray="4 4" opacity="0.75"/>`);
    parts.push(`<text x="${W - padR - 4}" y="${(yThr - 4).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#c2410c">thr=${activeThr.toFixed(2)}</text>`);

    // Shaded Arm 4 intervals behind curve
    (arm4Spans || []).forEach((sp) => {
      const x1 = xOf(sp.start);
      const x2 = Math.max(x1 + 3, xOf(sp.end));
      parts.push(`<rect x="${x1.toFixed(1)}" y="${padT}" width="${(x2 - x1).toFixed(1)}" height="${curveH}" fill="rgba(194,65,12,0.12)" rx="3"/>`);
    });

    // Area + Curve for p_active(t)
    if (timestamps && activeProbs && timestamps.length > 0) {
      const pts = timestamps.map((t, i) => `${xOf(t).toFixed(1)},${yOf(activeProbs[i] ?? 0).toFixed(1)}`);
      const area = `${xOf(timestamps[0]).toFixed(1)},${(padT + curveH).toFixed(1)} ${pts.join(" ")} ${xOf(timestamps[timestamps.length - 1]).toFixed(1)},${(padT + curveH).toFixed(1)}`;
      parts.push(`<polygon points="${area}" fill="rgba(194,65,12,0.10)"/>`);
      parts.push(`<polyline fill="none" stroke="#c2410c" stroke-width="2.3" points="${pts.join(" ")}"/>`);
      timestamps.forEach((t, i) => {
        parts.push(`<circle cx="${xOf(t).toFixed(1)}" cy="${yOf(activeProbs[i] ?? 0).toFixed(1)}" r="2.7" fill="#c2410c"/>`);
      });
    }
    parts.push(`<text x="8" y="${padT + 14}" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="#c2410c">p_active</text>`);

    // Stacked interval tracks
    const tracks = compact
      ? [{ label: "Arm 4 S1", spans: arm4Spans || [], color: "#c2410c", bg: "#fff3ed" }]
      : [
          { label: "Ground Truth", spans: goldSpans || [], color: "#0f766e", bg: "#edf7f5" },
          { label: "Arm 4 S1", spans: arm4Spans || [], color: "#c2410c", bg: "#fff3ed" },
          { label: "Base Qwen4", spans: baseSpans || [], color: "#475569", bg: "#f1f5f9" },
        ];

    let ty = padT + curveH + 18;
    const trackH = 20;
    const gap = 8;
    tracks.forEach((tr) => {
      parts.push(`<text x="${padL - 8}" y="${ty + 14}" text-anchor="end" font-family="Inter, sans-serif" font-size="10.5" font-weight="600" fill="${tr.color}">${tr.label}</text>`);
      parts.push(`<rect x="${padL}" y="${ty}" width="${plotW}" height="${trackH}" rx="4" fill="#f4f3ee" stroke="#e4e2da"/>`);
      if (tr.spans.length === 0) {
        parts.push(`<text x="${padL + 10}" y="${ty + 14}" font-family="JetBrains Mono, monospace" font-size="10" fill="#78766f">[] (abstention / empty)</text>`);
      } else {
        tr.spans.forEach((sp) => {
          const x1 = xOf(sp.start);
          const x2 = Math.max(x1 + 5, xOf(sp.end));
          parts.push(`<rect x="${x1.toFixed(1)}" y="${ty + 2}" width="${(x2 - x1).toFixed(1)}" height="${trackH - 4}" rx="3" fill="${tr.color}" opacity="0.88"/>`);
          if (x2 - x1 > 58) {
            parts.push(`<text x="${((x1 + x2) / 2).toFixed(1)}" y="${ty + 13.5}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.2" fill="#ffffff">${Number(sp.start).toFixed(1)}-${Number(sp.end).toFixed(1)}s</text>`);
          }
        });
      }
      ty += trackH + gap;
    });

    // Time ticks along bottom
    const tickCount = 5;
    for (let i = 0; i <= tickCount; i++) {
      const tVal = (dur * i) / tickCount;
      const x = xOf(tVal);
      parts.push(`<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="${i === 0 ? "start" : i === tickCount ? "end" : "middle"}" font-family="JetBrains Mono, monospace" font-size="10" fill="#78766f">${tVal.toFixed(1)}s</text>`);
    }

    svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svgEl.innerHTML = parts.join("");
  }

  function renderSelectedExample() {
    const item = showcaseItems[currentIdx];
    if (!item) return;

    const activeArm4 = liveOverride || item.arm4;
    const isLive = Boolean(liveOverride);

    // Update pills active state
    document.querySelectorAll(".sample-pill").forEach((btn, idx) => {
      btn.classList.toggle("active", idx === currentIdx);
    });

    el("ex-tag").textContent = isLive ? `${item.tag} · LIVE B200 RE-QUERY` : item.tag;
    el("ex-dataset").textContent = item.dataset;
    el("ex-dur").textContent = `${item.duration.toFixed(1)}s · ${item.timestamps.length} frames`;
    el("ex-query").textContent = `“${isLive ? liveOverride.query : item.query}”`;
    el("ex-meta").innerHTML = `ID: <code>${escHtml(item.id)}</code><br/>GPU forward: <strong>${Number(activeArm4.forward_ms).toFixed(1)} ms</strong> (0 tokens)`;

    // Filmstrip
    const filmEl = el("ex-filmstrip");
    const licEl = el("ex-license-note");
    if (item.frames_omitted_license || !item.thumbnails || item.thumbnails.length === 0) {
      filmEl.innerHTML = "";
      filmEl.style.display = "none";
      licEl.style.display = "block";
      el("live-requery-bar").style.display = "none";
    } else {
      licEl.style.display = "none";
      filmEl.style.display = "flex";
      el("live-requery-bar").style.display = "flex";
      filmEl.innerHTML = item.thumbnails
        .map((th) => {
          const inPred = timeInSpans(th.t, activeArm4.spans) ? " in-pred" : "";
          const inGold = !isLive && timeInSpans(th.t, item.gold_spans) ? " in-gold" : "";
          return `<div class="thumb-card${inPred}${inGold}"><img src="data:image/jpeg;base64,${th.b64}" alt="Frame at ${th.t}s" loading="lazy"/><div class="thumb-ts">${Number(th.t).toFixed(1)}s</div></div>`;
        })
        .join("");
    }

    if (!isLive) {
      el("live-query-input").value = item.query;
    }

    // SVG Chart
    renderTimelineSvg(el("ex-chart"), {
      duration: isLive ? liveOverride.duration : item.duration,
      timestamps: isLive ? liveOverride.timestamps : item.timestamps,
      activeProbs: activeArm4.frame_active_probs,
      goldSpans: isLive ? [] : item.gold_spans,
      arm4Spans: activeArm4.spans,
      baseSpans: isLive ? [] : item.base_nothink.spans,
      activeThr: activeArm4.thresholds ? activeArm4.thresholds.active_high : 0.65,
      compact: false,
    });

    // Compare boxes
    el("ex-gt-body").innerHTML = isLive
      ? '<span style="color:var(--ink-3);font-size:0.82rem;">Custom live query — no sealed ground truth. Click <strong>Reset Sealed Output</strong> to restore benchmark GT.</span>'
      : formatSpans(item.gold_spans, false);

    const pBadge = activeArm4.p_present >= 0.60
      ? `<span class="badge teal">p_present = ${Number(activeArm4.p_present).toFixed(3)}</span>`
      : `<span class="badge slate">p_present = ${Number(activeArm4.p_present).toFixed(3)}</span>`;
    el("ex-arm4-body").innerHTML =
      `<div style="margin-bottom:6px;">${pBadge} <span style="font-family:var(--mono);font-size:0.78rem;color:var(--ink-2);">${Number(activeArm4.forward_ms).toFixed(1)} ms</span></div>` +
      formatSpans(activeArm4.spans, true);

    const base = item.base_nothink;
    el("ex-base-body").innerHTML = isLive
      ? '<span style="color:var(--ink-3);font-size:0.82rem;">Not re-run during live System One query.</span>'
      : `<div style="font-family:var(--mono);font-size:0.78rem;color:var(--ink-2);margin-bottom:4px;">${Number(base.latency_ms).toFixed(0)} ms · ${base.output_tokens} tok</div>` +
        formatSpans(base.spans, false) +
        `<div class="raw-reply">${escHtml(base.raw || "(empty)")}</div>`;
  }

  async function loadShowcase() {
    try {
      const resp = await fetch("./data/showcase_examples.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      showcaseItems = data.items || [];
      const pillsEl = el("sample-pills");
      pillsEl.innerHTML = showcaseItems
        .map((it, idx) => {
          const failCls = it.tag.toLowerCase().includes("failure") ? " failure" : "";
          return `<button type="button" class="sample-pill${failCls}" data-idx="${idx}">${escHtml(it.tag)}</button>`;
        })
        .join("");
      pillsEl.addEventListener("click", (e) => {
        const btn = e.target.closest(".sample-pill");
        if (!btn) return;
        currentIdx = Number(btn.dataset.idx);
        liveOverride = null;
        el("live-requery-status").textContent =
          `Ready — edit the query above to run live on Modal 1xB200 (~180 ms warm).`;
        renderSelectedExample();
      });
      renderSelectedExample();
    } catch (err) {
      el("sample-pills").textContent = `Could not load showcase_examples.json: ${err}`;
    }
  }

  async function runLiveRequery() {
    const item = showcaseItems[currentIdx];
    if (!item || !item.thumbnails || item.thumbnails.length < 2) return;
    const query = (el("live-query-input").value || "").trim();
    if (!query) return;

    const btn = el("live-requery-btn");
    const status = el("live-requery-status");
    btn.disabled = true;
    status.textContent = "Calling Modal 1xB200 (/predict-frames)... if scaled to zero, cold wake takes ~40-50s; subsequent calls take ~180 ms.";
    const t0 = performance.now();
    try {
      const resp = await fetch(`${MODAL_API}/predict-frames`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          frames_b64: item.thumbnails.map((t) => t.b64),
          timestamps: item.thumbnails.map((t) => t.t),
          duration: item.duration,
        }),
      });
      if (!resp.ok) {
        const txt = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 140)}`);
      }
      const res = await resp.json();
      const wallMs = Math.round(performance.now() - t0);
      liveOverride = res;
      status.innerHTML = `<strong>Live Modal 1&times;B200 response:</strong> GPU forward <code>${res.forward_ms.toFixed(1)} ms</code> (0 decoding tokens) &middot; client round-trip <code>${wallMs} ms</code> &middot; <code>p_present=${res.p_present.toFixed(3)}</code>.`;
      renderSelectedExample();
    } catch (err) {
      status.textContent = `Live Modal call failed: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  async function wakeModalGpu() {
    const btn = el("gpu-wake-btn");
    const status = el("clip-status");
    btn.disabled = true;
    status.textContent = "Pinging Modal 1xB200 /health... (cold wake takes ~40-50s if container slept after 180s idle).";
    const t0 = performance.now();
    try {
      const resp = await fetch(`${MODAL_API}/health`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const d = await resp.json();
      const s = ((performance.now() - t0) / 1000).toFixed(1);
      status.innerHTML = `<span style="color:var(--teal);font-weight:600;">Modal 1&times;B200 Ready</span> (${s}s ping) &middot; warmup <code>${d.warmup_ms.toFixed(1)} ms</code> (0 tokens) &middot; served <code>${d.requests_served}</code> requests.`;
    } catch (err) {
      status.textContent = `Wake ping error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  async function runUploadedClip() {
    const fileInput = el("clip-file");
    const query = (el("clip-query").value || "").trim();
    const status = el("clip-status");
    const btn = el("clip-run-btn");

    if (!fileInput.files || !fileInput.files[0]) {
      status.textContent = "Please choose a short video file (.mp4/.webm/.mov, <= 25 MB) first.";
      return;
    }
    const file = fileInput.files[0];
    if (file.size > 25 * 1024 * 1024) {
      status.textContent = "Selected file exceeds 25 MB limit.";
      return;
    }
    if (!query) {
      status.textContent = "Please enter an event query.";
      return;
    }

    btn.disabled = true;
    status.textContent = `Uploading ${file.name} (${(file.size / 1e6).toFixed(1)} MB) to Modal 1xB200... (~45s if waking from zero, ~180 ms GPU forward warm).`;
    const fd = new FormData();
    fd.append("video", file);
    fd.append("query", query);
    fd.append("fps", "1.0");
    fd.append("max_frames", "32");
    fd.append("include_thumbnails", "true");

    const t0 = performance.now();
    try {
      const resp = await fetch(`${MODAL_API}/predict-video`, { method: "POST", body: fd });
      if (!resp.ok) {
        const txt = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${txt.slice(0, 160)}`);
      }
      const res = await resp.json();
      const wallS = ((performance.now() - t0) / 1000).toFixed(2);
      status.innerHTML = `<span style="color:var(--teal);font-weight:600;">Done in ${wallS}s total</span> &middot; GPU forward <code>${res.forward_ms.toFixed(1)} ms</code> (0 decoding tokens) &middot; <code>p_present=${res.p_present.toFixed(3)}</code>.`;

      const panel = el("clip-result-panel");
      panel.style.display = "block";
      el("clip-res-title").innerHTML = `${res.present ? '<span class="badge teal">PRESENT</span>' : '<span class="badge slate">ABSENT</span>'} &ldquo;${escHtml(res.query)}&rdquo;`;
      el("clip-res-meta").innerHTML = `p_present: <strong>${res.p_present.toFixed(3)}</strong> &middot; GPU forward: <strong>${res.forward_ms.toFixed(1)} ms</strong> &middot; ${res.num_frames} frames / ${res.duration.toFixed(1)}s`;
      el("clip-res-filmstrip").innerHTML = (res.thumbnails || [])
        .map((th) => {
          const inP = timeInSpans(th.t, res.spans) ? " in-pred" : "";
          return `<div class="thumb-card${inP}"><img src="data:image/jpeg;base64,${th.b64}" alt="${th.t}s"/><div class="thumb-ts">${Number(th.t).toFixed(1)}s</div></div>`;
        })
        .join("");

      renderTimelineSvg(el("clip-res-chart"), {
        duration: res.duration,
        timestamps: res.timestamps,
        activeProbs: res.frame_active_probs,
        goldSpans: [],
        arm4Spans: res.spans,
        baseSpans: [],
        activeThr: res.thresholds ? res.thresholds.active_high : 0.65,
        compact: true,
      });
      panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      status.textContent = `Upload inference error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  function renderParetoChart() {
    const svg = el("pareto-chart");
    if (!svg) return;
    const W = 460, H = 250;
    const padL = 50, padR = 22, padT = 20, padB = 36;
    const pw = W - padL - padR, ph = H - padT - padB;
    // Log10 x-axis from 100 ms (2.0) to 60,000 ms (4.78)
    const minL = 2.0, maxL = 4.8;
    const xOf = (ms) => padL + ((Math.log10(ms) - minL) / (maxL - minL)) * pw;
    const yOf = (f1) => padT + (1 - f1 / 0.65) * ph;

    const pts = [
      { label: "Arm 1b Thinking (0.00)", ms: 37144, f1: 0.0, color: "#64748b", dx: -12, dy: -12, anchor: "end" },
      { label: "Arm 1a Base No-Think (0.065)", ms: 261, f1: 0.0645, color: "#64748b", dx: 10, dy: 4, anchor: "start" },
      { label: "Arm 3 Frozen 1L (0.370)", ms: 151, f1: 0.3697, color: "#0f766e", dx: 10, dy: 4, anchor: "start" },
      { label: "Arm 4 System One (0.533)", ms: 177, f1: 0.5333, color: "#c2410c", dx: 10, dy: -6, anchor: "start", bold: true },
      { label: "Hub Reload (0.528)", ms: 218, f1: 0.5283, color: "#ea580c", dx: 10, dy: 12, anchor: "start" },
    ];

    const out = [];
    // Highlight Pareto region (fast + accurate)
    out.push(`<rect x="${padL}" y="${padT}" width="${(xOf(300) - padL).toFixed(1)}" height="${(yOf(0.45) - padT).toFixed(1)}" fill="rgba(194,65,12,0.06)" rx="4"/>`);
    out.push(`<text x="${padL + 6}" y="${padT + 14}" font-family="JetBrains Mono, monospace" font-size="9" fill="#c2410c">System One Target Zone</text>`);

    for (const f of [0.0, 0.2, 0.4, 0.6]) {
      const y = yOf(f);
      out.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e4e2da"/>`);
      out.push(`<text x="${padL - 7}" y="${(y + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#78766f">${f.toFixed(1)}</text>`);
    }
    for (const ms of [100, 300, 1000, 10000, 50000]) {
      const x = xOf(ms);
      out.push(`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="#eceae4" stroke-dasharray="3 3"/>`);
      const lbl = ms >= 1000 ? `${ms / 1000}s` : `${ms}ms`;
      out.push(`<text x="${x.toFixed(1)}" y="${H - padB + 14}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#78766f">${lbl}</text>`);
    }
    out.push(`<text x="${padL + pw / 2}" y="${H - 6}" text-anchor="middle" font-family="Inter, sans-serif" font-size="10.5" fill="#4b4a45">p50 Latency on 1xB200 (log scale) &larr; faster</text>`);
    out.push(`<text x="14" y="${padT + ph / 2}" text-anchor="middle" transform="rotate(-90 14 ${padT + ph / 2})" font-family="Inter, sans-serif" font-size="10.5" fill="#4b4a45">Event F1@0.5 &uarr;</text>`);

    pts.forEach((p) => {
      const x = xOf(p.ms), y = yOf(p.f1);
      out.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${p.bold ? 6.5 : 4.8}" fill="${p.color}" stroke="#ffffff" stroke-width="1.5"/>`);
      out.push(`<text x="${(x + p.dx).toFixed(1)}" y="${(y + p.dy).toFixed(1)}" text-anchor="${p.anchor}" font-family="Inter, sans-serif" font-size="${p.bold ? 10.5 : 9.5}" font-weight="${p.bold ? 700 : 500}" fill="${p.color}">${p.label}</text>`);
    });
    svg.innerHTML = out.join("");
  }

  function renderDomainChart() {
    const svg = el("domain-chart");
    if (!svg) return;
    const W = 460, H = 250;
    const padL = 132, padR = 46, padT = 18, padB = 26;
    const pw = W - padL - padR;
    const bars = [
      { name: "ActivityNet (n=69)", val: 0.6667, color: "#c2410c" },
      { name: "QVH Zero-Shot Single", val: 0.6538, color: "#0f766e" },
      { name: "Charades (n=72)", val: 0.5455, color: "#c2410c" },
      { name: "Ego4D-NLQ / Gen (73)", val: 0.3636, color: "#c2410c" },
      { name: "HiREST (n=74)", val: 0.3478, color: "#c2410c" },
      { name: "QVH Zero-Shot All (132)", val: 0.2672, color: "#0f766e" },
    ];
    const rowH = (H - padT - padB) / bars.length;
    const out = [];
    for (const v of [0.0, 0.25, 0.5, 0.75]) {
      const x = padL + (v / 0.8) * pw;
      out.push(`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="#eceae4"/>`);
      out.push(`<text x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#78766f">${v.toFixed(2)}</text>`);
    }
    bars.forEach((b, i) => {
      const y = padT + i * rowH + 6;
      const bh = Math.max(14, rowH - 14);
      const bw = (b.val / 0.8) * pw;
      out.push(`<text x="${padL - 8}" y="${(y + bh * 0.72).toFixed(1)}" text-anchor="end" font-family="Inter, sans-serif" font-size="10.2" fill="#161614">${b.name}</text>`);
      out.push(`<rect x="${padL}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${b.color}" opacity="0.88"/>`);
      out.push(`<text x="${(padL + bw + 6).toFixed(1)}" y="${(y + bh * 0.72).toFixed(1)}" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600" fill="${b.color}">${b.val.toFixed(3)}</text>`);
    });
    svg.innerHTML = out.join("");
  }

  document.addEventListener("DOMContentLoaded", () => {
    loadShowcase();
    renderParetoChart();
    renderDomainChart();
    el("live-requery-btn").addEventListener("click", runLiveRequery);
    el("live-reset-btn").addEventListener("click", () => {
      liveOverride = null;
      el("live-requery-status").textContent = "Restored sealed benchmark output.";
      renderSelectedExample();
    });
    el("gpu-wake-btn").addEventListener("click", wakeModalGpu);
    el("clip-run-btn").addEventListener("click", runUploadedClip);
  });
})();
