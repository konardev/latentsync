"""
Build standalone interactive visual demo (demo/index.html) AND inline T3 Code
interactive report + live neural demo (artifacts/inline_report.html).

Both embed:
  - The REAL PyTorch-trained SLDC weights (int8 weights + fp32 biases, ~225 KB)
  - Pure-JS neural inference runtime (demo/sldc_runtime.js) verified to match PyTorch
  - All 6 real benchmark experiment results from artifacts/eval_results.json
"""

from __future__ import annotations

import json
import os

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
ARTIFACTS_DIR = os.path.join(ROOT_DIR, "artifacts")
DEMO_DIR = os.path.join(ROOT_DIR, "demo")


SHARED_3D_RENDERER_JS = r"""
  // =========================================================================
  // Lightweight 3D Perspective Articulated Skeleton Renderer (60 FPS Canvas)
  // =========================================================================
  function project3D(pt, cam, W, H, focal) {
    // Camera looks at cam.tx, cam.ty, cam.tz from yaw cam.yaw, pitch cam.pitch, dist cam.dist
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const rx = pt[0] - cam.tx;
    const ry = pt[1] - cam.ty;
    const rz = pt[2] - cam.tz;
    // Rotate around Y by -cam.yaw
    const x1 = rx * cy - rz * sy;
    const z1 = rx * sy + rz * cy;
    // Rotate around X by cam.pitch
    const y2 = ry * cp - z1 * sp;
    const z2 = ry * sp + z1 * cp + cam.dist;
    if (z2 < 0.35) return null;
    const sc = focal / z2;
    return [W * 0.5 + x1 * sc, H * 0.54 - y2 * sc, z2, sc];
  }

  function drawGroundGrid(ctx, cam, W, H, focal, gridCol, accentCol, extent, step) {
    const cx = Math.floor(cam.tx / step) * step;
    const cz = Math.floor(cam.tz / step) * step;
    ctx.lineWidth = 1;
    for (let i = -extent; i <= extent; i++) {
      const gx = cx + i * step;
      const p1 = project3D([gx, 0, cz - extent * step], cam, W, H, focal);
      const p2 = project3D([gx, 0, cz + extent * step], cam, W, H, focal);
      if (p1 && p2) {
        ctx.strokeStyle = (Math.abs(gx) < 0.01) ? accentCol : gridCol;
        ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
      }
      const gz = cz + i * step;
      const q1 = project3D([cx - extent * step, 0, gz], cam, W, H, focal);
      const q2 = project3D([cx + extent * step, 0, gz], cam, W, H, focal);
      if (q1 && q2) {
        ctx.strokeStyle = (Math.abs(gz) < 0.01) ? accentCol : gridCol;
        ctx.beginPath(); ctx.moveTo(q1[0], q1[1]); ctx.lineTo(q2[0], q2[1]); ctx.stroke();
      }
    }
  }

  function drawTrail(ctx, trail, cam, W, H, focal, color, width, dashed) {
    if (trail.length < 2) return;
    ctx.save();
    if (dashed) ctx.setLineDash([4, 4]);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < trail.length; i++) {
      const p = project3D([trail[i][0], 0.03, trail[i][1]], cam, W, H, focal);
      if (!p) { started = false; continue; }
      if (!started) { ctx.moveTo(p[0], p[1]); started = true; }
      else ctx.lineTo(p[0], p[1]);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawSkeleton(ctx, joints, yaw, cam, W, H, focal, opts) {
    const { color, headColor, alpha = 1.0, lineW = 3.2, isGhost = false, shadow = true } = opts;
    const pts = new Array(17);
    for (let k = 0; k < 17; k++) pts[k] = project3D(joints[k], cam, W, H, focal);

    ctx.save();
    ctx.globalAlpha = alpha;

    // Ground shadow ellipse under pelvis
    if (shadow && !isGhost) {
      const sh = project3D([joints[0][0], 0.01, joints[0][2]], cam, W, H, focal);
      if (sh) {
        const heightFade = Math.max(0.25, 1.0 - (joints[0][1] - 0.85) * 0.45);
        const rx = Math.max(4, 0.34 * sh[3] * heightFade);
        const ry = rx * 0.42;
        ctx.fillStyle = "rgba(0,0,0,0.34)";
        ctx.beginPath();
        ctx.ellipse(sh[0], sh[1], rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Facing chevron on ground
    if (!isGhost && shadow) {
      const fx = joints[0][0] + Math.sin(yaw) * 0.55;
      const fz = joints[0][2] + Math.cos(yaw) * 0.55;
      const p0 = project3D([joints[0][0], 0.03, joints[0][2]], cam, W, H, focal);
      const p1 = project3D([fx, 0.03, fz], cam, W, H, focal);
      if (p0 && p1) {
        ctx.strokeStyle = color;
        ctx.globalAlpha = alpha * 0.45;
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
        ctx.globalAlpha = alpha;
      }
    }

    // Bones (depth-sorted)
    const edges = SLDCRuntime.BONE_EDGES;
    const drawList = [];
    for (let i = 0; i < edges.length; i++) {
      const u = edges[i][0], v = edges[i][1];
      if (!pts[u] || !pts[v]) continue;
      drawList.push({ u, v, z: 0.5 * (pts[u][2] + pts[v][2]), sc: 0.5 * (pts[u][3] + pts[v][3]), idx: i });
    }
    drawList.sort((a, b) => b.z - a.z);

    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (isGhost) ctx.setLineDash([3, 3]);
    for (let i = 0; i < drawList.length; i++) {
      const e = drawList[i];
      const thickness = (e.idx < 4 ? 1.35 : 1.0) * Math.max(1.2, lineW * (e.sc / 110));
      ctx.strokeStyle = color;
      ctx.lineWidth = thickness;
      ctx.beginPath();
      ctx.moveTo(pts[e.u][0], pts[e.u][1]);
      ctx.lineTo(pts[e.v][0], pts[e.v][1]);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Joints & Head sphere
    if (!isGhost) {
      for (let k = 0; k < 17; k++) {
        if (!pts[k]) continue;
        const r = k === 4 ? Math.max(3.5, 0.125 * pts[k][3]) : (k === 0 || k === 2 ? Math.max(2.2, 0.055 * pts[k][3]) : Math.max(1.6, 0.04 * pts[k][3]));
        ctx.fillStyle = k === 4 ? (headColor || color) : color;
        ctx.beginPath();
        ctx.arc(pts[k][0], pts[k][1], r, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }
"""


def build_inline_report(eval_data: dict, weights_str: str, runtime_js: str) -> str:
    """
    Build sleek, theme-aware, self-contained HTML for T3 Code's `html_render` (<= 512 KB).
    Strictly follows T3 html_render layout & CSS variable rules:
      - No background color on html/body/outer container
      - No vh units, no height:100% on html/body
      - Fluid inside 728px desktop / 360px mobile
      - Uses ONLY :root theme CSS variables
    """
    # Trim PCA points slightly so inline file stays super snappy and well under 512KB
    eval_slim = json.loads(json.dumps(eval_data))
    if "exp6_latency_and_semantics" in eval_slim and "pca_points" in eval_slim["exp6_latency_and_semantics"]:
        eval_slim["exp6_latency_and_semantics"]["pca_points"] = eval_slim["exp6_latency_and_semantics"]["pca_points"][::2]
    eval_str = json.dumps(eval_slim, separators=(",", ":"))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>LatentSync — Semantic Latent Compression Demo & Benchmarks</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground);
    font-size: 13px;
    line-height: 1.4;
  }}
  .tabs {{
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 10px;
  }}
  .tab-btn {{
    appearance: none;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--muted-foreground);
    padding: 6px 12px;
    border-radius: var(--radius, 8px);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .tab-btn.active {{
    background: var(--primary);
    color: var(--primary-foreground);
    border-color: var(--primary);
  }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}

  .box {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 8px);
    padding: 16px;
    margin-bottom: 10px;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 12px;
    align-items: center;
    margin-bottom: 10px;
  }}
  .ctrl-group {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
  }}
  .ctrl-group label {{
    color: var(--muted-foreground);
    font-weight: 500;
    white-space: nowrap;
  }}
  .mono {{
    font-family: var(--font-mono, ui-monospace, monospace);
    font-variant-numeric: tabular-nums;
  }}
  select, button.act-btn {{
    background: var(--secondary);
    color: var(--secondary-foreground);
    border: 1px solid var(--border);
    border-radius: calc(var(--radius, 8px) - 2px);
    padding: 4px 8px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
  }}
  button.act-btn:hover {{ border-color: var(--ring); }}
  button.act-btn.warn {{
    background: var(--destructive-surface, var(--secondary));
    color: var(--destructive);
    border-color: var(--destructive);
  }}
  button.act-btn.accent {{
    background: var(--accent-surface, var(--secondary));
    color: var(--primary);
    border-color: var(--primary);
  }}
  input[type="range"] {{
    width: 96px;
    accent-color: var(--primary);
  }}
  .stage-wrap {{
    position: relative;
    width: 100%;
    height: 270px;
    border-radius: calc(var(--radius, 8px) - 2px);
    overflow: hidden;
    background: var(--code-background, var(--secondary));
    border: 1px solid var(--border);
  }}
  canvas.stage {{
    display: block;
    width: 100%;
    height: 270px;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-top: 10px;
  }}
  @media (max-width: 520px) {{
    .kpi-row {{ grid-template-columns: 1fr; }}
  }}
  .kpi {{
    background: var(--secondary);
    border: 1px solid var(--border);
    border-radius: calc(var(--radius, 8px) - 2px);
    padding: 8px 10px;
  }}
  .kpi-label {{
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted-foreground);
    font-weight: 600;
  }}
  .kpi-val {{
    font-size: 17px;
    font-weight: 700;
    margin-top: 2px;
  }}
  .kpi-sub {{
    font-size: 11px;
    color: var(--muted-foreground);
    margin-top: 1px;
  }}
  .wire-bar {{
    margin-top: 10px;
    padding: 8px 10px;
    border-radius: calc(var(--radius, 8px) - 2px);
    background: var(--code-background, var(--secondary));
    border: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 11px;
  }}
  .pkt-pulse {{
    display: flex;
    gap: 2px;
    align-items: center;
    height: 14px;
  }}
  .pkt-dot {{
    width: 4px;
    height: 12px;
    border-radius: 1px;
  }}
  .chart-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  @media (max-width: 600px) {{
    .chart-grid {{ grid-template-columns: 1fr; }}
  }}
  .chart-title {{
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 2px;
  }}
  .chart-sub {{
    font-size: 11px;
    color: var(--muted-foreground);
    margin-bottom: 8px;
  }}
  .chart-canvas {{
    display: block;
    width: 100%;
    height: 220px;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 12px;
    font-size: 11px;
    color: var(--muted-foreground);
    margin-top: 6px;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .leg-swatch {{
    width: 10px;
    height: 10px;
    border-radius: 2px;
    display: inline-block;
  }}
  .beh-strip {{
    display: flex;
    gap: 4px;
    flex-wrap: wrap;
    margin-top: 8px;
  }}
  .pill {{
    font-size: 10.5px;
    padding: 2px 7px;
    border-radius: 99px;
    border: 1px solid var(--border);
    background: var(--secondary);
    color: var(--muted-foreground);
    cursor: pointer;
    font-weight: 600;
  }}
  .pill:hover {{ color: var(--foreground); border-color: var(--ring); }}
</style>
</head>
<body>

<div class="tabs">
  <button class="tab-btn active" data-tab="live">Live 3D Neural Demo (Real Weights)</button>
  <button class="tab-btn" data-tab="rd">Rate-Distortion &amp; Packet Loss</button>
  <button class="tab-btn" data-tab="scale">MMO Scaling, Latency &amp; Semantics</button>
</div>

<!-- TAB 1: LIVE 3D NEURAL CODEC DEMO -->
<div id="tab-live" class="panel active">
  <div class="box">
    <div class="controls">
      <div class="ctrl-group">
        <label>Packet Loss:</label>
        <input id="sl-loss" type="range" min="0" max="50" step="5" value="30" />
        <span id="lbl-loss" class="mono" style="font-weight:700;min-width:34px;">30%</span>
      </div>
      <div class="ctrl-group">
        <label>Baseline:</label>
        <select id="sel-base">
          <option value="linear_dr_iso" selected>Linear-DR @10Hz (2.88 kbps, iso-BW)</option>
          <option value="curv_dr_iso">Curvilinear-DR @10Hz (2.88 kbps, iso-BW)</option>
          <option value="raw_zoh">Raw Matrices @30Hz (195.8 kbps)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label>SLDC LOD:</label>
        <select id="sel-lod">
          <option value="0" selected>LOD-0 Hero (12 B)</option>
          <option value="1">LOD-1 Mid (8 B)</option>
          <option value="2">LOD-2 Far (5 B)</option>
        </select>
      </div>
      <button id="btn-bo" class="act-btn warn">500ms Blackout</button>
      <button id="btn-juke" class="act-btn accent">180° Juke</button>
      <button id="btn-pause" class="act-btn">Pause</button>
    </div>

    <div class="stage-wrap">
      <canvas id="cv-stage" class="stage"></canvas>
    </div>

    <div class="beh-strip">
      <span style="font-size:11px;color:var(--muted-foreground);margin-right:4px;align-self:center;">Trigger motion:</span>
      <button class="pill" data-beh="1">Sprint Curve</button>
      <button class="pill" data-beh="3">Jump Vault</button>
      <button class="pill" data-beh="4">Melee Strike</button>
      <button class="pill" data-beh="5">Dodge Roll</button>
      <button class="pill" data-beh="2">Strafe Orbit</button>
      <button class="pill" data-beh="6">Crouch Reach</button>
    </div>

    <div class="wire-bar">
      <div>
        <span style="color:var(--muted-foreground);font-weight:600;">LIVE WIRE PACKET</span>
        <span id="wire-meta" class="mono" style="margin-left:6px;color:var(--primary);font-weight:700;">12 B (96b)</span>
        <span id="wire-hex" class="mono" style="margin-left:8px;">--</span>
      </div>
      <div style="display:flex;align-items:center;gap:6px;">
        <span style="color:var(--muted-foreground);">UDP Link:</span>
        <div id="pkt-pulse" class="pkt-pulse"></div>
      </div>
    </div>

    <div class="kpi-row">
      <div class="kpi">
        <div class="kpi-label">Ground Truth Server</div>
        <div class="kpi-val mono">195.8 kbps</div>
        <div id="kpi-beh" class="kpi-sub">17 × 3×4 mats (816 B/tick)</div>
      </div>
      <div class="kpi">
        <div id="kpi-base-title" class="kpi-label">Classical Baseline</div>
        <div id="kpi-base-err" class="kpi-val mono" style="color:var(--destructive);">-- cm</div>
        <div id="kpi-base-sub" class="kpi-sub">Rolling 3D MPJPE (17 joints)</div>
      </div>
      <div class="kpi">
        <div id="kpi-sldc-title" class="kpi-label">LatentSync SLDC (Live JS NN)</div>
        <div id="kpi-sldc-err" class="kpi-val mono" style="color:var(--success);">-- cm</div>
        <div id="kpi-sldc-sub" class="kpi-sub">2.88 kbps · 68× compression</div>
      </div>
    </div>
  </div>
</div>

<!-- TAB 2: RATE-DISTORTION & PACKET LOSS BENCHMARKS -->
<div id="tab-rd" class="panel">
  <div class="chart-grid">
    <div class="box">
      <div class="chart-title">Exp 1: Rate-Distortion Pareto (30% Bursty Loss)</div>
      <div class="chart-sub">Lower-left is better · 256 held-out 8s 3D trajectories (log bitrate)</div>
      <canvas id="cv-rd" class="chart-canvas"></canvas>
      <div id="leg-rd" class="legend"></div>
    </div>
    <div class="box">
      <div class="chart-title">Exp 2: Packet Loss Resilience (0% → 50% GE Bursty)</div>
      <div class="chart-sub">3D MPJPE (cm) across 17 articulated joints · iso-bitrate 2.88 kbps &amp; 0.96 kbps</div>
      <canvas id="cv-loss" class="chart-canvas"></canvas>
      <div id="leg-loss" class="legend"></div>
    </div>
  </div>
  <div class="box">
    <div class="chart-title">Exp 3: Per-Behavior Articulated 3D Error @ 30% Bursty Loss (Iso-Bitrate 2.88 kbps)</div>
    <div class="chart-sub">Semantic intent shines most on curved sprints, ballistic jumps, melee strikes, and dodge rolls</div>
    <canvas id="cv-beh" class="chart-canvas" style="height:190px;"></canvas>
    <div id="leg-beh" class="legend"></div>
  </div>
</div>

<!-- TAB 3: MMO SCALING, HARDWARE LATENCY & SEMANTIC MANIFOLD -->
<div id="tab-scale" class="panel">
  <div class="chart-grid">
    <div class="box">
      <div class="chart-title">Exp 5: MMO Downstream Bandwidth Scaling (10 → 1,000 Entities)</div>
      <div class="chart-sub">1,000 articulated characters = 17,000 transform matrices/tick (log Mbps)</div>
      <canvas id="cv-scale" class="chart-canvas"></canvas>
      <div id="leg-scale" class="legend"></div>
    </div>
    <div class="box">
      <div class="chart-title">Exp 6: Emergent Semantic Latent Manifold (Unsupervised PCA)</div>
      <div id="sub-pca" class="chart-sub">Never trained with behavior labels · Linear probe accuracy</div>
      <canvas id="cv-pca" class="chart-canvas"></canvas>
      <div id="leg-pca" class="legend"></div>
    </div>
  </div>
  <div class="box">
    <div class="chart-title">Exp 6: Measured Real-Time Batched Client Decode + 17-Joint FK Latency (ms/tick)</div>
    <div class="chart-sub">16.6 ms = 60 FPS frame budget · CPU (3.9 ms) &amp; GPU (3.6 ms) both decode 2,048 articulated entities</div>
    <canvas id="cv-lat" class="chart-canvas" style="height:175px;"></canvas>
    <div id="leg-lat" class="legend"></div>
  </div>
</div>

<script>
{runtime_js}
</script>
<script>
(function() {{
  const WEIGHTS = {weights_str};
  const EVAL = {eval_str};

  // Resolve CSS theme colors dynamically so light & dark modes both look native
  function cssVar(name, fallback) {{
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }}
  function palette() {{
    return {{
      fg: cssVar("--foreground", "#e5e7eb"),
      muted: cssVar("--muted-foreground", "#94a3b8"),
      border: cssVar("--border", "rgba(148,163,184,0.22)"),
      bg: cssVar("--code-background", cssVar("--secondary", "#0f172a")),
      c1: cssVar("--chart-1", "#38bdf8"),
      c2: cssVar("--chart-2", "#22c55e"),
      c3: cssVar("--chart-3", "#f59e0b"),
      c4: cssVar("--chart-4", "#ef4444"),
      c5: cssVar("--chart-5", "#a855f7"),
      c6: cssVar("--chart-6", "#ec4899"),
      success: cssVar("--success", "#22c55e"),
      danger: cssVar("--destructive", "#ef4444"),
      primary: cssVar("--primary", "#38bdf8"),
    }};
  }}

  {SHARED_3D_RENDERER_JS}

  // ---- Tabs ----
  const tabBtns = document.querySelectorAll(".tab-btn");
  tabBtns.forEach(btn => {{
    btn.addEventListener("click", () => {{
      tabBtns.forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "rd") drawRDCharts();
      if (btn.dataset.tab === "scale") drawScaleCharts();
    }});
  }});

  // ---- Live Simulation State ----
  const model = new SLDCRuntime.SLDCModel(WEIGHTS);
  const sim = new SLDCRuntime.LiveAgentSim(2026, [0, 0, 0.4], 14.0);
  const chanSLDC = new SLDCRuntime.LossyChannel(404);
  const chanBase = new SLDCRuntime.LossyChannel(404);
  let sldcClient = new SLDCRuntime.SLDCClientState(model, 0);
  let baseClient = new SLDCRuntime.BaselineClientState("linear_dr");

  let lossRate = 0.30;
  let baseMode = "linear_dr_iso";
  let lod = 0;
  let paused = false;
  let tickCount = 0;
  let lastBytes = [];
  const pulseHist = [];
  const trailGT = [], trailBase = [], trailSLDC = [];
  const errBaseHist = [], errSLDCHist = [];
  let curGT = null, curBase = null, curSLDC = null;
  let camX = 0, camZ = 0;

  // Controls
  const slLoss = document.getElementById("sl-loss");
  const lblLoss = document.getElementById("lbl-loss");
  slLoss.addEventListener("input", () => {{
    lossRate = parseInt(slLoss.value, 10) / 100.0;
    lblLoss.textContent = slLoss.value + "%";
  }});
  document.getElementById("sel-base").addEventListener("change", (e) => {{
    baseMode = e.target.value;
    const m = baseMode === "raw_zoh" ? "raw_zoh" : (baseMode === "curv_dr_iso" ? "curvilinear_dr" : "linear_dr");
    baseClient = new SLDCRuntime.BaselineClientState(m);
    errBaseHist.length = 0;
  }});
  document.getElementById("sel-lod").addEventListener("change", (e) => {{
    lod = parseInt(e.target.value, 10);
  }});
  document.getElementById("btn-bo").addEventListener("click", () => {{
    chanSLDC.injectBlackout(15);
    chanBase.injectBlackout(15);
  }});
  document.getElementById("btn-juke").addEventListener("click", () => sim.triggerJuke());
  document.getElementById("btn-pause").addEventListener("click", (e) => {{
    paused = !paused;
    e.target.textContent = paused ? "Resume" : "Pause";
  }});
  document.querySelectorAll(".pill[data-beh]").forEach(b => {{
    b.addEventListener("click", () => sim.triggerBehavior(parseInt(b.dataset.beh, 10)));
  }});

  function stepSim() {{
    const gt = sim.step(model);
    const isFirst = tickCount === 0;
    const delivered30 = isFirst ? true : chanSLDC.sampleDelivery(lossRate, true, 5.0, 1);

    // Baseline stride: iso-bitrate modes send @ 10Hz (every 3 ticks)
    const baseStride = (baseMode === "raw_zoh") ? 1 : 3;
    const baseSendTick = (tickCount % baseStride === 0);
    const baseArr = isFirst ? true : (baseSendTick && chanBase.sampleDelivery(lossRate, true, 5.0, baseStride));

    let pkt = null;
    if (delivered30) {{
      pkt = sim.encodePacket(model, gt, lod);
      lastBytes = pkt.bytes;
    }}
    curGT = gt;
    curSLDC = sldcClient.step(pkt, lod);
    curBase = baseClient.step(gt, baseArr);

    pulseHist.push(delivered30 ? 1 : (chanSLDC.blackoutLeft > 0 ? 2 : 0));
    if (pulseHist.length > 42) pulseHist.shift();

    trailGT.push([gt.root_x, gt.root_z]);
    trailBase.push([curBase.root_x, curBase.root_z]);
    trailSLDC.push([curSLDC.root_x, curSLDC.root_z]);
    if (trailGT.length > 55) {{ trailGT.shift(); trailBase.shift(); trailSLDC.shift(); }}

    if (tickCount > 5) {{
      errBaseHist.push(SLDCRuntime.mpjpeCm(curBase.joints, gt.joints));
      errSLDCHist.push(SLDCRuntime.mpjpeCm(curSLDC.joints, gt.joints));
      if (errBaseHist.length > 90) errBaseHist.shift();
      if (errSLDCHist.length > 90) errSLDCHist.shift();
    }}

    camX += 0.14 * (gt.root_x - camX);
    camZ += 0.14 * (gt.root_z - camZ);
    tickCount += 1;
  }}

  function avg(arr) {{
    if (!arr.length) return 0;
    let s = 0; for (let i = 0; i < arr.length; i++) s += arr[i];
    return s / arr.length;
  }}

  function renderStage() {{
    const cv = document.getElementById("cv-stage");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = cv.clientWidth || 700;
    const cssH = cv.clientHeight || 270;
    if (cv.width !== Math.round(cssW * dpr) || cv.height !== Math.round(cssH * dpr)) {{
      cv.width = Math.round(cssW * dpr);
      cv.height = Math.round(cssH * dpr);
    }}
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const P = palette();

    ctx.fillStyle = P.bg;
    ctx.fillRect(0, 0, cssW, cssH);
    if (!curGT) return;

    const panelW = cssW / 3;
    const focal = Math.min(panelW, cssH) * 1.18;
    const cam = {{ tx: camX, ty: 0.95, tz: camZ, yaw: 0.55 + Math.sin(tickCount * 0.008) * 0.25, pitch: 0.36, dist: 5.0 }};

    const views = [
      {{ title: "1. Ground Truth Server", sub: "816 B/tick · 195.8 kbps", col: P.c1, pose: curGT, trail: trailGT, ghost: false }},
      {{ title: "2. Classical Baseline", sub: baseMode === "raw_zoh" ? "Raw-ZOH 816B @30Hz" : (baseMode === "curv_dr_iso" ? "Curv-DR 36B @10Hz" : "Linear-DR 36B @10Hz"), col: P.danger, pose: curBase, trail: trailBase, ghost: true }},
      {{ title: "3. LatentSync SLDC", sub: SLDCRuntime.LOD_SPECS[lod].bytes + " B/pkt · " + (SLDCRuntime.LOD_SPECS[lod].bytes * 8 * 30 / 1000).toFixed(2) + " kbps", col: P.success, pose: curSLDC, trail: trailSLDC, ghost: true }},
    ];

    for (let i = 0; i < 3; i++) {{
      const v = views[i];
      const ox = i * panelW;
      ctx.save();
      ctx.beginPath(); ctx.rect(ox, 0, panelW, cssH); ctx.clip();
      ctx.translate(ox, 0);

      drawGroundGrid(ctx, cam, panelW, cssH, focal, "rgba(148,163,184,0.12)", "rgba(148,163,184,0.28)", 5, 1.0);
      drawTrail(ctx, trailGT, cam, panelW, cssH, focal, "rgba(148,163,184,0.35)", 1.5, true);
      if (v.ghost) {{
        drawSkeleton(ctx, curGT.joints, curGT.root_yaw, cam, panelW, cssH, focal, {{ color: P.muted, alpha: 0.30, lineW: 2.0, isGhost: true, shadow: false }});
        drawTrail(ctx, v.trail, cam, panelW, cssH, focal, v.col, 2.0, false);
      }} else {{
        drawTrail(ctx, v.trail, cam, panelW, cssH, focal, v.col, 2.2, false);
      }}
      drawSkeleton(ctx, v.pose.joints, v.pose.root_yaw, cam, panelW, cssH, focal, {{ color: v.col, headColor: P.fg, alpha: 1.0, lineW: 3.1 }});

      // Viewport header overlay
      ctx.fillStyle = P.fg;
      ctx.font = "700 11.5px " + cssVar("--font-sans", "system-ui, sans-serif");
      ctx.fillText(v.title, 10, 18);
      ctx.fillStyle = P.muted;
      ctx.font = "500 10px " + cssVar("--font-mono", "monospace");
      ctx.fillText(v.sub, 10, 32);

      // Instant error badge on panels 2 & 3
      if (i > 0) {{
        const instErr = SLDCRuntime.mpjpeCm(v.pose.joints, curGT.joints);
        ctx.fillStyle = v.col;
        ctx.font = "700 11px " + cssVar("--font-mono", "monospace");
        ctx.fillText("err: " + instErr.toFixed(1) + " cm", 10, cssH - 10);
      }} else {{
        ctx.fillStyle = P.c1;
        ctx.font = "700 10.5px " + cssVar("--font-mono", "monospace");
        ctx.fillText(curGT.behaviorName, 10, cssH - 10);
      }}

      // Blackout banner
      if (i > 0 && chanSLDC.blackoutLeft > 0) {{
        ctx.fillStyle = "rgba(239,68,68,0.18)";
        ctx.fillRect(0, cssH * 0.42, panelW, 24);
        ctx.fillStyle = P.danger;
        ctx.font = "700 10.5px " + cssVar("--font-mono", "monospace");
        ctx.textAlign = "center";
        ctx.fillText("BLACKOUT (" + Math.round(chanSLDC.blackoutLeft * 33) + "ms)", panelW * 0.5, cssH * 0.42 + 16);
        ctx.textAlign = "left";
      }}

      ctx.restore();
      if (i > 0) {{
        ctx.strokeStyle = P.border;
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, cssH); ctx.stroke();
      }}
    }}

    // Update Wire Strip & KPIs
    const spec = SLDCRuntime.LOD_SPECS[lod];
    document.getElementById("wire-meta").textContent = spec.bytes + " B (" + (spec.bytes * 8) + "b)";
    document.getElementById("wire-hex").textContent = lastBytes.map(b => b.toString(16).padStart(2, "0").toUpperCase()).join(" ");
    const pulseEl = document.getElementById("pkt-pulse");
    pulseEl.innerHTML = pulseHist.map(v =>
      `<span class="pkt-dot" style="background:${{v === 1 ? P.success : (v === 2 ? P.c3 : P.danger)}};opacity:${{v === 1 ? 0.9 : 0.75}}"></span>`
    ).join("");

    document.getElementById("kpi-beh").textContent = "Action: " + curGT.behaviorName + " · 816 B/tick";
    const bAvg = avg(errBaseHist);
    const sAvg = avg(errSLDCHist);
    document.getElementById("kpi-base-err").textContent = bAvg.toFixed(1) + " cm";
    document.getElementById("kpi-sldc-err").textContent = sAvg.toFixed(1) + " cm";
    const sKbps = (spec.bytes * 8 * 30 / 1000).toFixed(2);
    document.getElementById("kpi-sldc-sub").textContent = sKbps + " kbps · " + Math.round(195.84 / parseFloat(sKbps)) + "× vs raw";
    const bKbps = baseMode === "raw_zoh" ? "195.8 kbps (ZOH)" : "2.88 kbps (36B @10Hz)";
    document.getElementById("kpi-base-sub").textContent = bKbps + " · rolling 3s avg";
  }}

  // Warm up 18 frames before first render so initial frame & preview snapshot look alive and populated!
  for (let w = 0; w < 18; w++) stepSim();
  renderStage();

  // 30Hz physics + neural inference tick loop
  setInterval(() => {{
    if (!paused) stepSim();
    if (document.getElementById("tab-live").classList.contains("active")) renderStage();
  }}, 33);

  // =========================================================================
  // Chart Drawing Helpers (Tabs 2 & 3 — 100% Real PyTorch Eval Data)
  // =========================================================================
  function setupCanvas(id) {{
    const cv = document.getElementById(id);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = cv.clientWidth || 320;
    const h = cv.clientHeight || 220;
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return {{ ctx, w, h, P: palette() }};
  }}

  function drawRDCharts() {{
    // --- Chart 1: Rate-Distortion Pareto (Log Bitrate vs MPJPE) ---
    {{
      const {{ ctx, w, h, P }} = setupCanvas("cv-rd");
      const pad = {{ l: 42, r: 16, t: 14, b: 30 }};
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const pts = EVAL.exp1_rate_distortion_ge30;
      const xMin = Math.log10(0.15), xMax = Math.log10(260);
      const yMax = Math.max(24, Math.ceil(Math.max(...pts.map(p => p.mpjpe_cm)) / 5) * 5);
      const sx = br => pad.l + ((Math.log10(Math.max(0.15, br)) - xMin) / (xMax - xMin)) * pw;
      const sy = y => pad.t + ph - (Math.min(y, yMax) / yMax) * ph;

      // Grid
      ctx.strokeStyle = P.border; ctx.lineWidth = 1;
      [0.2, 1, 5, 20, 100, 200].forEach(bx => {{
        const x = sx(bx);
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
        ctx.fillStyle = P.muted; ctx.font = "10px monospace"; ctx.textAlign = "center";
        ctx.fillText(bx >= 1 ? bx + "k" : bx + "k", x, h - 10);
      }});
      for (let gy = 0; gy <= yMax; gy += 5) {{
        const y = sy(gy);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
        ctx.fillStyle = P.muted; ctx.font = "10px monospace"; ctx.textAlign = "right";
        ctx.fillText(gy + "cm", pad.l - 5, y + 3);
      }}
      ctx.textAlign = "left";

      const famColor = {{ "Raw": P.danger, "Classical": P.c3, "Classical-Strong": P.c5, "Ablation": P.c6, "SLDC": P.c1, "SLDC-Adaptive": P.success }};

      // Connect SLDC Pareto curve
      const sldcPts = pts.filter(p => p.family === "SLDC").sort((a, b) => a.bitrate_kbps - b.bitrate_kbps);
      ctx.strokeStyle = P.c1; ctx.lineWidth = 2;
      ctx.beginPath();
      sldcPts.forEach((p, idx) => {{
        const x = sx(p.bitrate_kbps), y = sy(p.mpjpe_cm);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }});
      ctx.stroke();

      // Connect Classical Strong curve
      const csPts = pts.filter(p => p.family === "Classical-Strong").sort((a, b) => a.bitrate_kbps - b.bitrate_kbps);
      ctx.strokeStyle = P.c5; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.6;
      ctx.beginPath();
      csPts.forEach((p, idx) => {{
        const x = sx(p.bitrate_kbps), y = sy(p.mpjpe_cm);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }});
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw scatter dots
      pts.forEach(p => {{
        const x = sx(p.bitrate_kbps), y = sy(p.mpjpe_cm);
        const col = famColor[p.family] || P.fg;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(x, y, p.family.startsWith("SLDC") ? 5 : 4, 0, Math.PI * 2);
        ctx.fill();
      }});

      document.getElementById("leg-rd").innerHTML = [
        ["SLDC (12B/8B/5B)", P.c1], ["SLDC-Adaptive", P.success], ["Curv-DR (36B)", P.c5],
        ["Linear-DR (36-69B)", P.c3], ["Stateless FSQ (12B)", P.c6], ["Raw 816B", P.danger]
      ].map(([l, c]) => `<span class="leg-item"><i class="leg-swatch" style="background:${{c}}"></i>${{l}}</span>`).join("");
    }}

    // --- Chart 2: Packet Loss Sweep (0% -> 50% GE Bursty) ---
    {{
      const {{ ctx, w, h, P }} = setupCanvas("cv-loss");
      const pad = {{ l: 42, r: 14, t: 14, b: 30 }};
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const rows = EVAL.exp2_loss_sweep;
      const yMax = Math.max(25, Math.ceil(Math.max(...rows.map(r => r.linear_dr_10hz_iso.mpjpe_cm)) / 5) * 5);
      const sx = pct => pad.l + (pct / 50) * pw;
      const sy = y => pad.t + ph - (Math.min(y, yMax) / yMax) * ph;

      ctx.strokeStyle = P.border; ctx.lineWidth = 1;
      [0, 10, 20, 30, 40, 50].forEach(pct => {{
        const x = sx(pct);
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
        ctx.fillStyle = P.muted; ctx.font = "10px monospace"; ctx.textAlign = "center";
        ctx.fillText(pct + "%", x, h - 10);
      }});
      for (let gy = 0; gy <= yMax; gy += 5) {{
        const y = sy(gy);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
        ctx.fillStyle = P.muted; ctx.font = "10px monospace"; ctx.textAlign = "right";
        ctx.fillText(gy + "cm", pad.l - 5, y + 3);
      }}
      ctx.textAlign = "left";

      const series = [
        {{ key: "raw_zoh_30hz", label: "Raw ZOH (196k)", col: P.danger, dash: [3, 3] }},
        {{ key: "linear_dr_10hz_iso", label: "Linear-DR @10Hz (2.9k)", col: P.c3, dash: [] }},
        {{ key: "curv_dr_10hz_iso", label: "Curv-DR @10Hz (2.9k)", col: P.c5, dash: [4, 2] }},
        {{ key: "stateless_fsq_30hz", label: "Stateless FSQ (2.9k)", col: P.c6, dash: [] }},
        {{ key: "sldc_lod0_10hz", label: "SLDC LOD0 @10Hz (0.96k)", col: P.c1, dash: [4, 2] }},
        {{ key: "sldc_lod0_30hz", label: "SLDC LOD0 @30Hz (2.9k)", col: P.success, dash: [] }},
      ];
      series.forEach(s => {{
        ctx.strokeStyle = s.col; ctx.lineWidth = s.key.startsWith("sldc") ? 2.4 : 1.7;
        ctx.setLineDash(s.dash);
        ctx.beginPath();
        rows.forEach((r, i) => {{
          const x = sx(r.loss_pct), y = sy(r[s.key].mpjpe_cm);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
        ctx.setLineDash([]);
        rows.forEach(r => {{
          ctx.fillStyle = s.col;
          ctx.beginPath(); ctx.arc(sx(r.loss_pct), sy(r[s.key].mpjpe_cm), 3, 0, Math.PI * 2); ctx.fill();
        }});
      }});
      document.getElementById("leg-loss").innerHTML = series.map(s =>
        `<span class="leg-item"><i class="leg-swatch" style="background:${{s.col}}"></i>${{s.label}}</span>`
      ).join("");
    }}

    // --- Chart 3: Per-Behavior Grouped Bar Chart ---
    {{
      const {{ ctx, w, h, P }} = setupCanvas("cv-beh");
      const pad = {{ l: 40, r: 12, t: 12, b: 36 }};
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const rows = EVAL.exp3_per_behavior_ge30;
      const yMax = Math.max(15, Math.ceil(Math.max(...rows.map(r => r.linear_dr_10hz_cm)) / 5) * 5);
      const sy = y => pad.t + ph - (Math.min(y, yMax) / yMax) * ph;

      ctx.strokeStyle = P.border; ctx.lineWidth = 1;
      for (let gy = 0; gy <= yMax; gy += 5) {{
        const y = sy(gy);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
        ctx.fillStyle = P.muted; ctx.font = "10px monospace"; ctx.textAlign = "right";
        ctx.fillText(gy + "cm", pad.l - 5, y + 3);
      }}
      const grpW = pw / rows.length;
      const bw = Math.min(18, grpW * 0.22);
      const bars = [
        ["linear_dr_10hz_cm", "Linear-DR @10Hz (2.9k)", P.c3],
        ["curv_dr_10hz_cm", "Curv-DR @10Hz (2.9k)", P.c5],
        ["curv_dr_30hz_cm", "Curv-DR @30Hz (8.6k, 3× BW)", P.c1],
        ["sldc_lod0_30hz_cm", "SLDC LOD0 @30Hz (2.9k)", P.success],
      ];
      rows.forEach((r, idx) => {{
        const cx = pad.l + (idx + 0.5) * grpW;
        bars.forEach(([k, _, col], bi) => {{
          const bx = cx + (bi - 1.5) * (bw + 2) - bw * 0.5;
          const y = sy(r[k]);
          ctx.fillStyle = col;
          ctx.fillRect(bx, y, bw, pad.t + ph - y);
        }});
        ctx.fillStyle = P.muted; ctx.font = "9.5px monospace"; ctx.textAlign = "center";
        ctx.fillText(r.behavior.replace("_", " ").slice(0, 10), cx, h - 12);
      }});
      ctx.textAlign = "left";
      document.getElementById("leg-beh").innerHTML = bars.map(([_, l, c]) =>
        `<span class="leg-item"><i class="leg-swatch" style="background:${{c}}"></i>${{l}}</span>`
      ).join("");
    }}
  }}

  function drawScaleCharts() {{
    // --- Chart 4: MMO Bandwidth Scaling (Log Mbps vs Entities) ---
    {{
      const {{ ctx, w, h, P }} = setupCanvas("cv-scale");
      const pad = {{ l: 46, r: 16, t: 14, b: 30 }};
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const tbl = EVAL.exp5_mmo_scaling.table;
      const xMin = Math.log10(10), xMax = Math.log10(1000);
      const yMin = Math.log10(0.005), yMax = Math.log10(300);
      const sx = n => pad.l + ((Math.log10(n) - xMin) / (xMax - xMin)) * pw;
      const sy = v => pad.t + ph - ((Math.log10(Math.max(0.005, v)) - yMin) / (yMax - yMin)) * ph;

      ctx.strokeStyle = P.border; ctx.lineWidth = 1;
      [10, 50, 100, 500, 1000].forEach(n => {{
        const x = sx(n);
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
        ctx.fillStyle = P.muted; ctx.font = "10px monospace"; ctx.textAlign = "center";
        ctx.fillText(n, x, h - 10);
      }});
      [0.01, 0.1, 1, 10, 100].forEach(m => {{
        const y = sy(m);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
        ctx.fillStyle = P.muted; ctx.font = "10px monospace"; ctx.textAlign = "right";
        ctx.fillText(m + "M", pad.l - 5, y + 3);
      }});
      ctx.textAlign = "left";

      const lines = [
        ["raw_matrices_mbps", "Raw Matrices (816B)", P.danger, []],
        ["quat_pose_30hz_mbps", "Quat Pose (69B @30Hz)", P.c3, []],
        ["compact_dof_30hz_mbps", "Compact DOF (36B @30Hz)", P.c5, [4, 2]],
        ["cloud_video_1080p60_mbps", "Cloud Video 1080p60", P.muted, [3, 3]],
        ["sldc_hier_adaptive_mbps", "SLDC Hier-LOD Broadcast", P.success, []],
      ];
      lines.forEach(([k, _, col, dash]) => {{
        ctx.strokeStyle = col; ctx.lineWidth = k === "sldc_hier_adaptive_mbps" ? 2.6 : 1.7;
        ctx.setLineDash(dash);
        ctx.beginPath();
        tbl.forEach((r, i) => {{
          const x = sx(r.entities), y = sy(r[k]);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
        ctx.setLineDash([]);
      }});
      document.getElementById("leg-scale").innerHTML = lines.map(([_, l, c]) =>
        `<span class="leg-item"><i class="leg-swatch" style="background:${{c}}"></i>${{l}}</span>`
      ).join("");
    }}

    // --- Chart 5: Emergent Semantic Latent PCA Scatter ---
    {{
      const {{ ctx, w, h, P }} = setupCanvas("cv-pca");
      const sem = EVAL.exp6_latency_and_semantics;
      document.getElementById("sub-pca").textContent =
        `Unsupervised linear probe: LOD0(56b)=${{sem.linear_probe_lod0_acc_pct}}% · LOD2(12b)=${{sem.linear_probe_lod2_acc_pct}}% (chance ${{sem.chance_acc_pct}}%)`;
      const pts = sem.pca_points;
      let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
      pts.forEach(p => {{
        if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
        if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
      }});
      const pad = 16;
      const sx = x => pad + ((x - minX) / Math.max(1e-4, maxX - minX)) * (w - pad * 2);
      const sy = y => pad + (1 - (y - minY) / Math.max(1e-4, maxY - minY)) * (h - pad * 2);
      const bCols = [P.muted, P.c1, P.c5, P.success, P.danger, P.c3, P.c6];
      ctx.strokeStyle = P.border; ctx.strokeRect(pad, pad, w - pad * 2, h - pad * 2);
      pts.forEach(p => {{
        ctx.fillStyle = bCols[p[2] % bCols.length];
        ctx.globalAlpha = 0.78;
        ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), 2.6, 0, Math.PI * 2); ctx.fill();
      }});
      ctx.globalAlpha = 1.0;
      document.getElementById("leg-pca").innerHTML = sem.behavior_names.map((n, i) =>
        `<span class="leg-item"><i class="leg-swatch" style="background:${{bCols[i]}}"></i>${{n.replace("_", " ")}}</span>`
      ).join("");
    }}

    // --- Chart 6: Real Hardware Decode Latency (CPU & GPU) ---
    {{
      const {{ ctx, w, h, P }} = setupCanvas("cv-lat");
      const pad = {{ l: 46, r: 16, t: 16, b: 30 }};
      const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
      const rows = EVAL.exp6_latency_and_semantics.latency_table;
      const yMax = Math.max(20, Math.ceil(Math.max(...rows.map(r => r.cpu_ms_per_tick)) / 5) * 5);
      const sy = y => pad.t + ph - (Math.min(y, yMax) / yMax) * ph;

      ctx.strokeStyle = P.border; ctx.lineWidth = 1;
      for (let gy = 0; gy <= yMax; gy += Math.max(5, Math.round(yMax / 4))) {{
        const y = sy(gy);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
        ctx.fillStyle = P.muted; ctx.font = "10px monospace"; ctx.textAlign = "right";
        ctx.fillText(gy + "ms", pad.l - 5, y + 3);
      }}
      // 16.6ms 60fps budget line
      const y60 = sy(16.67);
      ctx.strokeStyle = P.danger; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(pad.l, y60); ctx.lineTo(pad.l + pw, y60); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = P.danger; ctx.font = "600 10px monospace"; ctx.textAlign = "right";
      ctx.fillText("16.6ms (60 FPS budget)", pad.l + pw - 2, y60 - 4);

      const grpW = pw / rows.length;
      const bw = Math.min(20, grpW * 0.30);
      rows.forEach((r, i) => {{
        const cx = pad.l + (i + 0.5) * grpW;
        // CPU bar
        const yc = sy(r.cpu_ms_per_tick);
        ctx.fillStyle = P.c3;
        ctx.fillRect(cx - bw - 1, yc, bw, pad.t + ph - yc);
        // GPU bar
        const yg = sy(r.gpu_ms_per_tick);
        ctx.fillStyle = P.success;
        ctx.fillRect(cx + 1, yg, bw, pad.t + ph - yg);
        ctx.fillStyle = P.muted; ctx.font = "10px monospace"; ctx.textAlign = "center";
        ctx.fillText("N=" + r.entities, cx, h - 10);
      }});
      ctx.textAlign = "left";
      document.getElementById("leg-lat").innerHTML = [
        ["CPU PyTorch Batched (ms)", P.c3],
        ["GPU RTX 4090 Batched (ms)", P.success],
      ].map(([l, c]) => `<span class="leg-item"><i class="leg-swatch" style="background:${{c}}"></i>${{l}}</span>`).join("");
    }}
  }}
}})();
</script>
</body>
</html>
"""


def build_standalone_demo(eval_data: dict, weights_str: str, runtime_js: str) -> str:
    """
    Build full-screen interactive standalone engineering demo (demo/index.html)
    including:
      - Hero 3D Triptych (Ground Truth vs Classical Baseline vs Live SLDC Neural Codec)
      - Live Hex Wire Packet Inspector + 14-Dim FSQ Latent Visualizer + UDP Pulse Bar
      - Live MMO Scale Arena (16 / 36 / 64 / 100 simultaneous articulated 3D agents with
        Distance-Based Hierarchical LOD & real live JS neural decoding!)
      - Embedded Full 6-Experiment Benchmark Summary Table
    """
    eval_str = json.dumps(eval_data, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>LatentSync — Semantic Latent Compression for Ultra-Low-Bandwidth Multiplayer</title>
<style>
  :root {{
    --bg: #080c14;
    --panel: #0f1623;
    --panel2: #151f31;
    --border: rgba(148, 163, 184, 0.16);
    --fg: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --violet: #a855f7;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    font-size: 13.5px;
    line-height: 1.45;
  }}
  .wrap {{
    max-width: 1360px;
    margin: 0 auto;
    padding: 18px 20px 36px;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
  }}
  .brand h1 {{
    margin: 0;
    font-size: 20px;
    letter-spacing: -0.02em;
  }}
  .brand h1 span {{ color: var(--cyan); }}
  .brand p {{
    margin: 3px 0 0;
    color: var(--muted);
    font-size: 12.5px;
  }}
  .nav {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .nav-btn {{
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--muted);
    padding: 8px 14px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 12.5px;
    cursor: pointer;
  }}
  .nav-btn.active {{
    background: rgba(56, 189, 248, 0.16);
    color: var(--cyan);
    border-color: rgba(56, 189, 248, 0.55);
  }}
  .view {{ display: none; }}
  .view.active {{ display: block; }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 14px;
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px 14px;
    align-items: center;
    margin-bottom: 12px;
  }}
  .ctrl {{
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
  }}
  .ctrl label {{ color: var(--muted); font-weight: 600; }}
  .mono {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  select, button.btn {{
    background: var(--panel2);
    color: var(--fg);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  button.btn:hover {{ border-color: var(--cyan); }}
  button.btn.danger {{ border-color: rgba(239,68,68,0.6); color: #fca5a5; background: rgba(239,68,68,0.12); }}
  button.btn.primary {{ border-color: rgba(56,189,248,0.6); color: var(--cyan); background: rgba(56,189,248,0.12); }}
  input[type="range"] {{ accent-color: var(--cyan); width: 110px; }}
  canvas.main-cv {{
    display: block;
    width: 100%;
    height: 410px;
    border-radius: 9px;
    background: #060910;
    border: 1px solid var(--border);
  }}
  canvas.arena-cv {{
    display: block;
    width: 100%;
    height: 490px;
    border-radius: 9px;
    background: #060910;
    border: 1px solid var(--border);
  }}
  .wire-grid {{
    display: grid;
    grid-template-columns: 1.3fr 1.2fr 1fr;
    gap: 12px;
    margin-top: 12px;
  }}
  @media (max-width: 900px) {{ .wire-grid {{ grid-template-columns: 1fr; }} }}
  .subcard {{
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 12px;
  }}
  .subcard h3 {{
    margin: 0 0 6px;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }}
  .fsq-bars {{
    display: grid;
    grid-template-columns: repeat(14, 1fr);
    gap: 4px;
    height: 46px;
    align-items: center;
  }}
  .fsq-col {{
    height: 42px;
    background: rgba(148,163,184,0.1);
    border-radius: 3px;
    position: relative;
    overflow: hidden;
  }}
  .fsq-fill {{
    position: absolute;
    left: 0; right: 0;
    border-radius: 2px;
  }}
  .pulse-row {{
    display: flex;
    gap: 2px;
    height: 20px;
    align-items: flex-end;
    margin-top: 6px;
  }}
  .pulse-bar {{ flex: 1; border-radius: 2px; min-width: 3px; }}
  .beh-row {{
    display: flex; gap: 6px; flex-wrap: wrap; margin-top: 10px; align-items: center;
  }}
  .chip {{
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
    padding: 4px 10px; border-radius: 99px; font-size: 11.5px; font-weight: 600; cursor: pointer;
  }}
  .chip:hover {{ color: var(--fg); border-color: var(--cyan); }}
  .kpi4 {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 12px;
  }}
  @media (max-width: 780px) {{ .kpi4 {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi-num {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .bw-bar-bg {{ height: 10px; background: rgba(148,163,184,0.14); border-radius: 5px; overflow: hidden; margin-top: 4px; }}
  .bw-bar-fg {{ height: 100%; border-radius: 5px; transition: width 0.2s ease; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1><span>LatentSync</span> · Semantic Latent Compression for Multiplayer</h1>
      <p>Live 60 FPS in-browser inference running real RTX 4090-trained SLDC neural weights (17-joint 3D FK · 5–12 B/pkt · 0–50% bursty loss)</p>
    </div>
    <div class="nav">
      <button class="nav-btn active" data-view="hero">Hero Side-by-Side (3D)</button>
      <button class="nav-btn" data-view="arena">MMO Scale Arena (16–100 Live Agents)</button>
      <button class="nav-btn" data-view="bench">Benchmark Tables</button>
    </div>
  </header>

  <!-- VIEW 1: HERO TRIPTYCH -->
  <div id="view-hero" class="view active">
    <div class="card">
      <div class="toolbar">
        <div class="ctrl">
          <label>Packet Loss:</label>
          <input id="h-loss" type="range" min="0" max="50" step="5" value="30" />
          <span id="h-loss-lbl" class="mono" style="color:var(--amber);font-weight:700;min-width:34px;">30%</span>
        </div>
        <div class="ctrl">
          <label>Channel:</label>
          <select id="h-chan">
            <option value="ge" selected>Gilbert-Elliott Bursty</option>
            <option value="iid">IID Uniform Loss</option>
          </select>
        </div>
        <div class="ctrl">
          <label>Baseline:</label>
          <select id="h-base">
            <option value="linear_dr_iso" selected>Linear-DR (36B @10Hz = 2.88 kbps)</option>
            <option value="curv_dr_iso">Curvilinear-DR (36B @10Hz = 2.88 kbps)</option>
            <option value="curv_dr_30">Curvilinear-DR (36B @30Hz = 8.64 kbps)</option>
            <option value="raw_zoh">Raw Matrices ZOH (816B @30Hz = 195.8 kbps)</option>
          </select>
        </div>
        <div class="ctrl">
          <label>SLDC Rate:</label>
          <select id="h-rate">
            <option value="1" selected>30 Hz</option>
            <option value="2">15 Hz</option>
            <option value="3">10 Hz</option>
          </select>
        </div>
        <div class="ctrl">
          <label>SLDC LOD:</label>
          <select id="h-lod">
            <option value="0" selected>LOD-0 Hero (12 B)</option>
            <option value="1">LOD-1 Mid (8 B)</option>
            <option value="2">LOD-2 Far (5 B)</option>
          </select>
        </div>
        <button id="h-bo" class="btn danger">⚡ Inject 500ms Blackout</button>
        <button id="h-juke" class="btn primary">🔀 Inject 180° Surprise Juke</button>
        <button id="h-pause" class="btn">Pause</button>
      </div>

      <canvas id="cv-hero" class="main-cv"></canvas>

      <div class="beh-row">
        <span style="color:var(--muted);font-size:12px;font-weight:600;">Trigger Behavior:</span>
        <button class="chip" data-beh="1">Sprint Curve</button>
        <button class="chip" data-beh="3">Jump Vault</button>
        <button class="chip" data-beh="4">Melee Strike</button>
        <button class="chip" data-beh="5">Dodge Roll</button>
        <button class="chip" data-beh="2">Strafe Orbit</button>
        <button class="chip" data-beh="6">Crouch Reach</button>
        <button class="chip" data-beh="0">Idle Guard</button>
      </div>

      <div class="wire-grid">
        <div class="subcard">
          <h3>Real-Time Wire Packet (Actual Packed Bytes)</h3>
          <div id="h-hex" class="mono" style="font-size:13px;color:var(--cyan);letter-spacing:0.06em;min-height:22px;">--</div>
          <div id="h-pkt-info" class="mono" style="font-size:11px;color:var(--muted);margin-top:4px;">--</div>
          <div id="h-pulse" class="pulse-row"></div>
        </div>
        <div class="subcard">
          <h3>14-Dim Quantized FSQ Semantic Latent (Active LOD Dims)</h3>
          <div id="h-fsq" class="fsq-bars"></div>
        </div>
        <div class="subcard">
          <h3>Rolling 3D MPJPE Sparkline (Red: Baseline · Green: SLDC)</h3>
          <canvas id="cv-spark" style="width:100%;height:68px;display:block;"></canvas>
        </div>
      </div>

      <div class="kpi4">
        <div class="subcard">
          <h3>Server Raw State</h3>
          <div class="kpi-num mono">195.8 kbps</div>
          <div id="h-k-beh" style="color:var(--muted);font-size:11.5px;">816 B/tick · 17 transforms</div>
        </div>
        <div class="subcard">
          <h3>Baseline 3D MPJPE</h3>
          <div id="h-k-berr" class="kpi-num mono" style="color:var(--red);">-- cm</div>
          <div id="h-k-bbw" style="color:var(--muted);font-size:11.5px;">--</div>
        </div>
        <div class="subcard">
          <h3>SLDC 3D MPJPE</h3>
          <div id="h-k-serr" class="kpi-num mono" style="color:var(--green);">-- cm</div>
          <div id="h-k-sbw" style="color:var(--muted);font-size:11.5px;">--</div>
        </div>
        <div class="subcard">
          <h3>Client Neural Decode</h3>
          <div id="h-k-ms" class="kpi-num mono" style="color:var(--cyan);">-- ms</div>
          <div style="color:var(--muted);font-size:11.5px;">Pure JS encode + GRU + 17-joint FK</div>
        </div>
      </div>
    </div>
  </div>

  <!-- VIEW 2: MMO SCALE ARENA -->
  <div id="view-arena" class="view">
    <div class="card">
      <div class="toolbar">
        <div class="ctrl">
          <label>Live Articulated Agents:</label>
          <select id="a-count">
            <option value="16">16 agents (272 mats/tick)</option>
            <option value="36" selected>36 agents (612 mats/tick)</option>
            <option value="64">64 agents (1,088 mats/tick)</option>
            <option value="100">100 agents (1,700 mats/tick)</option>
          </select>
        </div>
        <div class="ctrl">
          <label>Packet Loss:</label>
          <input id="a-loss" type="range" min="0" max="50" step="5" value="30" />
          <span id="a-loss-lbl" class="mono" style="color:var(--amber);font-weight:700;">30%</span>
        </div>
        <button id="a-bo" class="btn danger">⚡ 500ms Arena Blackout</button>
        <div style="margin-left:auto;font-size:12px;color:var(--muted);">
          Distance LOD: <span style="color:var(--cyan);font-weight:700;">● Hero 12B</span> ·
          <span style="color:var(--green);font-weight:700;">● Mid 8B</span> ·
          <span style="color:var(--violet);font-weight:700;">● Far 5B</span>
        </div>
      </div>
      <canvas id="cv-arena" class="arena-cv"></canvas>
      <div class="kpi4">
        <div class="subcard">
          <h3>Raw Transform Matrices</h3>
          <div id="a-raw-bw" class="kpi-num mono" style="color:var(--red);">-- Mbps</div>
          <div class="bw-bar-bg"><div class="bw-bar-fg" style="width:100%;background:var(--red);"></div></div>
        </div>
        <div class="subcard">
          <h3>Quat Pose Sync (69B @30Hz)</h3>
          <div id="a-quat-bw" class="kpi-num mono" style="color:var(--amber);">-- Mbps</div>
          <div class="bw-bar-bg"><div id="a-quat-bar" class="bw-bar-fg" style="width:10%;background:var(--amber);"></div></div>
        </div>
        <div class="subcard">
          <h3>LatentSync Hierarchical LOD</h3>
          <div id="a-sldc-bw" class="kpi-num mono" style="color:var(--green);">-- kbps</div>
          <div class="bw-bar-bg"><div id="a-sldc-bar" class="bw-bar-fg" style="width:1%;background:var(--green);"></div></div>
        </div>
        <div class="subcard">
          <h3>Live Arena Metrics</h3>
          <div id="a-err" class="kpi-num mono" style="color:var(--cyan);">-- cm</div>
          <div id="a-ms" style="color:var(--muted);font-size:11.5px;">-- ms/tick JS decode</div>
        </div>
      </div>
    </div>
  </div>

  <!-- VIEW 3: BENCHMARK TABLES -->
  <div id="view-bench" class="view">
    <div class="card">
      <h2 style="margin:0 0 8px;font-size:15px;">Exp 1: Rate-Distortion Benchmark (256 Held-Out 8s Episodes · 30% Gilbert-Elliott Bursty Loss)</h2>
      <div style="overflow-x:auto;"><table id="tbl-e1"></table></div>
    </div>
    <div class="card">
      <h2 style="margin:0 0 8px;font-size:15px;">Exp 5 &amp; 6: MMO Scaling (10 → 1,000 Entities) &amp; Real Hardware Client Decode Latency</h2>
      <div style="overflow-x:auto;"><table id="tbl-e5"></table></div>
    </div>
  </div>
</div>

<script>
{runtime_js}
</script>
<script>
(function() {{
  const WEIGHTS = {weights_str};
  const EVAL = {eval_str};
  {SHARED_3D_RENDERER_JS}

  const model = new SLDCRuntime.SLDCModel(WEIGHTS);

  // Nav tabs
  document.querySelectorAll(".nav-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("view-" + btn.dataset.view).classList.add("active");
      if (btn.dataset.view === "arena" && arenaAgents.length === 0) initArena(parseInt(document.getElementById("a-count").value, 10));
    }});
  }});

  // =========================================================================
  // VIEW 1: HERO TRIPTYCH
  // =========================================================================
  const heroSim = new SLDCRuntime.LiveAgentSim(2026, [0, 0, 0.3], 15.0);
  const chanS = new SLDCRuntime.LossyChannel(404);
  const chanB = new SLDCRuntime.LossyChannel(404);
  let hSLDC = new SLDCRuntime.SLDCClientState(model, 0);
  let hBase = new SLDCRuntime.BaselineClientState("linear_dr");
  let hLoss = 0.30, hBursty = true, hBaseMode = "linear_dr_iso", hStride = 1, hLod = 0, hPaused = false;
  let hTick = 0, hCamX = 0, hCamZ = 0, hLastMs = 0;
  let hGT = null, hOutB = null, hOutS = null, hLastBytes = [], hLastZ = new Float32Array(14);
  const hPulse = [], hTrailGT = [], hTrailB = [], hTrailS = [], hErrB = [], hErrS = [];

  // Initialize FSQ bars DOM
  const fsqWrap = document.getElementById("h-fsq");
  for (let d = 0; d < 14; d++) {{
    fsqWrap.innerHTML += `<div class="fsq-col"><div id="fsq-b-${{d}}" class="fsq-fill"></div></div>`;
  }}

  document.getElementById("h-loss").addEventListener("input", e => {{
    hLoss = parseInt(e.target.value, 10) / 100.0;
    document.getElementById("h-loss-lbl").textContent = e.target.value + "%";
  }});
  document.getElementById("h-chan").addEventListener("change", e => {{ hBursty = e.target.value === "ge"; }});
  document.getElementById("h-base").addEventListener("change", e => {{
    hBaseMode = e.target.value;
    const m = hBaseMode === "raw_zoh" ? "raw_zoh" : (hBaseMode.startsWith("curv") ? "curvilinear_dr" : "linear_dr");
    hBase = new SLDCRuntime.BaselineClientState(m);
    hErrB.length = 0;
  }});
  document.getElementById("h-rate").addEventListener("change", e => {{ hStride = parseInt(e.target.value, 10); }});
  document.getElementById("h-lod").addEventListener("change", e => {{ hLod = parseInt(e.target.value, 10); }});
  document.getElementById("h-bo").addEventListener("click", () => {{ chanS.injectBlackout(15); chanB.injectBlackout(15); }});
  document.getElementById("h-juke").addEventListener("click", () => heroSim.triggerJuke());
  document.getElementById("h-pause").addEventListener("click", e => {{ hPaused = !hPaused; e.target.textContent = hPaused ? "Resume" : "Pause"; }});
  document.querySelectorAll(".chip[data-beh]").forEach(c => c.addEventListener("click", () => heroSim.triggerBehavior(parseInt(c.dataset.beh, 10))));

  function stepHero() {{
    const t0 = performance.now();
    const gt = heroSim.step(model);
    const first = hTick === 0;
    const sSend = (hTick % hStride === 0);
    const sArr = first ? true : (sSend && chanS.sampleDelivery(hLoss, hBursty, 5.0, hStride));
    const bStride = (hBaseMode === "raw_zoh" || hBaseMode === "curv_dr_30") ? 1 : 3;
    const bSend = (hTick % bStride === 0);
    const bArr = first ? true : (bSend && chanB.sampleDelivery(hLoss, hBursty, 5.0, bStride));

    let pkt = null;
    if (sArr) {{
      pkt = heroSim.encodePacket(model, gt, hLod);
      hLastBytes = pkt.bytes;
      hLastZ = pkt.zQ;
    }}
    hOutS = hSLDC.step(pkt, hLod);
    hLastMs = performance.now() - t0;
    hOutB = hBase.step(gt, bArr);
    hGT = gt;

    hPulse.push(sArr ? 1 : (chanS.blackoutLeft > 0 ? 2 : (sSend ? 0 : 3)));
    if (hPulse.length > 48) hPulse.shift();
    hTrailGT.push([gt.root_x, gt.root_z]);
    hTrailB.push([hOutB.root_x, hOutB.root_z]);
    hTrailS.push([hOutS.root_x, hOutS.root_z]);
    if (hTrailGT.length > 65) {{ hTrailGT.shift(); hTrailB.shift(); hTrailS.shift(); }}
    if (hTick > 4) {{
      hErrB.push(SLDCRuntime.mpjpeCm(hOutB.joints, gt.joints));
      hErrS.push(SLDCRuntime.mpjpeCm(hOutS.joints, gt.joints));
      if (hErrB.length > 100) hErrB.shift();
      if (hErrS.length > 100) hErrS.shift();
    }}
    hCamX += 0.14 * (gt.root_x - hCamX);
    hCamZ += 0.14 * (gt.root_z - hCamZ);
    hTick += 1;
  }}

  function renderHero() {{
    const cv = document.getElementById("cv-hero");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = cv.clientWidth || 1200, H = cv.clientHeight || 410;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {{
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    }}
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#060910"; ctx.fillRect(0, 0, W, H);
    if (!hGT) return;

    const pW = W / 3, focal = Math.min(pW, H) * 1.15;
    const cam = {{ tx: hCamX, ty: 0.95, tz: hCamZ, yaw: 0.5 + Math.sin(hTick * 0.008) * 0.3, pitch: 0.35, dist: 5.1 }};
    const spec = SLDCRuntime.LOD_SPECS[hLod];
    const sHz = 30 / hStride;
    const sKbps = (spec.bytes * 8 * sHz / 1000).toFixed(2);
    const bLabel = hBaseMode === "raw_zoh" ? "Raw-ZOH 816B @30Hz (195.8k)"
      : hBaseMode === "curv_dr_30" ? "Curv-DR 36B @30Hz (8.64k)"
      : hBaseMode === "curv_dr_iso" ? "Curv-DR 36B @10Hz (2.88k)"
      : "Linear-DR 36B @10Hz (2.88k)";

    const panels = [
      {{ title: "1. Ground Truth Server", sub: "17 × 3×4 float32 = 816 B/tick (195.8 kbps)", col: "#38bdf8", pose: hGT, trail: hTrailGT, ghost: false }},
      {{ title: "2. Classical Baseline", sub: bLabel, col: "#ef4444", pose: hOutB, trail: hTrailB, ghost: true }},
      {{ title: "3. LatentSync SLDC (" + spec.name + ")", sub: spec.bytes + " B/pkt @" + sHz + "Hz (" + sKbps + " kbps)", col: "#22c55e", pose: hOutS, trail: hTrailS, ghost: true }},
    ];

    panels.forEach((p, i) => {{
      const ox = i * pW;
      ctx.save();
      ctx.beginPath(); ctx.rect(ox, 0, pW, H); ctx.clip();
      ctx.translate(ox, 0);
      drawGroundGrid(ctx, cam, pW, H, focal, "rgba(148,163,184,0.11)", "rgba(56,189,248,0.22)", 6, 1.0);
      drawTrail(ctx, hTrailGT, cam, pW, H, focal, "rgba(148,163,184,0.32)", 1.5, true);
      if (p.ghost) {{
        drawSkeleton(ctx, hGT.joints, hGT.root_yaw, cam, pW, H, focal, {{ color: "#94a3b8", alpha: 0.30, lineW: 2.0, isGhost: true, shadow: false }});
        drawTrail(ctx, p.trail, cam, pW, H, focal, p.col, 2.2, false);
      }} else {{
        drawTrail(ctx, p.trail, cam, pW, H, focal, p.col, 2.4, false);
      }}
      drawSkeleton(ctx, p.pose.joints, p.pose.root_yaw, cam, pW, H, focal, {{ color: p.col, headColor: "#f8fafc", lineW: 3.4 }});

      ctx.fillStyle = "#f1f5f9"; ctx.font = "700 13px system-ui, sans-serif";
      ctx.fillText(p.title, 12, 22);
      ctx.fillStyle = "#94a3b8"; ctx.font = "500 11px monospace";
      ctx.fillText(p.sub, 12, 38);

      if (i === 0) {{
        ctx.fillStyle = "#38bdf8"; ctx.font = "700 12px monospace";
        ctx.fillText("BEHAVIOR: " + hGT.behaviorName, 12, H - 14);
      }} else {{
        const eCm = SLDCRuntime.mpjpeCm(p.pose.joints, hGT.joints);
        ctx.fillStyle = p.col; ctx.font = "700 12.5px monospace";
        ctx.fillText("Instant 3D MPJPE: " + eCm.toFixed(1) + " cm", 12, H - 14);
      }}
      if (i > 0 && chanS.blackoutLeft > 0) {{
        ctx.fillStyle = "rgba(239,68,68,0.22)";
        ctx.fillRect(0, H * 0.44, pW, 28);
        ctx.fillStyle = "#fca5a5"; ctx.font = "700 12px monospace"; ctx.textAlign = "center";
        ctx.fillText("SIGNAL BLACKOUT · " + Math.round(chanS.blackoutLeft * 33) + "ms LEFT", pW * 0.5, H * 0.44 + 18);
        ctx.textAlign = "left";
      }}
      ctx.restore();
      if (i > 0) {{
        ctx.strokeStyle = "rgba(148,163,184,0.18)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, H); ctx.stroke();
      }}
    }});

    // Wire inspector
    document.getElementById("h-hex").textContent = hLastBytes.map(b => b.toString(16).padStart(2, "0").toUpperCase()).join(" ");
    document.getElementById("h-pkt-info").textContent = `${{spec.bytes}} B (${{spec.bytes*8}} bits) = ${{spec.xBits+spec.zBits+spec.yawBits}}b anchor + ${{spec.activeDims}}×${{spec.bitsPerDim}}b FSQ`;
    document.getElementById("h-pulse").innerHTML = hPulse.map(v => {{
      const col = v === 1 ? "#22c55e" : (v === 2 ? "#f59e0b" : (v === 3 ? "rgba(148,163,184,0.18)" : "#ef4444"));
      const h = v === 3 ? 6 : (v === 1 ? 18 : 14);
      return `<div class="pulse-bar" style="height:${{h}}px;background:${{col}};"></div>`;
    }}).join("");

    for (let d = 0; d < 14; d++) {{
      const el = document.getElementById("fsq-b-" + d);
      const active = d < spec.activeDims;
      const val = hLastZ[d];
      const pct = Math.abs(val) * 50;
      el.style.background = active ? (val >= 0 ? "#38bdf8" : "#a855f7") : "rgba(148,163,184,0.15)";
      el.style.top = val >= 0 ? (50 - pct) + "%" : "50%";
      el.style.height = Math.max(3, pct) + "%";
    }}

    // Sparkline
    const sp = document.getElementById("cv-spark");
    const sw = sp.clientWidth || 300, sh = sp.clientHeight || 68;
    if (sp.width !== sw * 2 || sp.height !== sh * 2) {{ sp.width = sw * 2; sp.height = sh * 2; }}
    const sc = sp.getContext("2d");
    sc.setTransform(2, 0, 0, 2, 0, 0);
    sc.clearRect(0, 0, sw, sh);
    const maxE = Math.max(25, ...hErrB, ...hErrS);
    const drawLine = (arr, col) => {{
      if (arr.length < 2) return;
      sc.strokeStyle = col; sc.lineWidth = 1.8; sc.beginPath();
      arr.forEach((v, idx) => {{
        const x = (idx / Math.max(1, arr.length - 1)) * sw;
        const y = sh - 4 - (v / maxE) * (sh - 8);
        if (idx === 0) sc.moveTo(x, y); else sc.lineTo(x, y);
      }});
      sc.stroke();
    }};
    drawLine(hErrB, "#ef4444");
    drawLine(hErrS, "#22c55e");

    const mean = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0;
    document.getElementById("h-k-beh").textContent = hGT.behaviorName + " · 816 B/tick";
    document.getElementById("h-k-berr").textContent = mean(hErrB).toFixed(1) + " cm";
    document.getElementById("h-k-bbw").textContent = bLabel;
    document.getElementById("h-k-serr").textContent = mean(hErrS).toFixed(1) + " cm";
    document.getElementById("h-k-sbw").textContent = `${{sKbps}} kbps (${{Math.round(195.84 / parseFloat(sKbps))}}× vs raw)`;
    document.getElementById("h-k-ms").textContent = hLastMs.toFixed(2) + " ms";
  }}

  // =========================================================================
  // VIEW 2: MMO SCALE ARENA (16 - 100 LIVE ARTICULATED 3D AGENTS)
  // =========================================================================
  let arenaAgents = [];
  let arenaLoss = 0.30, arenaTick = 0, arenaLastMs = 0, arenaMeanErr = 0;

  function initArena(n) {{
    arenaAgents = [];
    const rng = SLDCRuntime.makeRng(999 + n);
    const rad = n > 50 ? 28.0 : 21.0;
    for (let i = 0; i < n; i++) {{
      const ang = (i / n) * Math.PI * 2 + rng() * 0.4;
      const r = 3.5 + Math.sqrt(rng()) * (rad - 4.0);
      const sim = new SLDCRuntime.LiveAgentSim(3000 + i * 17, [Math.cos(ang) * r, Math.sin(ang) * r, rng() * 6.28 - 3.14], rad);
      const ch = new SLDCRuntime.LossyChannel(5000 + i * 31);
      const cl = new SLDCRuntime.SLDCClientState(model, 0);
      arenaAgents.push({{ sim, ch, cl, lod: 0, gt: null, rec: null, bytesPerSec: 0 }});
    }}
    arenaTick = 0;
  }}

  document.getElementById("a-count").addEventListener("change", e => initArena(parseInt(e.target.value, 10)));
  document.getElementById("a-loss").addEventListener("input", e => {{
    arenaLoss = parseInt(e.target.value, 10) / 100.0;
    document.getElementById("a-loss-lbl").textContent = e.target.value + "%";
  }});
  document.getElementById("a-bo").addEventListener("click", () => arenaAgents.forEach(a => a.ch.injectBlackout(15)));

  function stepArena() {{
    if (!arenaAgents.length) return;
    const t0 = performance.now();
    const camYaw = arenaTick * 0.005;
    const camX = Math.sin(camYaw) * 18.0, camZ = Math.cos(camYaw) * 18.0;
    let totalBytesPerSec = 0, errSum = 0;

    for (let i = 0; i < arenaAgents.length; i++) {{
      const a = arenaAgents[i];
      const gt = a.sim.step(model);
      const dist = Math.hypot(gt.root_x - camX, gt.root_z - camZ);
      const lod = dist < 14 ? 0 : (dist < 26 ? 1 : 2);
      const stride = lod === 0 ? 2 : (lod === 1 ? 3 : 6); // 15Hz Hero, 10Hz Mid, 5Hz Far
      a.lod = lod;
      const spec = SLDCRuntime.LOD_SPECS[lod];
      totalBytesPerSec += spec.bytes * (30 / stride);

      const first = arenaTick === 0;
      const sendNow = (arenaTick + i) % stride === 0;
      const arr = first ? true : (sendNow && a.ch.sampleDelivery(arenaLoss, true, 5.0, stride));
      const pkt = arr ? a.sim.encodePacket(model, gt, lod) : null;
      a.rec = a.cl.step(pkt, lod);
      a.gt = gt;
      errSum += SLDCRuntime.mpjpeCm(a.rec.joints, gt.joints);
    }}
    arenaLastMs = performance.now() - t0;
    arenaMeanErr = errSum / arenaAgents.length;
    arenaTick += 1;

    const N = arenaAgents.length;
    const rawMbps = N * 816 * 8 * 30 / 1e6;
    const quatMbps = N * 69 * 8 * 30 / 1e6;
    const sldcKbps = totalBytesPerSec * 8 / 1000;
    document.getElementById("a-raw-bw").textContent = rawMbps.toFixed(2) + " Mbps";
    document.getElementById("a-quat-bw").textContent = quatMbps.toFixed(2) + " Mbps";
    document.getElementById("a-quat-bar").style.width = Math.max(2, (quatMbps / rawMbps) * 100) + "%";
    document.getElementById("a-sldc-bw").textContent = sldcKbps.toFixed(1) + " kbps";
    document.getElementById("a-sldc-bar").style.width = Math.max(1.5, ((sldcKbps / 1000) / rawMbps) * 100) + "%";
    document.getElementById("a-err").textContent = arenaMeanErr.toFixed(1) + " cm";
    document.getElementById("a-ms").textContent = `${{arenaLastMs.toFixed(1)}} ms/tick (live JS for ${{N}} agents)`;
  }}

  function renderArena() {{
    const cv = document.getElementById("cv-arena");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = cv.clientWidth || 1200, H = cv.clientHeight || 490;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {{
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    }}
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#060910"; ctx.fillRect(0, 0, W, H);
    if (!arenaAgents.length || !arenaAgents[0].rec) return;

    const cam = {{ tx: 0, ty: 0.5, tz: 0, yaw: arenaTick * 0.005, pitch: 0.52, dist: 32.0 }};
    const focal = Math.min(W, H) * 1.15;
    drawGroundGrid(ctx, cam, W, H, focal, "rgba(148,163,184,0.09)", "rgba(56,189,248,0.18)", 14, 2.5);

    const lodColors = ["#38bdf8", "#22c55e", "#a855f7"];
    // Depth sort agents back to front
    const sorted = arenaAgents.map(a => {{
      const p = project3D(a.rec.joints[0], cam, W, H, focal);
      return {{ a, z: p ? p[2] : 999 }};
    }}).sort((x, y) => y.z - x.z);

    for (let i = 0; i < sorted.length; i++) {{
      const a = sorted[i].a;
      drawSkeleton(ctx, a.rec.joints, a.rec.root_yaw, cam, W, H, focal, {{
        color: lodColors[a.lod], headColor: "#f8fafc", lineW: 3.0, shadow: true
      }});
    }}
  }}

  // =========================================================================
  // VIEW 3: POPULATE REAL BENCHMARK TABLES
  // =========================================================================
  (function populateTables() {{
    const t1 = document.getElementById("tbl-e1");
    t1.innerHTML = "<thead><tr><th>Method</th><th>Pkt Size</th><th>Rate</th><th>Bitrate</th><th>vs Raw</th><th>3D MPJPE</th><th>p95 Tail</th><th>Pose Err</th><th>Vel Err</th><th>Jerk Ratio</th></tr></thead><tbody>" +
      EVAL.exp1_rate_distortion_ge30.map(r => {{
        const hl = r.family.startsWith("SLDC") ? ' style="background:rgba(34,197,94,0.07);"' : "";
        return `<tr${{hl}}><td><strong>${{r.name}}</strong></td><td class="mono">${{r.bytes_per_pkt}} B</td><td class="mono">${{r.hz}} Hz</td><td class="mono">${{r.bitrate_kbps.toFixed(2)}} kbps</td><td class="mono">${{r.compression_vs_raw}}×</td><td class="mono"><strong>${{r.mpjpe_cm.toFixed(2)}} cm</strong></td><td class="mono">${{r.p95_mpjpe_cm.toFixed(1)}} cm</td><td class="mono">${{r.pose_err_cm.toFixed(2)}} cm</td><td class="mono">${{r.vel_err_mps.toFixed(2)}} m/s</td><td class="mono">${{r.jerk_ratio.toFixed(2)}}×</td></tr>`;
      }}).join("") + "</tbody>";

    const t5 = document.getElementById("tbl-e5");
    t5.innerHTML = "<thead><tr><th>Entities</th><th>Transform Mats / Tick</th><th>Raw 816B (Mbps)</th><th>Quat 69B (Mbps)</th><th>Compact 36B (Mbps)</th><th>SLDC Hier-LOD (Mbps)</th><th>Compression vs Raw</th></tr></thead><tbody>" +
      EVAL.exp5_mmo_scaling.table.map(r => {{
        const ratio = Math.round(r.raw_matrices_mbps / Math.max(1e-6, r.sldc_hier_adaptive_mbps));
        return `<tr><td class="mono"><strong>${{r.entities}}</strong></td><td class="mono">${{r.transform_matrices_per_tick.toLocaleString()}}</td><td class="mono">${{r.raw_matrices_mbps.toFixed(2)}}</td><td class="mono">${{r.quat_pose_30hz_mbps.toFixed(2)}}</td><td class="mono">${{r.compact_dof_30hz_mbps.toFixed(2)}}</td><td class="mono" style="color:var(--green);font-weight:700;">${{r.sldc_hier_adaptive_mbps.toFixed(3)}}</td><td class="mono" style="color:var(--cyan);font-weight:700;">${{ratio}}×</td></tr>`;
      }}).join("") + "</tbody>";
  }})();

  for (let w = 0; w < 15; w++) stepHero();
  renderHero();

  setInterval(() => {{
    if (document.getElementById("view-hero").classList.contains("active")) {{
      if (!hPaused) stepHero();
      renderHero();
    }} else if (document.getElementById("view-arena").classList.contains("active")) {{
      stepArena();
      renderArena();
    }}
  }}, 33);
}})();
</script>
</body>
</html>
"""


def main():
    with open(os.path.join(ARTIFACTS_DIR, "eval_results.json"), "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "sldc_weights_compact.json"), "r", encoding="utf-8") as f:
        weights_str = f.read()
    with open(os.path.join(DEMO_DIR, "sldc_runtime.js"), "r", encoding="utf-8") as f:
        runtime_js = f.read()

    inline_html = build_inline_report(eval_data, weights_str, runtime_js)
    inline_path = os.path.join(ARTIFACTS_DIR, "inline_report.html")
    with open(inline_path, "w", encoding="utf-8") as f:
        f.write(inline_html)
    print(f"Built inline T3 report: {inline_path} ({len(inline_html.encode('utf-8')) / 1024:.1f} KB)")

    standalone_html = build_standalone_demo(eval_data, weights_str, runtime_js)
    standalone_path = os.path.join(DEMO_DIR, "index.html")
    with open(standalone_path, "w", encoding="utf-8") as f:
        f.write(standalone_html)
    print(f"Built standalone interactive demo: {standalone_path} ({len(standalone_html.encode('utf-8')) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
