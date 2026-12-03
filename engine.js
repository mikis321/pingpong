/* Ping-pong vision engine: table detection, ball tracking, bounce/hit events, rally → point.
   Pure JS, works in browser and Node. All coordinates are in "processing" pixels. */
(function (root) {
  'use strict';

  // ---------- geometry helpers ----------
  function solveLinear(A, b) { // Gaussian elimination, A n×n
    const n = b.length;
    for (let i = 0; i < n; i++) {
      let p = i;
      for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
      [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]];
      for (let r = i + 1; r < n; r++) {
        const f = A[r][i] / A[i][i];
        for (let c = i; c < n; c++) A[r][c] -= f * A[i][c];
        b[r] -= f * b[i];
      }
    }
    const x = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      let s = b[i];
      for (let c = i + 1; c < n; c++) s -= A[i][c] * x[c];
      x[i] = s / A[i][i];
    }
    return x;
  }
  function homography(src, dst) { // maps src[i] -> dst[i]
    const A = [], b = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
    }
    const h = solveLinear(A, b);
    return [...h, 1];
  }
  function applyH(H, x, y) {
    const w = H[6] * x + H[7] * y + H[8];
    return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
  }
  function convexHull(pts) {
    pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [], up = [];
    for (const p of pts) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
    up.pop(); lo.pop();
    return lo.concat(up);
  }
  function polyArea(q) {
    let a = 0;
    for (let i = 0; i < q.length; i++) { const p = q[i], n = q[(i + 1) % q.length]; a += p[0] * n[1] - n[0] * p[1]; }
    return Math.abs(a) / 2;
  }
  function maxAreaQuad(hull) { // pick 4 hull vertices with (locally) max area
    const n = hull.length;
    if (n < 4) return null;
    let idx = [0, Math.floor(n / 4), Math.floor(n / 2), Math.floor(3 * n / 4)];
    const area = (ix) => polyArea([...ix].sort((a, b) => a - b).map(i => hull[i]));
    let best = area(idx), improved = true, it = 0;
    while (improved && it++ < 50) {
      improved = false;
      for (let k = 0; k < 4; k++) {
        for (let c = 0; c < n; c++) {
          if (idx.includes(c)) continue;
          const t = idx.slice(); t[k] = c;
          const a = area(t);
          if (a > best + 1e-6) { best = a; idx = t; improved = true; }
        }
      }
    }
    return idx.sort((a, b) => a - b).map(i => hull[i]);
  }

  // robust line fit y = m x + c
  function ransacLine(pts, tol) {
    if (pts.length < 8) return null;
    let best = null, bestN = 0, seed = 12345;
    const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
    for (let it = 0; it < 250; it++) {
      const a = pts[(rnd() * pts.length) | 0], b = pts[(rnd() * pts.length) | 0];
      if (Math.abs(b[0] - a[0]) < 10) continue;
      const m = (b[1] - a[1]) / (b[0] - a[0]), c = a[1] - m * a[0];
      let n = 0; for (const p of pts) if (Math.abs(p[1] - (m * p[0] + c)) < tol) n++;
      if (n > bestN) { bestN = n; best = [m, c]; }
    }
    if (!best) return null;
    let [m, c] = best;
    let inl = pts.filter(p => Math.abs(p[1] - (m * p[0] + c)) < tol);
    // least squares refine
    let sx = 0, sy = 0, sxx = 0, sxy = 0; for (const p of inl) { sx += p[0]; sy += p[1]; sxx += p[0] * p[0]; sxy += p[0] * p[1]; }
    const n = inl.length, d = n * sxx - sx * sx;
    if (Math.abs(d) > 1e-6) { m = (n * sxy - sx * sy) / d; c = (sy - m * sx) / n; }
    inl = pts.filter(p => Math.abs(p[1] - (m * p[0] + c)) < tol * 1.3);
    return { m, c, inl, proj: (p) => [p[0], m * p[0] + c] };
  }

  // ---------- table detection (blue/purple table top) ----------
  function isTableColor(r, g, b) { return b > 105 && b - r > 28 && b - g > 26 && r < 215; }

  const MS = 3; // mask grid step
  function colorMask(rgba, W, H) {
    const s = MS, w = Math.floor(W / s), h = Math.floor(H / s), m = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = ((y * s) * W + x * s) * 4;
      if (isTableColor(rgba[i], rgba[i + 1], rgba[i + 2])) m[y * w + x] = 1;
    }
    return { m, w, h };
  }
  function pointInQuad(q, x, y) {
    let inside = false;
    for (let i = 0, j = q.length - 1; i < q.length; j = i++) {
      const [xi, yi] = q[i], [xj, yj] = q[j];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }

  function detectTable(rgba, W, H) {
    const s = 3, w = Math.floor(W / s), h = Math.floor(H / s);
    const m = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = ((y * s) * W + x * s) * 4;
      if (isTableColor(rgba[i], rgba[i + 1], rgba[i + 2])) m[y * w + x] = 1;
    }
    // largest connected component (4-connectivity, BFS)
    const lab = new Int32Array(w * h); let best = null, bestN = 0, L = 0;
    const q = new Int32Array(w * h);
    for (let p0 = 0; p0 < w * h; p0++) {
      if (!m[p0] || lab[p0]) continue;
      L++; let qh = 0, qt = 0; q[qt++] = p0; lab[p0] = L;
      while (qh < qt) {
        const p = q[qh++], x = p % w, y = (p / w) | 0;
        if (x > 0 && m[p - 1] && !lab[p - 1]) { lab[p - 1] = L; q[qt++] = p - 1; }
        if (x < w - 1 && m[p + 1] && !lab[p + 1]) { lab[p + 1] = L; q[qt++] = p + 1; }
        if (y > 0 && m[p - w] && !lab[p - w]) { lab[p - w] = L; q[qt++] = p - w; }
        if (y < h - 1 && m[p + w] && !lab[p + w]) { lab[p + w] = L; q[qt++] = p + w; }
      }
      if (qt > bestN) { bestN = qt; best = L; }
    }
    if (!best || bestN < (w * h) * 0.004) return null;
    // top & bottom boundary per column of the component
    const top = [], bot = [];
    for (let x = 0; x < w; x++) {
      let t0 = -1, b0 = -1;
      for (let y = 0; y < h; y++) if (lab[y * w + x] === best) { if (t0 < 0) t0 = y; b0 = y; }
      if (t0 >= 0) { top.push([x * s + s / 2, t0 * s]); bot.push([x * s + s / 2, b0 * s + s - 1]); }
    }
    const lt = ransacLine(top, 2.2 * s), lb = ransacLine(bot, 2.2 * s);
    if (!lt || !lb) return null;
    const ext = (line) => { let a = null, b = null; for (const p of line.inl) { if (!a || p[0] < a[0]) a = p; if (!b || p[0] > b[0]) b = p; } return [line.proj(a), line.proj(b)]; };
    const [LF, RF] = ext(lt), [LN, RN] = ext(lb);
    const quad = [LF, RF, RN, LN];
    if (RF[0] - LF[0] < w * s * 0.12 || RN[0] - LN[0] < w * s * 0.12) return null;
    return makeTable(quad, bestN * s * s);
  }

  // order corners: LF, RF, RN, LN (left/right by x; far = smaller y)
  function makeTable(quad, pixArea) {
    const byX = quad.slice().sort((a, b) => a[0] - b[0]);
    const left = byX.slice(0, 2).sort((a, b) => a[1] - b[1]);
    const right = byX.slice(2).sort((a, b) => a[1] - b[1]);
    const LF = left[0], LN = left[1], RF = right[0], RN = right[1];
    const corners = [LF, RF, RN, LN];
    const H = homography(corners, [[0, 0], [2.74, 0], [2.74, 1.525], [0, 1.525]]);
    const Hinv = homography([[0, 0], [2.74, 0], [2.74, 1.525], [0, 1.525]], corners);
    const xs = corners.map(c => c[0]), ys = corners.map(c => c[1]);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    const Lpx = maxX - minX;
    const netF = applyH(Hinv, 1.37, 0), netN = applyH(Hinv, 1.37, 1.525), netC = applyH(Hinv, 1.37, 0.7625);
    return { corners, H, Hinv, minX, maxX, minY, maxY, Lpx, netF, netN, netC, pixArea };
  }
  function tableFromCorners(c) { return makeTable(c, 0); }

  // side of ball relative to net: -1 left, +1 right (uses image x of net line at ball height)
  function sideOf(T, x, y) {
    // net plane is vertical: in an upright camera it projects to ~vertical band; use the net centre column
    return x < T.netC[0] ? -1 : 1;
  }
  // image y of the table near edge at a given x (approx table surface level, bottom)
  function surfaceY(T, x) {
    const [LF, RF, RN, LN] = T.corners;
    const ix = (a, b) => { const t = (x - a[0]) / ((b[0] - a[0]) || 1e-6); return a[1] + (b[1] - a[1]) * t; };
    return Math.max(ix(LN, RN), ix(LF, RF));
  }

  // smoothness: mean |2nd difference| / mean |1st difference| over last k points (time-normalized)
  function trackJerk(p, k) {
    const n = p.length, s = Math.max(1, n - k);
    let a = 0, v = 0, c = 0;
    for (let i = s; i < n - 1; i++) {
      const d1 = p[i].t - p[i - 1].t, d2 = p[i + 1].t - p[i].t;
      const v1x = (p[i].x - p[i - 1].x) / d1, v1y = (p[i].y - p[i - 1].y) / d1;
      const v2x = (p[i + 1].x - p[i].x) / d2, v2y = (p[i + 1].y - p[i].y) / d2;
      a += Math.hypot(v2x - v1x, v2y - v1y); v += (Math.hypot(v1x, v1y) + Math.hypot(v2x, v2y)) / 2; c++;
    }
    return c ? a / (v + 1e-6) : 9;
  }


  // ---------- snap table outline to the white border lines + centre line ----------
  function lineResponse(rgba, W, H, box) {
    const { x0, y0, x1, y1 } = box, w = x1 - x0, h = y1 - y0;
    const L = new Float32Array(w * h), lowSat = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = ((y + y0) * W + x + x0) * 4, r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
      L[y * w + x] = (r * 77 + g * 150 + b * 29) / 256;
      lowSat[y * w + x] = (Math.max(r, g, b) - Math.min(r, g, b)) < 70 ? 1 : 0;
    }
    // local mean (7x7) via integral image
    const I = new Float64Array((w + 1) * (h + 1));
    for (let y = 0; y < h; y++) { let row = 0; for (let x = 0; x < w; x++) { row += L[y * w + x]; I[(y + 1) * (w + 1) + x + 1] = I[y * (w + 1) + x + 1] + row; } }
    const R = new Float32Array(w * h), k = 3;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const ya = Math.max(0, y - k), yb = Math.min(h, y + k + 1), xa = Math.max(0, x - k), xb = Math.min(w, x + k + 1);
      const m = (I[yb * (w + 1) + xb] - I[ya * (w + 1) + xb] - I[yb * (w + 1) + xa] + I[ya * (w + 1) + xa]) / ((yb - ya) * (xb - xa));
      const v = L[y * w + x] - m - 6;
      R[y * w + x] = lowSat[y * w + x] && v > 0 ? Math.min(v, 50) : 0;
    }
    return { R, w, h, x0, y0 };
  }
  function edgeScore(M, a, b, n) {
    let s = 0;
    for (let i = 0; i <= n; i++) {
      const x = Math.round(a[0] + (b[0] - a[0]) * i / n) - M.x0, y = Math.round(a[1] + (b[1] - a[1]) * i / n) - M.y0;
      let best = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx >= 0 && yy >= 0 && xx < M.w && yy < M.h) { const v = M.R[yy * M.w + xx]; if (v > best) best = v; }
      }
      s += best;
    }
    return s / (n + 1);
  }
  function outlineScore(M, c) {
    const T = makeTable(c, 0);
    const m0 = applyH(T.Hinv, 0, 0.7625), mA = applyH(T.Hinv, 1.25, 0.7625), mB = applyH(T.Hinv, 1.49, 0.7625), m1 = applyH(T.Hinv, 2.74, 0.7625);
    const [LF, RF, RN, LN] = T.corners;
    return edgeScore(M, LF, RF, 80) + edgeScore(M, RF, RN, 30) + 1.2 * edgeScore(M, RN, LN, 80) + edgeScore(M, LN, LF, 30)
      + 0.8 * (edgeScore(M, m0, mA, 40) + edgeScore(M, mB, m1, 40));
  }
  // full automatic outline: colour mask gives a rough quad, then each corner is searched
  // over a wide area to best match the white border lines and the centre line
  function autoCorners(rgba, W, H) {
    const T = detectTable(rgba, W, H);
    if (!T) return null;
    let c = T.corners.map(p => p.slice()); // LF, RF, RN, LN
    const L = T.Lpx;
    const box = { x0: Math.max(0, Math.floor(T.minX - 0.15 * L)), y0: Math.max(0, Math.floor(T.minY - 0.3 * L)), x1: Math.min(W, Math.ceil(T.maxX + 0.15 * L)), y1: Math.min(H, Math.ceil(T.maxY + 0.15 * L)) };
    const M = lineResponse(rgba, W, H, box);
    const area = (q) => { let a = 0; for (let i = 0; i < 4; i++) { const p = q[i], n = q[(i + 1) % 4]; a += p[0] * n[1] - n[0] * p[1]; } return Math.abs(a) / 2; };
    const minArea = T.pixArea * 0.9; // the outline must cover at least the visible blue top
    const ok = (q) => {
      const [lf, rf, rn, ln] = q;
      return lf[1] < ln[1] - 0.04 * L && rf[1] < rn[1] - 0.06 * L && lf[0] > ln[0] + 0.01 * L && rf[0] > lf[0] + 0.3 * L && area(q) >= minArea;
    };
    const search = (k, xa, xb, ya, yb, step) => {
      let best = ok(c) ? outlineScore(M, c) : -1, bp = c[k].slice();
      for (let y = ya; y <= yb; y += step) for (let x = xa; x <= xb; x += step) {
        const t = c.map(p => p.slice()); t[k] = [x, y];
        if (!ok(t)) continue;
        const v = outlineScore(M, t);
        if (v > best) { best = v; bp = [x, y]; }
      }
      c[k] = bp;
    };
    const [LF, RF, RN, LN] = c;
    // far corners are the uncertain ones (glare, net, players): search wide, two passes
    // the right/far corner from the colour mask is reliable; the left/far one is often hidden by glare or the player
    for (let round = 0; round < 3; round++) {
      const ln = c[3], rn = c[2];
      search(0, ln[0] + 2, ln[0] + 0.55 * (rn[0] - ln[0]), Math.max(box.y0, ln[1] - 0.35 * L), ln[1], 3);
      search(0, c[0][0] - 4, c[0][0] + 4, c[0][1] - 4, c[0][1] + 4, 1);
      c = refineCorners(rgba, W, H, c, 8).corners; // let the other three settle onto the lines
    }
    return refineCorners(rgba, W, H, c, 12).corners;
  }

  function refineCorners(rgba, W, H, corners, maxShift) {
    maxShift = maxShift || 12;
    const xs = corners.map(p => p[0]), ys = corners.map(p => p[1]);
    const box = { x0: Math.max(0, Math.floor(Math.min(...xs) - 30)), y0: Math.max(0, Math.floor(Math.min(...ys) - 30)), x1: Math.min(W, Math.ceil(Math.max(...xs) + 30)), y1: Math.min(H, Math.ceil(Math.max(...ys) + 30)) };
    const M = lineResponse(rgba, W, H, box);
    let c = makeTable(corners.map(p => p.slice()), 0).corners.map(p => p.slice());
    const c0 = c.map(p => p.slice());
    let best = outlineScore(M, c);
    for (const step of [3, 2, 1, 0.5]) {
      let improved = true, it = 0;
      while (improved && it++ < 25) {
        improved = false;
        for (let k = 0; k < 4; k++) for (let d = 0; d < 2; d++) for (const sg of [-1, 1]) {
          const t = c.map(p => p.slice()); t[k][d] += sg * step;
          if (Math.abs(t[k][d] - c0[k][d]) > maxShift) continue;
          const v = outlineScore(M, t);
          if (v > best + 1e-6) { best = v; c = t; improved = true; }
        }
      }
    }
    return { corners: c, score: best };
  }

  // ---------- engine ----------
  function Engine(opts) {
    opts = opts || {};
    this.W = opts.width; this.H = opts.height;
    this.onEvent = opts.onEvent || function () {};
    this.table = null; this.manualTable = false;
    this.prev = null; this.prev2 = null;
    this.tracks = []; this.nextId = 1;
    this.frame = 0;
    this.rally = null; this.lastBallT = -1e9; this.cooldownUntil = 0;
    this.ballHist = []; // confirmed ball points {t,x,y}
    this.debug = { cands: [], ball: null, roi: null };
    this.lastTableDetect = -1e9;
    this.sens = opts.sensitivity || 1;
  }
  // corners: [LF, RF, RN, LN] in processing pixels. If rgba given, remember table appearance to follow camera shifts.
  Engine.prototype.setTableCorners = function (c, rgba, snap) {
    if (c && rgba && snap) c = refineCorners(rgba, this.W, this.H, c, 15).corners;
    this.table = c ? tableFromCorners(c) : null; this.manualTable = !!c;
    this.calib = null;
    if (c && rgba) {
      const { m, w, h } = colorMask(rgba, this.W, this.H);
      const pts = [];
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
        if (m[y * w + x] && pointInQuad(c, x * MS, y * MS)) pts.push(x, y);
      this.calib = { corners: c.map(p => p.slice()), pts: Int32Array.from(pts), shift: [0, 0] };
    }
  };
  // estimate camera translation vs calibration frame by matching table mask
  Engine.prototype.followCamera = function (rgba) {
    const C = this.calib; if (!C || C.pts.length < 40) return;
    const { m, w, h } = colorMask(rgba, this.W, this.H);
    const P = C.pts, n = P.length / 2, stride = Math.max(1, Math.floor(n / 1500));
    const score = (dx, dy) => {
      let sc = 0;
      for (let k = 0; k < n; k += stride) {
        const x = P[2 * k] + dx, y = P[2 * k + 1] + dy;
        if (x >= 0 && y >= 0 && x < w && y < h && m[y * w + x]) sc++;
      }
      return sc;
    };
    const R = 34; let best = [0, 0], bs = -1;
    const [cx, cy] = [Math.round(C.shift[0] / MS), Math.round(C.shift[1] / MS)];
    for (let dy = -R; dy <= R; dy += 2) for (let dx = -R; dx <= R; dx += 2) {
      const v = score(cx + dx, cy + dy); if (v > bs) { bs = v; best = [cx + dx, cy + dy]; }
    }
    const b0 = best.slice();
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      const v = score(b0[0] + dx, b0[1] + dy); if (v > bs) { bs = v; best = [b0[0] + dx, b0[1] + dy]; }
    }
    if (bs < (n / stride) * 0.35) return; // table not visible enough
    const nx = best[0] * MS, ny = best[1] * MS;
    C.shift = [nx, ny];
    // fine-tune: snap the shifted outline to the white border / centre lines (handles small rotation/zoom)
    const base = C.corners.map(p => [p[0] + nx, p[1] + ny]);
    const ref = refineCorners(rgba, this.W, this.H, base, 7);
    const prev = this.table ? this.table.corners : ref.corners;
    // light smoothing to avoid jitter
    const c = ref.corners.map((p, i) => Math.hypot(p[0] - prev[i][0], p[1] - prev[i][1]) > 6 ? p : [prev[i][0] * 0.4 + p[0] * 0.6, prev[i][1] * 0.4 + p[1] * 0.6]);
    this.table = tableFromCorners(c);
  };

  Engine.prototype.roi = function () {
    const T = this.table, L = T.Lpx;
    const x0 = Math.max(0, Math.floor(T.minX - 0.22 * L)), x1 = Math.min(this.W, Math.ceil(T.maxX + 0.22 * L));
    const y0 = Math.max(0, Math.floor(T.minY - 0.6 * L)), y1 = Math.min(this.H, Math.ceil(T.maxY + 0.22 * L));
    return { x0, x1, y0, y1 };
  };

  // process one RGBA frame (full processing-size image) at time t (seconds)
  Engine.prototype.process = function (rgba, t) {
    this.frame++;
    const W = this.W, H = this.H;
    if (this.calib && t - this.lastTableDetect > 0.3) { this.followCamera(rgba); this.lastTableDetect = t; }
    if (!this.manualTable && (t - this.lastTableDetect > 1.0 || !this.table)) {
      // re-detect table periodically (not mid-rally to keep geometry stable)
      if (!this.rally || !this.table) {
        const T = detectTable(rgba, W, H);
        if (T) {
          // smooth with previous if similar
          if (this.table && Math.abs(T.minX - this.table.minX) < 20 && Math.abs(T.maxX - this.table.maxX) < 20) {
            const c = this.table.corners.map((p, i) => [p[0] * 0.5 + T.corners[i][0] * 0.5, p[1] * 0.5 + T.corners[i][1] * 0.5]);
            this.table = makeTable(c, T.pixArea);
          } else this.table = T;
        }
        this.lastTableDetect = t;
      }
    }
    if (!this.table) { this.debug.cands = []; this.prev = null; return; }
    if (!this.sideT || t - this.sideT > 0.12) { this.sideT = t; this.sampleSides(rgba, t); }
    // keep the search window stable (small outline tweaks must not reset frame differencing)
    const want = this.roi();
    const F = this.roiFixed;
    if (!F || want.x0 < F.x0 || want.y0 < F.y0 || want.x1 > F.x1 || want.y1 > F.y1 ||
        (want.x0 - F.x0) > 60 || (want.y0 - F.y0) > 60 || (F.x1 - want.x1) > 60 || (F.y1 - want.y1) > 60) {
      this.roiFixed = { x0: Math.max(0, want.x0 - 24), y0: Math.max(0, want.y0 - 24), x1: Math.min(this.W, want.x1 + 24), y1: Math.min(this.H, want.y1 + 24) };
    }
    const R = this.roiFixed; this.debug.roi = R;
    const rw = R.x1 - R.x0, rh = R.y1 - R.y0;
    const g = new Uint8Array(rw * rh), white = new Uint8Array(rw * rh);
    for (let y = 0; y < rh; y++) {
      let i = ((y + R.y0) * W + R.x0) * 4, o = y * rw;
      for (let x = 0; x < rw; x++, i += 4, o++) {
        const r = rgba[i], gg = rgba[i + 1], b = rgba[i + 2];
        const mx = r > gg ? (r > b ? r : b) : (gg > b ? gg : b), mn = r < gg ? (r < b ? r : b) : (gg < b ? gg : b);
        g[o] = (r * 77 + gg * 150 + b * 29) >> 8;
        // whitish / orange-ish ball: bright, low saturation  OR orange
        white[o] = (mx > 140 && (mx - mn) < 0.38 * mx) || (r > 170 && r - b > 90 && gg > 70) ? 1 : 0;
      }
    }
    const sameRoi = this.prevRoi && this.prevRoi.x0 === R.x0 && this.prevRoi.y0 === R.y0 && this.prevRoi.x1 === R.x1 && this.prevRoi.y1 === R.y1;
    const cands = [];
    if (this.prev && this.prev2 && sameRoi) {
      const th = 22 / this.sens, p1 = this.prev, p2 = this.prev2;
      const m = new Uint8Array(rw * rh);
      for (let o = 0; o < rw * rh; o++) {
        if (white[o] && Math.abs(g[o] - p1[o]) > th && Math.abs(g[o] - p2[o]) > th) m[o] = 1;
      }
      // connected components
      const lab = new Int32Array(rw * rh), q = new Int32Array(4096);
      let L = 0;
      const maxA = Math.max(30, (this.table.Lpx / 40) ** 2 * 2.2), minA = 2;
      const maxS = Math.max(6, this.table.Lpx / 22);
      for (let p0 = 0; p0 < rw * rh; p0++) {
        if (!m[p0] || lab[p0]) continue;
        L++; let qh = 0, qt = 0; q[qt++] = p0; lab[p0] = L;
        let sx = 0, sy = 0, n = 0, bx0 = 1e9, bx1 = -1, by0 = 1e9, by1 = -1, big = false;
        while (qh < qt) {
          const p = q[qh++], x = p % rw, y = (p / rw) | 0;
          sx += x; sy += y; n++;
          if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y;
          const nb = [x > 0 ? p - 1 : -1, x < rw - 1 ? p + 1 : -1, y > 0 ? p - rw : -1, y < rh - 1 ? p + rw : -1,
            (x > 0 && y > 0) ? p - rw - 1 : -1, (x < rw - 1 && y > 0) ? p - rw + 1 : -1, (x > 0 && y < rh - 1) ? p + rw - 1 : -1, (x < rw - 1 && y < rh - 1) ? p + rw + 1 : -1];
          for (const np of nb) {
            if (np >= 0 && m[np] && !lab[np]) { lab[np] = L; if (qt < 4096) q[qt++] = np; else big = true; }
          }
        }
        const bw = bx1 - bx0 + 1, bh = by1 - by0 + 1;
        if (big || n < minA || n > maxA || bw > maxS * 1.6 || bh > maxS * 1.6) continue;
        if (Math.max(bw, bh) > 3.2 * Math.min(bw, bh) + 2) continue;
        // isolation: count motion pixels in a ring around blob (noise from bodies is clustered)
        const cx = sx / n, cy = sy / n, rad = Math.max(bw, bh) * 1.5 + 4;
        let ring = 0;
        for (let yy = Math.max(0, Math.floor(cy - rad)); yy <= Math.min(rh - 1, Math.ceil(cy + rad)); yy += 1)
          for (let xx = Math.max(0, Math.floor(cx - rad)); xx <= Math.min(rw - 1, Math.ceil(cx + rad)); xx += 1) {
            const o = yy * rw + xx;
            if (lab[o] !== L && (Math.abs(g[o] - p1[o]) > th)) ring++;
          }
        if (ring > n * 3 + 6) continue;
        cands.push({ x: cx + R.x0, y: cy + R.y0, a: n });
      }
    }
    this.prev2 = sameRoi ? this.prev : null; this.prev = g; this.prevRoi = R;
    this.markHot(cands, t);
    this.debug.cands = cands;
    this.track(cands, t);
    this.addHeat(cands);
  };

  // ---------- player appearance (who stands on which side) ----------
  const SIG_BINS = 24;
  function colorBin(r, g, b) {
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), v = mx / 255, sat = mx ? (mx - mn) / mx : 0;
    if (sat < 0.22 || mx < 40) return Math.min(3, (v * 4) | 0); // greys: black .. white
    let h; const d = mx - mn;
    if (mx === r) h = ((g - b) / d + 6) % 6; else if (mx === g) h = (b - r) / d + 2; else h = (r - g) / d + 4;
    return 4 + ((h / 6 * 10) | 0) * 2 + (v > 0.55 ? 1 : 0); // 10 hues x 2 brightness
  }
  Engine.prototype.sampleSides = function (rgba, t) {
    const T = this.table; if (!T) return;
    const L = T.Lpx, W = this.W, H = this.H, st = 4;
    const regs = {
      L: [Math.max(0, T.minX - 0.4 * L), Math.min(W, T.minX + 0.22 * L)],
      R: [Math.max(0, T.maxX - 0.22 * L), Math.min(W, T.maxX + 0.4 * L)]
    };
    const y0 = Math.max(0, T.minY - 0.7 * L), y1 = Math.min(H, T.maxY + 0.45 * L);
    if (!this.sig) this.sig = { L: new Float32Array(SIG_BINS), R: new Float32Array(SIG_BINS), nL: 0, nR: 0, prev: null, t: t };
    const S = this.sig, dt = Math.min(2, Math.max(0, t - S.t)); S.t = t;
    const decay = Math.exp(-dt / 12);
    const cur = {};
    for (const side of ['L', 'R']) {
      const [x0, x1] = regs[side], h = S[side];
      for (let k = 0; k < SIG_BINS; k++) h[k] *= decay;
      S['n' + side] *= decay;
      const lum = [], pv = S.prev && S.prev[side];
      let idx = 0;
      for (let y = y0 | 0; y < y1; y += st) for (let x = x0 | 0; x < x1; x += st) {
        const i = (y * W + x) * 4, r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
        const l = (r * 77 + g * 150 + b * 29) >> 8; lum.push(l);
        if (pv && pv.length === undefined) {}
        if (pv && Math.abs(l - pv[idx]) > 18 && !isTableColor(r, g, b)) { h[colorBin(r, g, b)] += 1; S['n' + side] += 1; }
        idx++;
      }
      cur[side] = lum;
    }
    S.prev = cur;
  };
  Engine.prototype.resetSides = function () { this.sig = null; };
  Engine.prototype.sideSignature = function () {
    const S = this.sig; if (!S) return null;
    const norm = (h, n) => n > 1 ? Array.from(h, v => v / n) : null;
    return { L: norm(S.L, S.nL), R: norm(S.R, S.nR), nL: S.nL, nR: S.nR };
  };
  function sigDistance(a, b) { // Hellinger distance between two histograms (0 same .. 1 different)
    let bc = 0; for (let k = 0; k < a.length; k++) bc += Math.sqrt(Math.max(0, a[k]) * Math.max(0, b[k]));
    return Math.sqrt(Math.max(0, 1 - bc));
  }

  // ---------- noise heat map: places that keep producing candidates (reflections, clothes) ----------
  Engine.prototype.markHot = function (cands, t) {
    const cs = 8, gw = Math.ceil(this.W / cs), gh = Math.ceil(this.H / cs);
    if (!this.heat) { this.heat = new Float32Array(gw * gh); this.heatT = t; }
    const dt = Math.max(0, Math.min(1, t - this.heatT)); this.heatT = t;
    if (dt > 0) { const f = Math.exp(-dt / 2.5), H = this.heat; for (let i = 0; i < H.length; i++) H[i] *= f; }
    for (const c of cands) {
      const gx = Math.min(gw - 1, Math.max(0, (c.x / cs) | 0)), gy = Math.min(gh - 1, Math.max(0, (c.y / cs) | 0));
      let sum = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = gx + dx, yy = gy + dy; if (xx >= 0 && yy >= 0 && xx < gw && yy < gh) sum += this.heat[yy * gw + xx];
      }
      c.hot = sum > 5;
    }
  };
  // heat is added after tracking, skipping the candidate that belongs to the ball itself
  Engine.prototype.addHeat = function (cands) {
    const cs = 8, gw = Math.ceil(this.W / cs), gh = Math.ceil(this.H / cs);
    for (const c of cands) {
      if (c.isBall) continue;
      const gx = Math.min(gw - 1, Math.max(0, (c.x / cs) | 0)), gy = Math.min(gh - 1, Math.max(0, (c.y / cs) | 0));
      this.heat[gy * gw + gx] += 1;
    }
  };

  // ---------- tracking ----------
  Engine.prototype.track = function (cands, t) {
    const T = this.table, L = T.Lpx;
    const used = new Array(cands.length).fill(false);
    // extend existing tracks: global greedy matching, best (normalised) distance first
    const pairs = [];
    for (const tr of this.tracks) {
      const dt = t - tr.t;
      const px = tr.x + tr.vx * dt, py = tr.y + tr.vy * dt + 0.5 * tr.ay * dt * dt;
      const gate = L * 0.035 + Math.hypot(tr.vx, tr.vy) * dt * 0.45 + (tr.hits < 2 ? L * 0.12 : 0);
      const rq = tr.pts.slice(-8), noisy = rq.filter(q => q.hot).length > rq.length * 0.34;
      for (let i = 0; i < cands.length; i++) {
        const d = Math.hypot(cands[i].x - px, cands[i].y - py);
        if (d < gate) pairs.push([(d / gate) * (noisy ? 1.6 : 1) + (this.ballTrackId === tr.id ? -0.15 : 0), tr, i]);
      }
    }
    pairs.sort((a, b) => a[0] - b[0]);
    const done = new Set();
    for (const [, tr, i] of pairs) {
      if (used[i] || done.has(tr)) continue;
      used[i] = true; done.add(tr);
      const dt = t - tr.t, c = cands[i];
      const nvx = (c.x - tr.x) / dt, nvy = (c.y - tr.y) / dt;
      if (tr.hits >= 1) { tr.vx = 0.4 * tr.vx + 0.6 * nvx; tr.vy = 0.4 * tr.vy + 0.6 * nvy; } else { tr.vx = nvx; tr.vy = nvy; }
      tr.x = c.x; tr.y = c.y; tr.t = t; tr.hits++; tr.miss = 0; tr.lastCand = c;
      tr.pts.push({ t, x: c.x, y: c.y, hot: !!c.hot }); if (c.hot) tr.hot = (tr.hot || 0) + 1;
      if (tr.pts.length > 400) tr.pts.shift();
      tr.speedSum += Math.hypot(nvx, nvy);
    }
    for (const tr of this.tracks) if (!done.has(tr)) tr.miss++;
    this.tracks = this.tracks.filter(tr => t - tr.t < 0.12);
    for (let i = 0; i < cands.length; i++) {
      if (used[i] || this.tracks.length > 40) continue;
      const c = cands[i];
      this.tracks.push({ id: this.nextId++, x: c.x, y: c.y, vx: 0, vy: 0, ay: 0, t, hits: 0, miss: 0, pts: [{ t, x: c.x, y: c.y, hot: !!c.hot }], speedSum: 0, hot: c.hot ? 1 : 0 });
    }
    // choose the ball: confirmed, fast-moving track
    let ball = null, bs = 0;
    const minSpeed = L * 0.25; // px/s
    for (const tr of this.tracks) {
      const cur = this.ballTrackId === tr.id;
      if (tr.t !== t || tr.hits < 3 || (!cur && tr.t - tr.pts[0].t < 0.065)) continue;
      const rs = tr.pts.slice(-6); let sp = 0;
      for (let k = 1; k < rs.length; k++) sp += Math.hypot(rs[k].x - rs[k - 1].x, rs[k].y - rs[k - 1].y) / Math.max(1e-3, rs[k].t - rs[k - 1].t);
      const avgSpeed = rs.length > 1 ? sp / (rs.length - 1) : 0;
      if (avgSpeed < (cur ? minSpeed : L * 0.45)) continue;
      const rp = tr.pts.slice(-8), hotFrac = rp.filter(q => q.hot).length / rp.length;
      if (hotFrac > (cur ? 0.5 : 0.34)) continue; // lives in a noisy spot (reflection, clothes)
      // net displacement over recent points must be substantial (rules out jitter)
      const p = tr.pts, a = p[Math.max(0, p.length - 6)], b = p[p.length - 1];
      const disp = Math.hypot(b.x - a.x, b.y - a.y);
      if (disp < L * 0.04) continue;
      const jerk = trackJerk(p, 7);
      const isCur = this.ballTrackId === tr.id;
      if (jerk > (isCur ? 0.9 : 0.4)) continue;
      const score = Math.min(tr.hits, 12) + (isCur ? 6 : 0) - jerk * 8 - hotFrac * 15;
      if (score > bs) { bs = score; ball = tr; }
    }
    if (ball && ball.lastCand && ball.t === t) ball.lastCand.isBall = true;
    if (ball) {
      if (this.ballTrackId !== ball.id) {
        // new ball track: add its earlier points (not yet reported)
        const fresh = ball.pts.filter(p => p.t > this.lastBallT);
        this.ballTrackId = ball.id;
        for (const p of fresh) this.addBallPoint(p);
      } else this.addBallPoint({ t, x: ball.x, y: ball.y });
    }
    this.debug.ball = ball ? { x: ball.x, y: ball.y } : null;
    this.debug.tracks = this.tracks;
    this.updateRally(t);
  };

  // ---------- events ----------
  Engine.prototype.addBallPoint = function (p) {
    const T = this.table;
    const L = T.Lpx;
    // ignore points far outside the play area (to the far left/right beyond players)
    this.lastBallT = p.t;
    const h = this.ballHist;
    h.push(p);
    if (h.length > 600) h.shift();
    if (!this.rally) {
      if (p.t < this.cooldownUntil) return;
      // only start a rally when the ball is above the table area
      if (p.x < T.minX - 0.1 * L || p.x > T.maxX + 0.1 * L) return;
      if (p.y > surfaceY(T, p.x) + 0.03 * L) return;
      this.rally = { lastInTableT: p.t, start: p.t, pts: [], events: [], dir: 0, lastDirChangeIdx: 0, crossings: 0, side: sideOf(T, p.x, p.y), hits: 0, lastSideT: p.t, bounces: [] };
      this.onEvent({ type: 'rallyStart', t: p.t });
    }
    const r = this.rally;
    // dead ball: well below table level -> rally over
    const below = p.y - surfaceY(T, p.x);
    if (below > 0.2 * L || (below > 0.07 * L && p.x > T.minX + 0.05 * L && p.x < T.maxX - 0.05 * L)) { if (!r.dead) { r.dead = true; r.deadT = p.t; } }
    if (r.dead) return; // ignore anything after the ball is dead
    if (p.x > T.minX - 0.03 * L && p.x < T.maxX + 0.03 * L) r.lastInTableT = p.t;
    r.pts.push(p);
    const n = r.pts.length;
    const side = sideOf(T, p.x, p.y);
    if (side !== r.side) {
      // net crossing (only count if ball near/above table height)
      if (p.y < surfaceY(T, p.x) + 0.05 * L) { r.crossings++; r.events.push({ type: 'cross', t: p.t, to: side }); this.onEvent({ type: 'cross', t: p.t, to: side }); }
      r.side = side;
    }
    if (n < 3) return;
    // direction from last 3 points
    const a = r.pts[n - 3], c = r.pts[n - 1];
    const dx = c.x - a.x;
    const m = Math.min(n, 5), a5 = r.pts[n - m];
    const consistent = r.pts.slice(n - m + 1).every((q, i) => Math.sign(q.x - r.pts[n - m + i].x) === Math.sign(dx));
    if (Math.abs(dx) > L * 0.012 && consistent && Math.abs(c.x - a5.x) > L * 0.03) {
      const d = Math.sign(dx);
      if (d !== r.dir) {
        if (r.dir !== 0) {
          // turning point = extreme x (in the old direction) among recent points
          let tp = a;
          for (let j = Math.max(0, n - 8); j < n; j++) if ((r.pts[j].x - tp.x) * r.dir > 0) tp = r.pts[j];
          const nx0 = Math.min(T.netF[0], T.netN[0]) - 0.04 * L, nx1 = Math.max(T.netF[0], T.netN[0]) + 0.04 * L;
          const by = sideOf(T, tp.x, tp.y) < 0 ? 'L' : 'R';
          const lastHit = [...r.events].reverse().find(e => e.type === 'hit');
          // net base at this x (line netN-netF) and net height (15.25 cm of 274 cm table, in px)
          const u = (tp.x - T.netN[0]) / ((T.netF[0] - T.netN[0]) || 1e-6);
          const baseY = T.netN[1] + (T.netF[1] - T.netN[1]) * Math.max(0, Math.min(1, u));
          const hNet = 0.0557 * L;
          if (tp.x > nx0 && tp.x < nx1 && tp.y > baseY - 1.7 * hNet) {
            // reversal right at the net: ball bounced back off the net, not a player's hit
            // a "bounce" just before, inside the net's image span, was really the ball hitting the net
            for (let j = r.events.length - 1; j >= 0; j--) {
              const e = r.events[j];
              if (e.type === 'hit') break;
              if (e.type === 'bounce' && tp.t - e.t < 0.6 && e.x > nx0 && e.x < nx1) { r.events.splice(j, 1); const bi = r.bounces.indexOf(e); if (bi >= 0) r.bounces.splice(bi, 1); }
            }
            r.events.push({ type: 'net', t: tp.t, x: tp.x, y: tp.y });
            this.onEvent({ type: 'netTouch', t: tp.t });
          } else if (!lastHit || lastHit.by !== by) {
            // a player can't hit twice in a row: only accept if ball moves away from hitter
            r.hits++;
            r.events.push({ type: 'hit', t: a.t, by, x: a.x, y: a.y });
            this.onEvent({ type: 'hit', t: a.t, by });
          }
        } else {
          // initial direction: hitter is the player the ball moves away from
          r.events.push({ type: 'hit', t: a.t, by: d > 0 ? 'L' : 'R', initial: true, x: a.x, y: a.y });
        }
        r.dir = d;
      }
    }
    // bounce: local maximum of y (lowest point) with clear down->up change
    const b = r.pts[n - 2];
    if (b.y >= a.y && b.y > c.y) {
      // find the lowest point in a small window
      const lo = Math.max(0, n - 5);
      let k = n - 2; for (let j = lo; j < n; j++) if (r.pts[j].y > r.pts[k].y) k = j;
      const P = r.pts[k];
      const before = r.pts[Math.max(0, k - 3)], after = r.pts[n - 1];
      const down = P.y - before.y, up = P.y - after.y;
      if (down > L * 0.006 && up > L * 0.006 && (!r.lastBounceT || P.t - r.lastBounceT > 0.15)) {
        const [tx, ty] = applyH(T.H, P.x, P.y);
        const nxa = Math.min(T.netF[0], T.netN[0]) - 0.04 * L, nxb = Math.max(T.netF[0], T.netN[0]) + 0.04 * L;
        let netSinceHit = false;
        for (let j = r.events.length - 1; j >= 0; j--) { if (r.events[j].type === 'hit') break; if (r.events[j].type === 'net') { netSinceHit = true; break; } }
        const dribble = netSinceHit && P.x > nxa && P.x < nxb;
        if (!dribble && tx > -0.08 && tx < 2.82 && ty > -0.25 && ty < 1.65) {
          if (Math.abs(tx - 1.37) < 0.1) { // touching the net, not the table
            r.lastBounceT = P.t; r.events.push({ type: 'net', t: P.t, x: P.x, y: P.y }); this.onEvent({ type: 'netTouch', t: P.t });
            return;
          }
          const bside = tx < 1.37 ? 'L' : 'R';
          r.lastBounceT = P.t;
          const ev = { type: 'bounce', t: P.t, side: bside, tx, ty, x: P.x, y: P.y };
          r.events.push(ev); r.bounces.push(ev);
          this.onEvent(ev);
        }
      }
    }
  };

  Engine.prototype.updateRally = function (t) {
    const r = this.rally;
    if (!r) return;
    const gap = t - this.lastBallT;
    if (gap > this.endGap() || (r.dead && t - r.deadT > 0.3) || t - r.lastInTableT > 1.15 || t - r.start > 60) this.endRally(t);
  };
  Engine.prototype.endGap = function () { return 1.1; };

  // describe each shot: speed (m/s, approx), apex height above the table (m), type
  Engine.prototype.describeShots = function (r, shotList) {
    const T = this.table, mpp = 2.74 / T.Lpx, out = [];
    const hits = r.events.filter(e => e.type === 'hit');
    shotList.forEach((sh, i) => {
      const next = hits.find(h => h.t > sh.t + 0.05);
      const tEnd = next ? next.t : sh.t + 1.6;
      const seg = r.pts.filter(p => p.t >= sh.t && p.t <= tEnd);
      if (seg.length < 3) { out.push({ by: sh.by, t: sh.t, type: i === 0 ? 'serve' : 'normal', speed: null, apex: null }); return; }
      const sp = [];
      for (let k = 1; k < seg.length; k++) {
        const dt = seg[k].t - seg[k - 1].t; if (dt <= 0 || dt > 0.1) continue;
        if (seg[k].t - sh.t > 0.45) break;
        sp.push(Math.hypot(seg[k].x - seg[k - 1].x, seg[k].y - seg[k - 1].y) / dt * mpp);
      }
      sp.sort((a, b) => a - b);
      const speed = sp.length ? sp[Math.min(sp.length - 1, Math.floor(sp.length * 0.75))] : null;
      let apex = 0; for (const p of seg) apex = Math.max(apex, (surfaceY(T, p.x) - p.y) * mpp);
      const early = seg.filter(p => p.t - sh.t < 0.2);
      const desc = early.length >= 2 && early[early.length - 1].y - early[0].y > 0.04 * T.Lpx; // going down steeply
      const startH = (surfaceY(T, seg[0].x) - seg[0].y) * mpp;
      let type = i === 0 ? 'serve' : 'normal';
      if (i > 0 && speed && speed > 8.5 && desc && startH > 0.3) type = 'smash';
      else if (i > 0 && apex > 0.85 && (!speed || speed < 8.5)) type = 'lob';
      out.push({ by: sh.by, t: sh.t, type, speed: speed && +speed.toFixed(1), apex: +apex.toFixed(2) });
    });
    return out;
  };

  Engine.prototype.endRally = function (t) {
    const r = this.rally; this.rally = null;
    this.cooldownUntil = t + 0.8;
    const dur = this.lastBallT - r.start;
    const bounces = r.events.filter(e => e.type === 'bounce');
    // validity: real rally needs the ball to cross the net or bounce on table
    const realHits = r.events.filter(e => e.type === 'hit' && !e.initial).length;
    // "shots" = hits after which the ball actually crossed the net
    const shotList = [];
    for (let i = 0; i < r.events.length; i++) {
      if (r.events[i].type !== 'hit') continue;
      for (let j = i + 1; j < r.events.length && r.events[j].type !== 'hit'; j++) if (r.events[j].type === 'cross') { shotList.push(r.events[i]); break; }
    }
    // pass / let: a single shot that lands straight on the other side (no own-side bounce) and nobody plays it back
    let pass = false;
    if (shotList.length === 1) {
      const sh = shotList[0], fb = bounces.find(b => b.t > sh.t);
      const ownBefore = bounces.some(b => b.t > sh.t && fb && b.t < fb.t && b.side === sh.by);
      const later = r.events.some(e => e.type === 'hit' && e.t > sh.t + 0.05 && e.by !== sh.by && r.events.some(c => c.type === 'cross' && c.t > e.t));
      if (fb && fb.side !== sh.by && !ownBefore && !later) pass = true;
    }
    // ball flew into the net and vanished there (no crossing): a fault by the hitter
    let intoNet = false;
    const T = this.table;
    if (!r.crossings && r.pts.length >= 2) {
      const lp = r.pts[r.pts.length - 1], pp = r.pts[Math.max(0, r.pts.length - 4)];
      const u = (lp.x - T.netN[0]) / ((T.netF[0] - T.netN[0]) || 1e-6);
      const baseY = T.netN[1] + (T.netF[1] - T.netN[1]) * Math.max(0, Math.min(1, u));
      const nxa = Math.min(T.netF[0], T.netN[0]) - 0.04 * T.Lpx, nxb = Math.max(T.netF[0], T.netN[0]) + 0.04 * T.Lpx;
      const towardNet = Math.abs(lp.x - T.netC[0]) < Math.abs(pp.x - T.netC[0]);
      if (lp.x > nxa && lp.x < nxb && lp.y > baseY - 2 * 0.0557 * T.Lpx && lp.y < baseY + 0.03 * T.Lpx && towardNet) intoNet = true;
    }
    if ((bounces.length === 0 && realHits === 0 && r.crossings === 0 && !intoNet && !r.events.some(e => e.type === 'net')) || dur < 0.2 || pass) {
      this.onEvent({ type: 'rallyDiscard', t, reason: pass ? 'pass' : 'noise', dur });
      return;
    }
    // find the last hit event
    let lastHitIdx = -1;
    for (let i = r.events.length - 1; i >= 0; i--) if (r.events[i].type === 'hit') { lastHitIdx = i; break; }
    const hitter = lastHitIdx >= 0 ? r.events[lastHitIdx].by : (r.dir > 0 ? 'L' : 'R');
    const receiver = hitter === 'L' ? 'R' : 'L';
    const after = r.events.slice(lastHitIdx + 1).filter(e => e.type === 'bounce');
    const onRecv = after.filter(e => e.side === receiver).length;
    const onOwn = after.filter(e => e.side === hitter).length;
    const isServe = shotList.length <= 1;
    let winner, reason;
    if (onRecv >= 1 && (!isServe || true)) {
      winner = hitter; reason = onRecv >= 2 ? 'double' : 'unreturned';
    } else {
      const netAfter = r.events.slice(lastHitIdx + 1).some(e => e.type === 'net');
      winner = receiver; reason = isServe ? 'serve' : (netAfter || onOwn > 0) ? 'net' : 'miss';
    }
    const shots = r.events.filter(e => e.type === 'hit').length;
    let shotInfo = []; try { shotInfo = this.describeShots(r, shotList); } catch (e) {}
    this.onEvent({ type: 'point', shotInfo, t, winner, reason, shots, duration: dur, bounces: bounces.length, crossings: r.crossings, start: r.start });
  };

  const api = { _outlineScore: outlineScore, _lineResponse: lineResponse, autoCorners, sigDistance, refineCorners, colorMask, Engine, detectTable, homography, applyH, sideOf, surfaceY, tableFromCorners };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PPEngine = api;
})(typeof window !== 'undefined' ? window : globalThis);
