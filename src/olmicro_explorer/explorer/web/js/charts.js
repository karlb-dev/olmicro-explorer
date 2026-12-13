/* SVG charts. Each returns html`` markup with a viewBox, so it scales to its card. Points
   carry data-tip for hover and data-click when an action is given. Colors come from the
   caller (OLX.color for policies, OLX.MEANING for better/worse). */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, esc } = OLX;
  const chart = {};

  /** Nice tick values covering [a, b]. */
  chart.ticks = function (a, b, n = 5) {
    if (!isFinite(a) || !isFinite(b)) return [];
    if (a === b) return [a];
    const span = b - a;
    const step0 = span / Math.max(1, n);
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const err = step0 / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let t = Math.ceil(a / step - 1e-9) * step; t <= b + step * 1e-9; t += step) out.push(Math.abs(t) < step * 1e-9 ? 0 : +t.toPrecision(12));
    return out;
  };
  chart.extent = function (values, { zero = false, pad = 0.05 } = {}) {
    let lo = Infinity, hi = -Infinity;
    for (const v of values) if (fmt.isNum(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (!isFinite(lo)) return [0, 1];
    if (zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    if (lo === hi) { const d = Math.abs(lo) * 0.1 || 1; lo -= d; hi += d; }
    const p = (hi - lo) * pad;
    return [lo - p, hi + p];
  };
  const scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
  chart.scale = scale;
  const n2 = (v) => (Math.round(v * 100) / 100).toString();
  const tipAttr = (t) => (t ? raw(` data-tip="${esc(t)}"`) : '');
  const clickAttr = (a, k) => (a ? raw(` data-click="${esc(a)}:${esc(k)}"`) : '');

  function axes(W, H, m, xs, ys, x, y, xf, yf, opts) {
    const xt = opts.xTicks || chart.ticks(x[0], x[1], opts.xCount || 5);
    const yt = opts.yTicks || chart.ticks(y[0], y[1], opts.yCount || 4);
    return html`
      <g class="grid">${yt.map((t) => html`<line x1="${m.l}" x2="${W - m.r}" y1="${n2(ys(t))}" y2="${n2(ys(t))}"></line>`)}</g>
      ${y[0] < 0 && y[1] > 0 ? html`<line class="zero" x1="${m.l}" x2="${W - m.r}" y1="${n2(ys(0))}" y2="${n2(ys(0))}"></line>` : ''}
      ${yt.map((t) => html`<text x="${m.l - 6}" y="${n2(ys(t) + 3.5)}" text-anchor="end">${yf(t)}</text>`)}
      ${xt.map((t) => html`<text x="${n2(xs(t))}" y="${H - m.b + 15}" text-anchor="middle">${xf(t)}</text>`)}
      ${opts.xLabel ? html`<text class="lbl" x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">${opts.xLabel}</text>` : ''}
      ${opts.yLabel ? html`<text class="lbl" x="${m.l}" y="${m.t - 8}" text-anchor="start">${opts.yLabel}</text>` : ''}`;
  }

  /**
   * Line chart.
   * series: [{key, label, color, dashed?, points: [[x, y], ...], band?: [[x, lo, hi], ...], width?, dots?}]
   * opts: {w=640, h=220, x: [min, max]?, y: [min, max]?, zero, xLabel, yLabel, xFmt, yFmt,
   *        marks: [{x, label}], tip(series, point) -> text, action (click on a point: action:key|x)}
   */
  chart.line = function (series, opts = {}) {
    const W = opts.w || 640, H = opts.h || 220;
    const m = { l: opts.ml || 44, r: opts.mr || 12, t: opts.mt || 22, b: opts.xLabel ? 34 : 22 };
    const allX = [], allY = [];
    for (const s of series) {
      for (const p of s.points || []) { allX.push(p[0]); allY.push(p[1]); }
      for (const p of s.band || []) { allY.push(p[1], p[2]); }
    }
    const x = opts.x || chart.extent(allX, { pad: 0 });
    const y = opts.y || chart.extent(allY, { zero: !!opts.zero, pad: 0.08 });
    const xs = scale(x[0], x[1], m.l, W - m.r), ys = scale(y[0], y[1], H - m.b, m.t);
    const xf = opts.xFmt || ((v) => fmt.num(v)), yf = opts.yFmt || ((v) => fmt.num(v));
    const path = (pts) => pts.filter((p) => fmt.isNum(p[1])).map((p, i) => (i ? 'L' : 'M') + n2(xs(p[0])) + ',' + n2(ys(p[1]))).join('');
    const band = (pts) => {
      const ok = pts.filter((p) => fmt.isNum(p[1]) && fmt.isNum(p[2]));
      if (!ok.length) return '';
      return 'M' + ok.map((p) => n2(xs(p[0])) + ',' + n2(ys(p[2]))).join('L') + 'L' + ok.slice().reverse().map((p) => n2(xs(p[0])) + ',' + n2(ys(p[1]))).join('L') + 'Z';
    };
    const tip = opts.tip || ((s, p) => `${s.label}: ${yf(p[1])} at ${xf(p[0])}`);
    return html`<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${opts.label || 'Line chart'}" style="max-width:${opts.maxW || W * 1.6}px">
      ${axes(W, H, m, xs, ys, x, y, xf, yf, opts)}
      ${(opts.marks || []).map((mk) => html`<line x1="${n2(xs(mk.x))}" x2="${n2(xs(mk.x))}" y1="${m.t}" y2="${H - m.b}" stroke="${mk.color || '#3b4560'}" stroke-dasharray="3 3"></line>${mk.label ? html`<text x="${n2(xs(mk.x) + 4)}" y="${m.t + 10}">${mk.label}</text>` : ''}`)}
      ${series.map((s) => (s.band ? html`<path d="${band(s.band)}" fill="${s.color}" opacity="${s.bandOpacity || 0.16}"></path>` : ''))}
      ${series.map((s) => html`<path d="${path(s.points || [])}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${s.dashed ? raw('stroke-dasharray="5 3"') : ''} stroke-linejoin="round" stroke-linecap="round"></path>`)}
      ${series.map((s) => (s.points || []).filter((p) => fmt.isNum(p[1])).map((p) => html`<circle cx="${n2(xs(p[0]))}" cy="${n2(ys(p[1]))}" r="${s.dots ? 3.5 : 6}" fill="${s.dots ? (s.dashed ? 'var(--surface)' : s.color) : 'transparent'}" stroke="${s.dots ? s.color : 'none'}" stroke-width="${s.dots ? 1.6 : 0}"${tipAttr(tip(s, p))}${clickAttr(opts.action, s.key + '|' + p[0])}></circle>`))}
    </svg>`;
  };

  /**
   * Scatter. points: [{key, x, y, color, ring?, r?, label?, tip?}]
   * opts: {w, h, x, y, xLabel, yLabel, xFmt, yFmt, action, diag (y = x line), zeroX, zeroY, labels: bool, selected}
   */
  chart.scatter = function (points, opts = {}) {
    const W = opts.w || 560, H = opts.h || 320;
    const m = { l: opts.ml || 48, r: 16, t: 24, b: opts.xLabel ? 36 : 22 };
    const x = opts.x || chart.extent(points.map((p) => p.x), { pad: 0.1, zero: !!opts.zeroX });
    const y = opts.y || chart.extent(points.map((p) => p.y), { pad: 0.1, zero: !!opts.zeroY });
    const xs = scale(x[0], x[1], m.l, W - m.r), ys = scale(y[0], y[1], H - m.b, m.t);
    const xf = opts.xFmt || ((v) => fmt.num(v)), yf = opts.yFmt || ((v) => fmt.num(v));
    return html`<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${opts.label || 'Scatter plot'}" style="max-width:${opts.maxW || W * 1.6}px">
      ${axes(W, H, m, xs, ys, x, y, xf, yf, opts)}
      ${x[0] < 0 && x[1] > 0 ? html`<line class="zero" x1="${n2(xs(0))}" x2="${n2(xs(0))}" y1="${m.t}" y2="${H - m.b}"></line>` : ''}
      ${opts.diag ? html`<line x1="${n2(xs(Math.max(x[0], y[0])))}" y1="${n2(ys(Math.max(x[0], y[0])))}" x2="${n2(xs(Math.min(x[1], y[1])))}" y2="${n2(ys(Math.min(x[1], y[1])))}" stroke="#3b4560" stroke-dasharray="4 4"></line>` : ''}
      ${points.filter((p) => fmt.isNum(p.x) && fmt.isNum(p.y)).map((p) => {
        const sel = opts.selected !== undefined && String(opts.selected) === String(p.key);
        const r = p.r || 6;
        return html`<g${clickAttr(opts.action, p.key)}${tipAttr(p.tip || `${p.label || p.key}: ${xf(p.x)}, ${yf(p.y)}`)}>
          ${sel ? html`<circle cx="${n2(xs(p.x))}" cy="${n2(ys(p.y))}" r="${r + 4}" fill="none" stroke="var(--select)" stroke-width="2"></circle>` : ''}
          <circle cx="${n2(xs(p.x))}" cy="${n2(ys(p.y))}" r="${r}" fill="${p.ring ? 'var(--surface)' : p.color}" stroke="${p.color}" stroke-width="${p.ring ? 2.5 : 1}"></circle>
          ${opts.labels && p.label ? html`<text x="${n2(xs(p.x) + r + 4)}" y="${n2(ys(p.y) + 4)}" style="fill:var(--ink2)">${p.label}</text>` : ''}
        </g>`;
      })}
    </svg>`;
  };

  /**
   * Heatmap as an SVG grid. rows/cols: [{key, label}]; value(r, c) -> number|null;
   * color(v) -> css; text(v) -> label inside (optional); tip(r, c, v); action -> "action:rowKey|colKey"
   * opts: {cw=34, ch=22, labelW=120, colLabelH=28, selected: 'row|col', rotate}
   */
  chart.heatmap = function (rows, cols, value, opts = {}) {
    const cw = opts.cw || 34, ch = opts.ch || 22, lw = opts.labelW || 120, th = opts.colLabelH || 28;
    const W = lw + cols.length * cw + 4, H = th + rows.length * ch + 2;
    const color = opts.color || ((v) => OLX.seq(v));
    return html`<svg class="chart" viewBox="0 0 ${W} ${H}" width="${opts.fit ? '100%' : W}" role="img" aria-label="${opts.label || 'Heatmap'}" style="max-width:${W * 1.5}px">
      ${cols.map((c, j) => (opts.colEvery && j % opts.colEvery ? '' : html`<text x="${lw + j * cw + cw / 2}" y="${th - 8}" text-anchor="middle">${c.label}</text>`))}
      ${rows.map((r, i) => html`<text class="lbl" x="${lw - 8}" y="${th + i * ch + ch / 2 + 4}" text-anchor="end" style="${r.color ? `fill:${r.color}` : ''}">${r.label}</text>`)}
      ${rows.map((r, i) => cols.map((c, j) => {
        const v = value(r, c);
        const sel = opts.selected === r.key + '|' + c.key;
        return html`<g${clickAttr(opts.action, r.key + '|' + c.key)}${tipAttr(opts.tip ? opts.tip(r, c, v) : fmt.num(v))}>
          <rect x="${lw + j * cw + 1}" y="${th + i * ch + 1}" width="${cw - 2}" height="${ch - 2}" rx="3" fill="${fmt.isNum(v) ? color(v) : '#1a2031'}" stroke="${sel ? 'var(--select)' : 'none'}" stroke-width="2"></rect>
          ${opts.text && fmt.isNum(v) ? html`<text x="${lw + j * cw + cw / 2}" y="${th + i * ch + ch / 2 + 4}" text-anchor="middle" style="fill:var(--ink);font-size:${opts.fontSize || 11}px">${opts.text(v)}</text>` : ''}
        </g>`;
      }))}
    </svg>`;
  };

  /**
   * Strip plot: one horizontal strip per group with jittered points and a mean tick.
   * groups: [{key, label, color?, points: [{key, v, color?, ring?, tip?}]}]; opts: {w, rowH, x: [a, b], xFmt, action, selected}
   */
  chart.strip = function (groups, opts = {}) {
    const W = opts.w || 640, rh = opts.rowH || 30, lw = opts.labelW || 110;
    const H = groups.length * rh + 26;
    const vals = [];
    groups.forEach((g) => g.points.forEach((p) => vals.push(p.v)));
    const x = opts.x || chart.extent(vals, { pad: 0.03 });
    const xs = scale(x[0], x[1], lw, W - 10);
    const xf = opts.xFmt || ((v) => fmt.num(v));
    const ticks = chart.ticks(x[0], x[1], 5);
    return html`<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${opts.label || 'Strip plot'}" style="max-width:${W * 1.6}px">
      <g class="grid">${ticks.map((t) => html`<line x1="${n2(xs(t))}" x2="${n2(xs(t))}" y1="4" y2="${H - 22}"></line>`)}</g>
      ${ticks.map((t) => html`<text x="${n2(xs(t))}" y="${H - 6}" text-anchor="middle">${xf(t)}</text>`)}
      ${groups.map((g, i) => {
        const cy = 4 + i * rh + rh / 2;
        const mean = OLX.util.mean(g.points.map((p) => p.v));
        return html`<text class="lbl" x="${lw - 8}" y="${cy + 4}" text-anchor="end">${g.label}</text>
          ${g.points.map((p, k) => {
            const jitter = ((k * 37) % 11) / 10 - 0.5;
            const sel = opts.selected !== undefined && String(opts.selected) === String(p.key);
            return html`<circle cx="${n2(xs(p.v))}" cy="${n2(cy + jitter * rh * 0.55)}" r="${sel ? 5 : 3.2}" fill="${p.ring ? 'var(--surface)' : p.color || g.color || 'var(--ink2)'}" stroke="${sel ? 'var(--select)' : p.color || g.color || 'var(--ink2)'}" stroke-width="${sel ? 2.5 : 1.2}" fill-opacity="${p.ring ? 1 : 0.8}"${tipAttr(p.tip)}${clickAttr(opts.action, p.key)}></circle>`;
          })}
          ${fmt.isNum(mean) ? html`<line x1="${n2(xs(mean))}" x2="${n2(xs(mean))}" y1="${cy - rh * 0.42}" y2="${cy + rh * 0.42}" stroke="var(--ink)" stroke-width="2"${tipAttr('Mean ' + xf(mean))}></line>` : ''}`;
      })}
    </svg>`;
  };

  /** Tiny line for tables: points [[x, y]] */
  chart.spark = function (points, { w = 90, h = 22, color = 'var(--select)' } = {}) {
    const pts = (points || []).filter((p) => fmt.isNum(p[1]));
    if (pts.length < 2) return html`<span class="faint">—</span>`;
    const x = chart.extent(pts.map((p) => p[0]), { pad: 0 }), y = chart.extent(pts.map((p) => p[1]), { pad: 0.1 });
    const xs = scale(x[0], x[1], 1, w - 1), ys = scale(y[0], y[1], h - 2, 2);
    const d = pts.map((p, i) => (i ? 'L' : 'M') + n2(xs(p[0])) + ',' + n2(ys(p[1]))).join('');
    return html`<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><path d="${d}" fill="none" stroke="${color}" stroke-width="1.5"></path></svg>`;
  };

  /**
   * Horizontal bars with labels and values (HTML grid). rows: [{key, label, value, color?, tip?, on?}]
   * opts: {min, max, fmt, action, labelW}
   */
  chart.bars = function (rows, opts = {}) {
    const vals = rows.map((r) => r.value).filter(fmt.isNum);
    const min = opts.min !== undefined ? opts.min : Math.min(0, ...vals);
    const max = opts.max !== undefined ? opts.max : Math.max(...vals, min + 1e-9);
    const f = opts.fmt || ((v) => fmt.num(v));
    const pos = (v) => ((v - min) / (max - min || 1)) * 100;
    return html`<div style="display:grid;grid-template-columns:${opts.labelW || 110}px minmax(80px,1fr) 64px;gap:7px 10px;align-items:center;font-size:12.5px">
      ${rows.map((r) => {
        const left = Math.min(pos(0 < min ? min : 0), pos(r.value)), width = Math.abs(pos(r.value) - pos(0 < min ? min : 0));
        return html`<span class="nowrap" style="color:${r.on ? 'var(--select-ink)' : 'var(--ink2)'};overflow:hidden;text-overflow:ellipsis">${r.label}</span>
          <span class="bar-track" style="height:12px"${tipAttr(r.tip)}${clickAttr(opts.action, r.key)}><i style="left:${fmt.isNum(r.value) ? left.toFixed(2) : 0}%;width:${fmt.isNum(r.value) ? Math.max(0.5, width).toFixed(2) : 0}%;background:${r.color || 'var(--select)'}"></i></span>
          <span class="num">${f(r.value)}</span>`;
      })}
    </div>`;
  };

  OLX.chart = chart;
})();
