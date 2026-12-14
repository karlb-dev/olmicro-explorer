/* Shared UI kit. Every function returns html`` markup; none touches the DOM. Interaction is
   declared with data-click / data-change / data-input attributes naming a screen action
   (see app.js), so components stay pure and re-render cheaply.

   Conventions (from the design system):
   - A card's title is the question its chart answers; a note under it says what to read
     and what not to over-read.
   - Sentence case, no all-caps. A sign on every change; percent for levels, points for
     differences; estimates as "+7.4 pp [+3.7, +11.0]".
   - Lavender only for selection, focus and the compared pair. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt } = OLX;
  const csvTables = new Map();

  const ICONS = {
    search: '<circle cx="6" cy="6" r="4.5"/><path d="M9.5 9.5L13 13"/>',
    chevron: '<path d="M3 5l4 4 4-4"/>',
    prev: '<path d="M9 3L5 7l4 4"/>',
    next: '<path d="M5 3l4 4-4 4"/>',
    up: '<path d="M3 9l4-4 4 4"/>',
    down: '<path d="M3 5l4 4 4-4"/>',
    close: '<path d="M3 3l8 8M11 3l-8 8"/>',
    check: '<path d="M2.5 7.5L5.5 10.5 11.5 3.5"/>',
    x: '<path d="M3.5 3.5l7 7M10.5 3.5l-7 7"/>',
    dash: '<path d="M3 7h8"/>',
    download: '<path d="M7 2v7M4 6.5L7 9.5 10 6.5M2.5 12h9"/>',
    external: '<path d="M8 2.5h3.5V6M11.5 2.5L6.5 7.5M10 8.5v3H2.5V4h3"/>',
    star: '<path d="M7 1.8l1.6 3.3 3.6.5-2.6 2.5.6 3.6L7 10l-3.2 1.7.6-3.6L1.8 5.6l3.6-.5z"/>',
    menu: '<path d="M2 4h10M2 7h10M2 10h10"/>',
    refresh: '<path d="M11.5 6A4.5 4.5 0 1 0 10 10.2M11.5 2.5V6H8"/>',
    keyboard: '<rect x="1.5" y="3.5" width="11" height="7" rx="1.2"/><path d="M4 6h.01M6 6h.01M8 6h.01M10 6h.01M4.5 8.5h5"/>',
    command: '<path d="M5 5h4v4H5zM5 5V3.5A1.5 1.5 0 1 0 3.5 5H5zM9 5V3.5A1.5 1.5 0 1 1 10.5 5H9zM5 9v1.5A1.5 1.5 0 1 1 3.5 9H5zM9 9v1.5A1.5 1.5 0 1 0 10.5 9H9z"/>',
    folder: '<path d="M1.5 3.5h4l1.2 1.5h5.8v6.5h-11z"/>',
    save: '<path d="M2.5 2.5h7l2 2v7h-9zM4.5 2.5v3h4v-3M4.5 11.5v-3h5v3"/>',
  };

  const ui = {};

  ui.icon = (name, size = 14, extra = '') =>
    raw(`<svg width="${size}" height="${size}" viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" ${extra}>${ICONS[name] || ''}</svg>`);

  // ------------------------------------------------------------ layout
  /** Page header: {title, lead, crumbs?: [html], facts?: [{label, value}], actions?} */
  ui.head = ({ title, lead, crumbs, facts, actions }) => html`
    <section class="head">
      <div class="head-text">
        ${crumbs && crumbs.length ? html`<div class="crumbs">${OLX.join(crumbs, html`<span aria-hidden="true">/</span>`)}</div>` : ''}
        <h1>${title}</h1>
        ${lead ? html`<p class="lead">${lead}</p>` : ''}
      </div>
      ${facts && facts.length ? html`<dl class="facts">${facts.map((f) => html`<div><dt>${f.label}</dt><dd>${f.value}</dd></div>`)}</dl>` : ''}
      ${actions ? html`<div class="card-actions">${actions}</div>` : ''}
    </section>`;

  /** Card: {title, sub, actions, body, note, id, cls, key} */
  ui.card = ({ title, sub, actions, body, note, id, cls, key, style }) => html`
    <section class="card ${cls || ''}" ${id ? raw(`id="${OLX.esc(id)}"`) : ''} ${key ? raw(`data-key="${OLX.esc(key)}"`) : ''} ${style ? raw(`style="${OLX.esc(style)}"`) : ''}>
      ${title || actions ? html`<div class="card-head"><div>${title ? html`<h2>${title}</h2>` : ''}${sub ? html`<p class="sub">${sub}</p>` : ''}</div>${actions ? html`<div class="card-actions">${actions}</div>` : ''}</div>` : ''}
      ${body}
      ${note ? html`<p class="note">${note}</p>` : ''}
    </section>`;

  ui.note = (text) => html`<p class="note">${text}</p>`;
  ui.empty = (title, text) => html`<div class="empty"><b>${title}</b>${text ? html`<span>${text}</span>` : ''}</div>`;
  ui.loading = (text = 'Loading…') => html`<div class="loading">${text}</div>`;
  ui.error = (title, detail) => html`<div class="errbox"><b>${title}</b>${detail ? html`<pre>${detail}</pre>` : ''}</div>`;
  ui.warn = (text) => html`<div class="warnbox">${text}</div>`;

  // ------------------------------------------------------------ controls
  /** Segmented control. options: [{id, label, tip?}] or [id]; clicking dispatches action:id */
  ui.seg = (action, options, value, { label, small, labelOf } = {}) => html`
    <div class="seg ${small ? 'sm' : ''}" role="group" ${label ? raw(`aria-label="${OLX.esc(label)}"`) : ''}>
      ${options.map((o) => {
        const id = typeof o === 'object' ? o.id : o;
        const text = typeof o === 'object' ? o.label : labelOf ? labelOf(o) : o;
        return html`<button type="button" data-click="${action}:${id}" aria-pressed="${String(String(id) === String(value))}" ${o.tip ? raw(`data-tip="${OLX.esc(o.tip)}"`) : ''}>${text}</button>`;
      })}
    </div>`;

  /** Pill toggles (multi or single). options: [{id, label, on, color?, ring?}] */
  ui.pills = (action, options, { label } = {}) => html`
    <div class="pills" role="group" ${label ? raw(`aria-label="${OLX.esc(label)}"`) : ''}>
      ${options.map((o) => html`<button type="button" class="pill" data-click="${action}:${o.id}" aria-pressed="${String(!!o.on)}">${o.color ? ui.dot(o.color, o.ring) : ''}${o.label}</button>`)}
    </div>`;

  /** Select. options: [{id, label}] or [id]; change dispatches action with the value. */
  ui.select = (action, options, value, { label, small, id, labelOf, cls } = {}) => {
    const sid = id || OLX.util.uid('sel');
    return html`<span class="field">${label ? html`<span><label for="${sid}">${label}</label></span>` : ''}<select id="${sid}" class="ctl ${small ? 'sm' : ''} ${cls || ''}" data-change="${action}" data-value="${value === undefined || value === null ? '' : String(value)}">
      ${options.map((o) => {
        const v = typeof o === 'object' ? o.id : o;
        const t = typeof o === 'object' ? o.label : labelOf ? labelOf(o) : o;
        return html`<option value="${v}" ${String(v) === String(value) ? raw('selected') : ''}>${t}</option>`;
      })}
    </select></span>`;
  };

  /** Tabs: [{id, label, count?}] */
  ui.tabs = (action, tabs, value, { label } = {}) => html`
    <div class="tabs" role="tablist" ${label ? raw(`aria-label="${OLX.esc(label)}"`) : ''}>
      ${tabs.map((t) => html`<button type="button" role="tab" data-click="${action}:${t.id}" aria-selected="${String(t.id === value)}">${t.label}${t.count !== undefined && t.count !== null ? html`<span class="count">${t.count}</span>` : ''}</button>`)}
    </div>`;

  ui.button = (action, label, { primary, ghost, small, icon, tip, disabled, arg } = {}) => html`
    <button type="button" class="btn ${primary ? 'primary' : ''} ${ghost ? 'ghost' : ''} ${small ? 'sm' : ''}" data-click="${action}" ${arg !== undefined ? raw(`data-arg='${OLX.esc(JSON.stringify(arg))}'`) : ''} ${tip ? raw(`data-tip="${OLX.esc(tip)}"`) : ''} ${disabled ? raw('disabled') : ''}>${icon ? ui.icon(icon) : ''}${label}</button>`;

  ui.iconButton = (action, icon, label, { pressed, tip } = {}) => html`
    <button type="button" class="icon-btn" data-click="${action}" aria-label="${label}" ${pressed !== undefined ? raw(`aria-pressed="${pressed}"`) : ''} data-tip="${tip || label}">${ui.icon(icon)}</button>`;

  ui.search = (action, value, placeholder, { id } = {}) => html`
    <div class="search"><label class="sr" for="${id || 'q'}">${placeholder}</label>${ui.icon('search', 14, 'style="color:var(--ink3)"')}<input id="${id || 'q'}" type="search" value="${value || ''}" placeholder="${placeholder}" data-input="${action}" autocomplete="off"></div>`;

  ui.kbd = (k) => html`<kbd>${k}</kbd>`;

  // ------------------------------------------------------------ chips and marks
  const cls = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, '-');
  ui.chip = (text, kind, { outline, tip } = {}) => html`<span class="chip ${cls(kind)} ${outline ? 'outline' : ''}" ${tip ? raw(`data-tip="${OLX.esc(tip)}"`) : ''}>${text}</span>`;
  ui.verdict = (v) => ui.chip(v, v);
  ui.tier = (t) => ui.chip(t, 'tier', { outline: true });
  ui.recheck = (status, data) => {
    const map = {
      match: ['check', 'Rechecked', 'var(--better)'],
      mismatch: ['x', 'Recheck disagrees', 'var(--worse)'],
      error: ['x', 'Recheck failed', 'var(--worse)'],
      missing: ['dash', 'Module not built', 'var(--ink3)'],
      unchecked: ['dash', 'Stated only', 'var(--ink3)'],
    };
    const [ic, text, color] = map[status] || map.unchecked;
    return html`<span class="nowrap" style="display:inline-flex;gap:4px;align-items:center;font-size:12px;color:${color}" ${data ? raw(`data-tip="${OLX.esc(data)}"`) : ''}>${ui.icon(ic, 12)}${text}</span>`;
  };

  /** A policy marker: filled for human feedback and checkpoints, ring for AI feedback. */
  ui.dot = (color, ring, size = 10) => html`<span class="dot" style="width:${size}px;height:${size}px;${ring ? `border:2px solid ${color};background:transparent` : `background:${color}`}"></span>`;
  ui.policyDot = (id, size) => ui.dot(OLX.color(id), OLX.isAI(id), size);
  ui.policy = (id, { label } = {}) => html`<span class="nowrap" style="display:inline-flex;gap:7px;align-items:center">${ui.policyDot(id)}${label || OLX.label(id)}</span>`;
  ui.line = (color, dashed, w = 22) => raw(`<svg width="${w}" height="6" aria-hidden="true"><line x1="0" x2="${w}" y1="3" y2="3" stroke="${color}" stroke-width="2.5" ${dashed ? 'stroke-dasharray="5 3"' : ''}/></svg>`);

  /** Legend: [{label, color, ring?, line?, dashed?, square?}] */
  ui.legend = (items) => html`<div class="legend">${items.map((it) => html`<span>${it.line ? ui.line(it.color, it.dashed) : it.square ? html`<i class="swatch" style="background:${it.color}"></i>` : ui.dot(it.color, it.ring)}${it.label}</span>`)}</div>`;

  ui.stat = ({ label, value, sub, tone, tip }) => html`<div class="stat ${tone || ''}" ${tip ? raw(`data-tip="${OLX.esc(tip)}"`) : ''}><span class="k">${label}</span><span class="v">${value}</span>${sub ? html`<span class="s">${sub}</span>` : ''}</div>`;
  ui.stats = (items) => html`<div class="stats">${items.map(ui.stat)}</div>`;

  // ------------------------------------------------------------ estimates
  /** Domain for whiskers: include zero and every interval; pad 8%. */
  ui.domain = (ests, { zero = true, pad = 0.08 } = {}) => {
    let lo = Infinity, hi = -Infinity;
    for (const e of ests) {
      if (!e) continue;
      for (const v of e) if (fmt.isNum(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    }
    if (zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    if (!isFinite(lo)) return [0, 1];
    if (lo === hi) { lo -= 1; hi += 1; }
    const p = (hi - lo) * pad;
    return [lo - p, hi + p];
  };

  /** One whisker: est [m, lo?, hi?] on domain [a, b]. ring = robustness check / AI feedback. */
  ui.whisker = (est, [a, b], { color, ring, zero = true } = {}) => {
    if (!est || !fmt.isNum(est[0])) return html`<span class="wk"><i class="base"></i></span>`;
    const p = (v) => (((v - a) / (b - a)) * 100).toFixed(2);
    const has = est.length >= 3 && fmt.isNum(est[1]) && fmt.isNum(est[2]);
    return html`<span class="wk"><i class="base"></i>${zero && a < 0 && b > 0 ? html`<i class="zero" style="left:${p(0)}%"></i>` : ''}${has ? html`<i class="ci" style="left:${p(est[1])}%;width:${Math.max(0.4, p(est[2]) - p(est[1]))}%"></i>` : ''}<i class="pt ${ring ? 'ring' : ''}" style="left:${p(est[0])}%;${color ? (ring ? `border-color:${color}` : `background:${color}`) : ''}"></i></span>`;
  };

  // Axis labels for values already in display units (points for pp, percent for pct).
  function tickText(unit, t) {
    const d = Math.abs(t) < 10 && t % 1 ? 1 : 0;
    if (unit === 'pp') return fmt.signed(t, d);
    if (unit === 'pct') return fmt.fixed(t, d);
    if (unit === 'auc' || unit === 'cos') return fmt.fixed(t, 2);
    return fmt.num(t);
  }

  /**
   * Forest plot. rows: [{key, label (html ok), est: [m, lo, hi] in display units, color?, ring?,
   * on?, tip?}]. opts: {unit ('pp', 'pct', 'auc', ...), action (row click), domain, axis}
   */
  ui.forest = (rows, { unit = 'pp', action, domain, axis = true, labelWidth } = {}) => {
    const dom = domain || ui.domain(rows.map((r) => r.est));
    const [a, b] = dom;
    const ticks = OLX.chart ? OLX.chart.ticks(a, b, 4) : [a, b];
    return html`<div class="forest" style="${labelWidth ? `grid-template-columns:${labelWidth}px minmax(140px,1fr) auto` : ''}">
      ${rows.map((r) => {
        const inner = html`<span class="lab" ${r.tip ? raw(`data-tip="${OLX.esc(r.tip)}"`) : ''}>${r.label}</span>${ui.whisker(r.est, dom, { color: r.color, ring: r.ring })}<span class="val">${fmt.est(r.est, unit)}</span>`;
        return action
          ? html`<button type="button" class="row-btn ${r.on ? 'on' : ''}" data-click="${action}:${r.key}" data-key="${r.key}">${inner}</button>`
          : html`<div style="display:contents" class="${r.on ? 'on' : ''}">${inner}</div>`;
      })}
      ${axis ? html`<span></span><span class="axis" style="position:relative;height:14px">${ticks.map((t) => html`<span style="position:absolute;transform:translateX(-50%);left:${(((t - a) / (b - a)) * 100).toFixed(2)}%">${tickText(unit, t)}</span>`)}</span><span></span>` : ''}
    </div>`;
  };

  // ------------------------------------------------------------ tables
  /**
   * Data table with optional sorting, row selection and CSV export.
   * columns: [{key, label, num?, fmt?(v,row)->text/html, csv?(v,row)->text, width?, sort? (default true), tip?}]
   * opts: {id (required for CSV/sort), rows, rowKey(row), onRow (action), selected (key),
   *        sort: {key, dir}, sortAction, csv: filename, maxHeight, group(row)->label, empty}
   */
  ui.table = (columns, rows, opts = {}) => {
    const { id, onRow, selected, sort, sortAction, maxHeight, group, empty, rowCls, rowKey } = opts;
    let data = rows;
    if (sort && sort.key) {
      const col = columns.find((c) => c.key === sort.key);
      const val = col && col.value ? col.value : (r) => r[sort.key];
      data = [...rows].sort(OLX.util.by(val, sort.dir || 1));
    }
    if (id && opts.csv) {
      csvTables.set(id, () => {
        const head = columns.filter((c) => c.csv !== false).map((c) => c.csvLabel || (typeof c.label === 'string' ? c.label : c.key));
        const body = data.map((r) => columns.filter((c) => c.csv !== false).map((c) => {
          const v = c.value ? c.value(r) : r[c.key];
          return c.csv ? c.csv(v, r) : v;
        }));
        return { name: opts.csv, text: OLX.util.csv([head, ...body]) };
      });
    }
    let last = null;
    const body = [];
    data.forEach((r, i) => {
      if (group) {
        const g = group(r);
        if (g !== last) {
          body.push(html`<tr class="grp"><th colspan="${columns.length}">${g}</th></tr>`);
          last = g;
        }
      }
      const key = rowKey ? rowKey(r) : r.id !== undefined ? r.id : i;
      const isSel = selected !== undefined && String(selected) === String(key);
      body.push(html`<tr data-key="${key}" class="${onRow ? 'click' : ''} ${isSel ? 'sel' : ''} ${rowCls ? rowCls(r) : ''}" ${onRow ? raw(`tabindex="0" aria-selected="${isSel}" data-click="${OLX.esc(onRow)}:${OLX.esc(key)}"`) : ''}>
        ${columns.map((c) => {
          const v = c.value ? c.value(r) : r[c.key];
          const out = c.fmt ? c.fmt(v, r) : v === null || v === undefined ? '—' : v;
          return html`<td class="${c.num ? 'num' : ''} ${c.cls || ''}">${out}</td>`;
        })}
      </tr>`);
    });
    const head = html`<thead><tr>${columns.map((c) => {
      const sortable = sortAction && c.sort !== false;
      const dir = sort && sort.key === c.key ? (sort.dir > 0 ? ' ↑' : ' ↓') : '';
      return html`<th scope="col" class="${c.num ? 'num' : ''}" style="${c.width ? `width:${c.width}` : ''}" ${c.tip ? raw(`data-tip="${OLX.esc(c.tip)}"`) : ''}>${sortable ? html`<button type="button" class="sort" data-click="${sortAction}:${c.key}">${c.label}${dir}</button>` : c.label}</th>`;
    })}</tr></thead>`;
    return html`<div class="tbl-wrap" style="${maxHeight ? `max-height:${maxHeight}px` : ''}"><table class="tbl">${head}<tbody>${body.length ? body : html`<tr><td colspan="${columns.length}" class="faint" style="text-align:center;padding:18px">${empty || 'Nothing to show.'}</td></tr>`}</tbody></table></div>`;
  };
  /** A "Download CSV" button for a table rendered with {id, csv}. */
  ui.csvButton = (id, label = 'CSV') => ui.button('csv', label, { small: true, icon: 'download', arg: id, tip: 'Download the rows shown as CSV' });
  ui.downloadCsv = (id) => {
    const make = csvTables.get(id);
    if (!make) return false;
    const { name, text } = make();
    OLX.util.download(name, text);
    return true;
  };
  /** Register CSV rows directly (for charts): ui.csvRows(id, filename, header, rows) */
  ui.csvRows = (id, name, header, rows) => { csvTables.set(id, () => ({ name, text: OLX.util.csv([header, ...rows]) })); };

  /** A shaded value cell for heat tables (value text, background). */
  ui.cell = (text, bg, { pair, tip, strong } = {}) => html`<span class="cell ${pair ? 'pair' : ''}" style="background:${bg};${strong ? 'font-weight:600' : ''}" ${tip ? raw(`data-tip="${OLX.esc(tip)}"`) : ''}>${text}</span>`;

  /** Horizontal 100% bar of parts: [{value, color, label}] */
  ui.stackBar = (parts, { tipPrefix = '' } = {}) => {
    const total = parts.reduce((s, p) => s + (p.value || 0), 0) || 1;
    return html`<span class="stack-bar">${parts.map((p) => (p.value ? html`<i style="width:${((p.value / total) * 100).toFixed(2)}%;background:${p.color}" data-tip="${tipPrefix}${p.label}: ${p.value} (${((p.value / total) * 100).toFixed(1)}%)"></i>` : ''))}</span>`;
  };

  /** A level bar in [0, 1] (or [min, max]) with a value label. */
  ui.bar = (v, { min = 0, max = 1, color = 'var(--select)', tip } = {}) => html`<span class="bar-track" ${tip ? raw(`data-tip="${OLX.esc(tip)}"`) : ''}><i style="width:${fmt.isNum(v) ? (OLX.util.clamp((v - min) / (max - min), 0, 1) * 100).toFixed(2) : 0}%;background:${color}"></i></span>`;

  /** Model text (prompts and replies) in the mono face. */
  ui.said = (text, { small } = {}) => html`<div class="said ${small ? 'small' : ''}">${text}</div>`;

  OLX.ui = ui;
})();

// Shared controls and paired-effect plots for the experiment screens.
window.OLX.studyUI = function (title) {
  const {html,ui}=window.OLX;
  // Number formats follow OLX.fmt: a true minus sign, and no "−0.0" for a rounded zero.
  const F=window.OLX.fmt;
  const fmt=(x,n=3)=>F.fixed(x,n);
  const pct=x=>F.pct(x,1);
  const sign=(x,n=1)=>F.signed(x,n);
  const pp=x=>x==null?'—':F.pp(x,1)+' pp';
  const ci=(a,fn=pp)=>a?fn(a[1])+'  ['+fn(a[2])+', '+fn(a[3])+']':'—';
  const pick=(arr,k)=>arr.includes(k)?k:arr[0];
  const options=(arr,fn=title)=>arr.map(id=>({id,label:fn(id)}));
  const select=(id,arr,value,label,fn)=>ui.select(id,options(arr,fn),value,{label,small:true});
  const seg=(id,arr,value,label)=>ui.seg(id,options(arr),value,{label,small:true});
  const button=(k,v,text,on=false)=>html`<button type="button" class="lab-key" data-click="${k}:${v}" aria-pressed="${String(on)}">${text}</button>`;
  const tile=(a,b,c)=>html`<div class="lab-tile"><span>${a}</span><strong>${b}</strong><small>${c}</small></div>`;
  const tiles=(...children)=>html`<div class="lab-tiles">${children}</div>`;
  const table=(cols,rows)=>html`<div class="lab-scroll" tabindex="0"><table><thead><tr>${cols.map(k=>html`<th scope="col">${k}</th>`)}</tr></thead>
    <tbody>${rows.map(row=>html`<tr>${row.map((val,i)=>i?html`<td>${val}</td>`:html`<th scope="row">${val}</th>`)}</tr>`)}</tbody></table></div>`;
  const bar=(v,color='neutral')=>html`<span class="lab-meter"><i><b style="background:var(--${color});width:${Math.max(0,Math.min(100,100*v))}%"></b></i>${pct(v)}</span>`;
  const card=(title,sub,body,note,actions)=>ui.card({title,sub,body,note,actions});
  const row=(...children)=>html`<div class="row">${children}</div>`;
  const tones=['better','select','neutral','worse','ink'];
  const forest=entries=>{
    const scale=Math.max(.005,...entries.flatMap(([,a])=>a?[Math.abs(a[2]),Math.abs(a[3])]:[]));
    const x=v=>50+48*v/scale;
    return html`<div class="cmp-forest">${entries.map(([k,a])=>a?html`<div class="cmp-row">
       <b>${k}</b><div aria-hidden="true" class="cmp-axis"><i style="left:${x(a[2])}%;width:${x(a[3])-x(a[2])}%"></i>
       <em style="left:${x(a[1])}%"></em></div><span>${ci(a)}</span></div>`:html`<p class="note">${k} · No eligible items</p>`)}</div>`;
  };
  // x positions in this chart are equally spaced saved observations. Label sparse schedules explicitly.
  function trace(lines,keys,action,active,format=pct,bounds=null){
    const values=lines.flatMap(a=>a[1]);
    const lo=bounds?bounds[0]:Math.min(0,...values);
    const hi=bounds?bounds[1]:Math.max(0,...values);
    const x=i=>50+i*656/Math.max(1,keys.length-1);
    const y=v=>162-146*(v-lo)/(hi-lo||1);
    const index=Math.max(0,keys.indexOf(active));
    const points=[...new Set([0,Math.floor((keys.length-1)*.25),Math.floor((keys.length-1)*.5),Math.floor((keys.length-1)*.75),keys.length-1])];
    return html`<div class="ml-legend">${lines.map(([name,vals],j)=>html`<span><i style="background:var(--${tones[j]})"></i>${name} <b>${format(vals[index])}</b></span>`)}</div>
      <div class="ml-chart" tabindex="0"><svg role="img" aria-label="${lines.map(l=>l[0]).join(', ')}" viewBox="0 0 734 190">
        ${[lo,(lo+hi)*.5,hi].map(v=>html`<path d="M50 ${y(v)}H706" stroke="var(--hair)"/><text x="44" y="${y(v)+4}" text-anchor="end">${format(v)}</text>`)}
        ${points.map(j=>html`<text x="${x(j)}" y="182" text-anchor="middle">${keys[j]}</text>`)}
        ${lines.map(([,vals],j)=>html`<polyline points="${vals.map((v,i)=>[x(i),y(v)].join(',')).join(' ')}" fill="none" stroke="var(--${tones[j]})" stroke-width="2.3"/>`)}
        <path d="M${x(index)} 8V164" stroke="var(--ink2)" stroke-dasharray="3 3"/>
        ${lines.map(([,vals],j)=>html`<circle cx="${x(index)}" cy="${y(vals[index])}" r="4.8" fill="var(--${tones[j]})" stroke="var(--well)" stroke-width="1.8"/>`)}
        ${keys.map((k,i)=>html`<rect x="${x(i)-325/keys.length}" y="5" width="${650/keys.length}" height="160" fill="transparent" data-click="${action}:${k}" data-tip="${k+' · '+lines.map(([name,vals])=>name+' '+format(vals[i])).join(' · ')}"/>`)}
      </svg></div>`;
  }
  function heat(v,max=1,format=pp){
    const tone=v>=0?'better':'worse';
    return html`<span class="ml-heat" style="background:color-mix(in srgb, var(--${tone}) ${Math.min(48,Math.abs(v)*48/(max||1))}%, transparent)">${format(v)}</span>`;
  }
  return {fmt,pct,sign,pp,ci,pick,options,select,seg,button,tile,tiles,table,bar,card,row,tones,forest,trace,heat};
};
