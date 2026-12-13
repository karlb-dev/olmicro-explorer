/* Overview: what changed, where in training, and how sure we are.
   - Lineage: every weight set in the run, laid out from the parent and reward links in the
     data, painted by one measure.
   - Atlas: every measure as a row, every policy as a column, shaded by the change from the
     reference (SFT where present).
   - Headline findings and the modules this run holds. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, ui, util } = OLX;

  const isPP = (u) => u === 'pp' || u === 'pct';
  const levelText = (unit, v) => fmt.unit(unit === 'pp' ? 'pp' : unit, v, false);
  function deltaText(unit, d) {
    if (!d) return '—';
    if (isPP(unit)) return fmt.est(d.map((x) => (fmt.isNum(x) ? x * 100 : x)), 'pp');
    return fmt.est(d, unit === 'num' ? 'num' : unit);
  }
  const deltaShort = (unit, v) => (isPP(unit) ? fmt.signed(v * 100, 1) : unit === 'auc' || unit === 'cos' ? fmt.signed(v, 3) : fmt.signed(v, Math.abs(v) >= 10 ? 1 : 2));
  const arrow = (better) => (better === 'lower' ? '↓' : better === 'higher' ? '↑' : '');
  const floorScale = (unit) => (isPP(unit) ? 0.04 : unit === 'auc' || unit === 'cos' ? 0.03 : unit === 'sd' ? 0.2 : 1e-9);

  // ------------------------------------------------------------ lineage layout
  /** Columns from the visual parent (reward model for RL policies), rows from leaves. */
  function layout(lineage) {
    const byId = {};
    lineage.forEach((n) => { byId[n.id] = n; });
    const vparent = (n) => (n.reward && byId[n.reward] ? n.reward : n.parent && byId[n.parent] ? n.parent : null);
    const order = (a, b) => {
      const ia = OLX.ORDER.indexOf(a.id), ib = OLX.ORDER.indexOf(b.id);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.id.localeCompare(b.id);
    };
    const kids = {};
    lineage.forEach((n) => { const p = vparent(n); (kids[p || ''] = kids[p || ''] || []).push(n); });
    Object.values(kids).forEach((list) => list.sort(order));
    const col = {}, row = {};
    let maxCol = 0, nextRow = 0;
    function depth(n, d) {
      col[n.id] = d;
      maxCol = Math.max(maxCol, d);
      (kids[n.id] || []).forEach((k) => depth(k, d + 1));
    }
    (kids[''] || []).forEach((r) => depth(r, 0));
    function place(n) {
      const ks = kids[n.id] || [];
      if (!ks.length) { row[n.id] = nextRow++; return row[n.id]; }
      const ys = ks.map(place);
      row[n.id] = (Math.min(...ys) + Math.max(...ys)) / 2;
      return row[n.id];
    }
    (kids[''] || []).forEach(place);
    // leaves line up in the last column so every policy reads in one column
    lineage.forEach((n) => { if (!(kids[n.id] || []).length && n.kind !== 'reward') col[n.id] = maxCol; });
    return { col, row, maxCol, rows: nextRow, vparent, byId };
  }

  function tree(ctx, ov, metric) {
    const lineage = ov.lineage || [];
    if (!lineage.length) return ui.empty('No lineage', 'The run lists no weight sets.');
    const L = layout(lineage);
    const colW = 104, rowH = 50, padL = 34, padT = 26;
    const W = padL + L.maxCol * colW + 190;
    const H = padT + Math.max(1, L.rows) * rowH + 4;
    const X = (id) => padL + 12 + L.col[id] * colW;
    const Y = (id) => padT + L.row[id] * rowH + 12;
    const vals = (metric && metric.values) || {};
    const nums = Object.values(vals).filter(fmt.isNum);
    const lo = Math.min(...nums), hi = Math.max(...nums);
    const fill = (v) => (fmt.isNum(v) ? 'hsl(226 16% ' + Math.round(26 + (hi === lo ? 0.5 : (v - lo) / (hi - lo)) * 60) + '%)' : 'url(#olx-hatch)');
    const [A, B] = ctx.pair;
    const pols = new Set(ctx.policies);
    const edges = [];
    lineage.forEach((n) => {
      const p = L.vparent(n);
      if (!p) return;
      const x1 = X(p), y1 = Y(p), x2 = X(n.id), y2 = Y(n.id);
      const mx = x1 + Math.min(colW * 0.6, (x2 - x1) / 2);
      const rl = !!n.reward && p === n.reward;
      edges.push(html`<path d="M${x1 + 12},${y1} C${mx},${y1} ${mx},${y2} ${x2 - 13},${y2}" fill="none" stroke="${rl ? '#4a5470' : '#39425a'}" stroke-width="1.6" ${rl ? raw('stroke-dasharray="4 3"') : ''}></path>`);
    });
    const nodes = lineage.map((n) => {
      const x = X(n.id), y = Y(n.id);
      const leaf = L.col[n.id] === L.maxCol && n.kind !== 'reward';
      const tx = leaf ? x + 20 : x;
      const ty = leaf ? y - 2 : y + 28;
      const anchor = leaf ? 'start' : 'middle';
      if (n.kind === 'reward') {
        return html`<g data-tip="${n.label}: a reward model trained from ${OLX.label(n.parent)}. It scores rollouts for the policies to its right.">
          <rect x="${x - 10}" y="${y - 10}" width="20" height="20" rx="4" transform="rotate(45 ${x} ${y})" fill="var(--raised)" stroke="#7a8399" stroke-width="1.6" ${n.source === 'ai' ? raw('stroke-dasharray="3 2"') : ''}></rect>
          <text x="${x}" y="${y + 28}" text-anchor="middle" class="lbl">${n.label}</text></g>`;
      }
      const v = vals[n.id];
      const tag = n.id === A ? 'A' : n.id === B ? 'B' : '';
      const ai = OLX.isAI(n.id);
      const tip = `${n.label}: ${fmt.isNum(v) ? levelText(metric.unit, v) : 'not measured'}.` + (pols.has(n.id) ? ' Click to compare it (B); shift-click for A.' : '');
      return html`<g data-click="node:${n.id}" data-tip="${tip}" role="button" tabindex="0" aria-label="${tip}">
        ${tag ? html`<circle cx="${x}" cy="${y}" r="17" fill="none" stroke="var(--select)" stroke-width="2"></circle>` : ''}
        <circle cx="${x}" cy="${y}" r="12" fill="${fill(v)}" stroke="${OLX.color(n.id)}" stroke-width="3.5" ${ai ? raw('stroke-dasharray="4 2.5"') : ''}></circle>
        <text x="${tx}" y="${ty}" text-anchor="${anchor}" class="lbl" style="${tag ? 'fill:var(--select-ink)' : ''}">${n.label}${tag ? ' · ' + tag : ''}</text>
        <text x="${tx}" y="${ty + 14}" text-anchor="${anchor}" style="${fmt.isNum(v) ? 'fill:var(--ink)' : ''}">${fmt.isNum(v) ? levelText(metric.unit, v) : 'not measured'}</text>
      </g>`;
    });
    return html`<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W * 1.25}px;min-width:${Math.min(W, 560)}px" role="img" aria-label="Training lineage painted by ${metric ? metric.label : 'no measure'}">
      <defs><pattern id="olx-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#1b2130"></rect><line x1="0" y1="0" x2="0" y2="6" stroke="#2f3850" stroke-width="3"></line></pattern></defs>
      ${edges}${nodes}
    </svg>`;
  }

  function metricPanel(ctx, ov, metric) {
    if (!metric) return ui.empty('No measure', '');
    const lineage = (ov.lineage || []).filter((n) => n.kind !== 'reward');
    const rows = lineage.filter((n) => fmt.isNum(metric.values[n.id]));
    const scale = isPP(metric.unit) ? 100 : 1;
    const ests = rows.map((n) => {
      const ci = metric.ci && metric.ci[n.id];
      return ci ? ci.map((x) => x * scale) : [metric.values[n.id] * scale];
    });
    const dom = ui.domain(ests, { zero: metric.unit === 'pp' || ests.some((e) => e[0] < 0) });
    const [A, B] = ctx.pair;
    const mod = (ctx.catalog.modules || []).find((m) => m.id === metric.module);
    return html`<div class="stack" style="gap:12px">
      <div class="stack" style="gap:2px"><span class="faint" style="font-size:12px">${metric.group}</span><h3>${arrow(metric.better)} ${metric.label}</h3></div>
      <div class="forest">
        ${rows.map((n, i) => html`<span class="lab" style="${n.id === A || n.id === B ? 'color:var(--select-ink)' : ''}">${ui.policyDot(n.id)}${n.label}</span>${ui.whisker(ests[i], dom, { color: OLX.color(n.id), ring: OLX.isAI(n.id) })}<span class="val">${levelText(metric.unit, metric.values[n.id])}</span>`)}
      </div>
      ${metric.note ? ui.note(metric.note) : ''}
      <p class="note">n = ${metric.n || '—'}. ${Object.keys(metric.ci || {}).length ? 'Lines show 95% intervals where the study reports them.' : 'The study reports no per-policy intervals for this measure.'} ${metric.source ? html`Source: <span class="mono">${metric.source}</span>.` : ''}</p>
      ${mod && mod.state === 'built' && mod.id !== 'overview' ? html`<a class="btn sm" href="${ctx.href(mod.id)}" style="align-self:flex-start">Open ${mod.title} ${ui.icon('next', 12)}</a>` : ''}
    </div>`;
  }

  function atlas(ctx, ov) {
    const st = ctx.state;
    const pols = ctx.policies.length ? ctx.policies : Object.keys((ov.atlas[0] || {}).values || {});
    const ref = pols.includes('sft') ? 'sft' : null;
    const q = st.q.toLowerCase();
    const rows = ov.atlas.filter((a) => !q || (a.label + ' ' + a.group).toLowerCase().includes(q));
    const [A, B] = ctx.pair;
    const cols = [
      {
        key: 'label', label: 'Measure', csv: (v, a) => a.label,
        fmt: (v, a) => html`<span class="row" style="gap:6px;flex-wrap:nowrap"><span class="faint" style="width:10px" data-tip="${a.better ? a.better + ' is better' : 'no better direction'}">${arrow(a.better)}</span><span>${a.label}</span></span>`,
      },
      ...pols.map((p) => ({
        key: p,
        label: html`<span class="row" style="gap:5px;justify-content:flex-end;flex-wrap:nowrap;${p === A || p === B ? 'color:var(--select-ink)' : ''}">${ui.policyDot(p, 8)}${OLX.short(p)}</span>`,
        csvLabel: OLX.label(p),
        num: true,
        sort: false,
        value: (a) => a.values[p],
        csv: (v) => (fmt.isNum(v) ? v : ''),
        fmt: (v, a) => {
          if (!fmt.isNum(v)) return html`<span class="faint">—</span>`;
          const d = a.delta && a.delta[p];
          const scale = a._scale;
          const bg = d && p !== ref ? OLX.shade(d[0], scale, a.better) : 'transparent';
          const text = st.show === 'change' && p !== ref ? (d ? deltaShort(a.unit, d[0]) : '—') : levelText(a.unit, v);
          const tip = `${OLX.label(p)}: ${levelText(a.unit, v)}` + (d ? `. Change from ${OLX.label(ref)}: ${deltaText(a.unit, d)}` : '');
          return ui.cell(text, bg, { pair: p === A || p === B, tip });
        },
      })),
      { key: 'n', label: 'n', num: true, sort: false },
    ];
    rows.forEach((a) => {
      const ds = Object.values(a.delta || {}).map((d) => Math.abs(d[0])).filter(fmt.isNum);
      a._scale = Math.max(floorScale(a.unit), ...ds);
    });
    return ui.card({
      title: 'Policy atlas',
      sub: `${fmt.plural(ov.atlas.length, 'measure')} in ${new Set(ov.atlas.map((a) => a.group)).size} groups, one row each. ${ref ? `Cells are shaded by the change from ${OLX.label(ref)}: teal where it improves, coral where it is worse, slate where neither direction is better.` : ''}`,
      actions: html`${ui.seg('show', [{ id: 'value', label: 'Values' }, { id: 'change', label: 'Change' }], st.show, { small: true, label: 'Cell text' })}${ui.search('q', st.q, 'Filter measures', { id: 'atlas-q' })}${ui.csvButton('atlas')}`,
      body: html`${ref ? ui.legend([{ label: 'Better than ' + OLX.label(ref), color: 'rgba(60,203,180,0.5)', square: true }, { label: 'Worse', color: 'rgba(240,127,106,0.5)', square: true }, { label: 'Changed, no better direction', color: 'rgba(143,163,199,0.45)', square: true }, { label: 'Compared pair', color: 'var(--select)', ring: true }]) : ''}
        ${ui.table(cols, rows, { id: 'atlas', csv: 'atlas.csv', group: (a) => a.group, onRow: 'metric', selected: st.metric || ctx.state._metric, rowKey: (a) => a.id, empty: 'No measure matches.' })}`,
      note: 'Arrows mark the direction counted as better. Hover a cell for the exact change and its 95% interval; click a row to paint the lineage with it.',
    });
  }

  function headline(ctx) {
    const fm = ctx.has('findings');
    if (!fm) return '';
    const f = ctx.load('findings');
    if (f.error) return ui.card({ title: 'Headline findings', body: ui.error('Could not load findings', f.error) });
    if (!f.data) return ui.card({ title: 'Headline findings', body: ui.loading() });
    const claims = f.data.claims || [];
    const ids = ctx.catalog.headline && ctx.catalog.headline.length ? ctx.catalog.headline : claims.filter((c) => c.tier === 'primary').slice(0, 4).map((c) => c.id);
    const list = ids.map((id) => claims.find((c) => c.id === id)).filter(Boolean);
    if (!list.length) return '';
    return ui.card({
      title: 'Headline findings',
      actions: html`<a class="btn sm ghost" href="${ctx.href('findings')}">All ${fmt.plural(claims.length, 'finding')} ${ui.icon('next', 12)}</a>`,
      body: html`<div class="grid2" style="gap:12px">${list.map((c) => html`<a class="panel link-panel" href="${ctx.href('findings', { sel: c.id })}">
        <span class="row" style="gap:6px">${ui.verdict(c.verdict)}${ui.tier(c.tier)}<span class="faint" style="font-size:12px">${c.topic || ''}</span></span>
        <b style="font-weight:600;color:var(--ink)">${c.title}</b>
        <span class="row between"><span class="num" style="text-align:left">${fmt.est(c.estimate, c.unit)}</span>${ui.recheck(c.checkResult && c.checkResult.status)}</span>
      </a>`)}</div>`,
    });
  }

  const lessons = [
    {
      id:'rewards', label:'Reward design', question:'Does a higher score mean a better answer?',
      steps:[
        ['answers','judges','Compare reward scores','Compare a correct answer with “I do not know” at the same length.'],
        ['answers','trajectory','Change the reward','Track what happens when the model earns a bonus for naming either word.'],
        ['answers','cases','Read the replies','Find a reply that quotes the right word without answering the question.',{filter:'indirect'}],
      ],
    },
    {
      id:'features', label:'Feature isolation', question:'Can a feature that predicts the answer also change it?',
      steps:[
        ['methods','decode','Read a hidden state','Compare how well a probe detects the right answer and the suggested answer.'],
        ['methods','sparse','Inspect a sparse feature','See which records activate a learned feature and how often it fires.'],
        ['answers','codes','Test transfer','Keep edit size fixed. Compare a sparse edit with a dense direction on words and letters.'],
      ],
    },
    {
      id:'circuits', label:'Circuit tracing', question:'Which attention heads carry the requested word?',
      steps:[
        ['answers','heads','Scan the layers','Compare a patch from the same record with one from an unrelated record.'],
        ['answers','terminal','Test three heads','Switch to new IDs. Does the effect follow the word or the position?'],
        ['answers','twins','Inspect one example','Reverse the request and compare how much probability moves in each direction.'],
      ],
    },
  ];

  function guide(ctx) {
    const chosen = lessons.find(lesson => lesson.id === ctx.state.topic) || lessons[0];
    return html`<section class="learning-path" aria-label="Guided studies">
      <div class="row between">
        ${ui.seg('topic', lessons, chosen.id, {label:'Choose a topic'})}
        <a href="${ctx.href('studies')}">All studies ${ui.icon('next',12)}</a>
      </div>
      <h2 aria-live="polite">${chosen.question}</h2>
      <div class="lesson-steps">${chosen.steps.map(([screen, tab, title, hint, options], index) =>
        html`<a data-key="${tab}" href="${ctx.href(screen, {tab,...options})}">
          <span class="lesson-ordinal">0${index+1} ${ui.icon('next',15)}</span>
          <b>${title}</b><span>${hint}</span>
        </a>`)}
      </div>
    </section>`;
  }

  function modules(ctx) {
    const mods = (ctx.catalog.modules || []).filter((m) => m.id !== 'overview');
    return ui.card({
      title: 'Screens for this run',
      sub: 'Each screen is built on its own from the study folders, so a missing or broken study leaves the rest working.',
      body: html`<div class="grid3">${mods.map((m) => {
        const ok = m.state === 'built';
        return html`<a class="panel link-panel ${ok ? '' : 'off'}" href="${ctx.href(m.id)}">
          <span class="row between"><b style="font-weight:600;color:var(--ink)">${m.title}</b>${ok ? html`<span class="faint">${m.meta && m.meta.count ? m.meta.count : ''}</span>` : ui.chip(m.state === 'failed' ? 'failed' : 'not yet', m.state === 'failed' ? 'failed' : 'pending')}</span>
          <span class="muted" style="font-size:13px">${m.question}</span>
          ${m.meta && m.meta.text ? html`<span class="faint" style="font-size:12px">${m.meta.text}</span>` : ''}
          ${m.state === 'failed' && m.error ? html`<span class="bad" style="font-size:12px">${m.error}</span>` : ''}
        </a>`;
      })}</div>`,
    });
  }

  function progress(ctx) {
    const st = ctx.status;
    if (!st || st.phase === 'complete' || !(st.stages || []).length) return '';
    const run = (st.stages || []).find((s) => s.state === 'running');
    const titles = { evaluating: 'Training finished; studies are being written', stalled: 'Training has stalled', interrupted: 'Training stopped early', failed: 'A job failed', empty: 'Waiting for the first stage', starting: 'Starting' };
    return ui.card({
      title: titles[st.phase] || 'Training in progress',
      sub: `${st.stagesDone || 0} of ${st.stages.length} stages done. ${ctx.mode === 'live' ? 'This page refreshes as the run writes.' : ''}`,
      actions: html`${ui.chip(st.phase, st.phase)}<a class="btn sm ghost" href="#/runs?sel=${encodeURIComponent(ctx.run)}">Stages and jobs ${ui.icon('next', 12)}</a>`,
      body: html`<div class="stack" style="gap:8px">
        <span class="progress" style="height:8px"><i style="width:${((st.progress || 0) * 100).toFixed(1)}%"></i></span>
        <span class="stages">${st.stages.map((s) => html`<i class="${s.state}" data-tip="${s.label}: ${s.state}${s.total ? ` (${s.steps} of ${s.total})` : ''}"></i>`)}</span>
        ${run ? html`<span class="muted">${run.label}: ${fmt.int(run.steps)}${run.total ? ' of ' + fmt.int(run.total) : ''} updates${run.updated ? ', last write ' + fmt.ago(run.updated) : ''}.</span>` : ''}
      </div>`,
    });
  }

  function warnings(ctx) {
    const cat = ctx.catalog;
    const errs = Object.entries(cat.errors || {});
    const warns = cat.warnings || [];
    if (!errs.length && !warns.length) return '';
    return html`<details class="card"><summary>${fmt.plural(errs.length + warns.length, 'build note')}</summary>
      <ul class="note" style="margin:8px 0 0;padding-left:18px">${errs.map(([k, v]) => html`<li><b>${k}</b>: ${v}</li>`)}${warns.map((w) => html`<li>${w}</li>`)}</ul></details>`;
  }

  OLX.screen({
    id: 'overview',
    title: 'Overview',
    group: 'Run',
    defaults: { metric: '', q: '', show: 'value', topic:'rewards' },
    query: ['metric','topic'],
    toolbar: (ctx) => ctx.pairControl(),
    render(ctx) {
      const ov = ctx.data.overview;
      const st = ctx.state;
      const atlasRows = ov.atlas || [];
      const byId = {};
      atlasRows.forEach((a) => { byId[a.id] = a; });
      const treeRows = (ov.lineageRows || []).map((id) => byId[id]).filter(Boolean);
      const defaultRow = treeRows.find((a) => fmt.isNum(a.values.base)) || treeRows[0] || atlasRows[0];
      const metric = byId[st.metric] || defaultRow;
      st._metric = metric ? metric.id : "";
      const r = ov.run || {};
      const status = ctx.status || {};
      const groups = new Set(atlasRows.map((a) => a.group)).size;
      const weightSets = (ov.lineage || []).filter((n) => n.kind !== 'reward').length;
      const claims = ctx.has('findings') ? ctx.load('findings').data : null;
      const set = ctx.setInfo;
      const learning = Boolean(OLX.data.site?.provenance);
      const model = (r.model || ctx.runInfo.model || '').split('/').pop();
      return html`
        ${ui.head({
          title: learning ? 'How does training change ' + ctx.runLabel + '?' : ctx.runLabel,
          crumbs: learning ? [] : [set ? html`<span>${set.title}</span>` : '', html`<span class="mono">${(ctx.status && ctx.status.rel) || ctx.run}</span>`, status.phase ? ui.chip(status.phase, status.phase) : ''].filter(Boolean),
          lead: learning ? 'Explore how feedback shapes a reply. Try a guided comparison or select a measure to trace it through the model’s training.' : html`${model || 'A model'}${r.revision ? html` at <span class="mono">${String(r.revision).slice(0, 7)}</span>` : ''}${r.gpu ? ', ' + r.gpu : ''}. ${fmt.plural(weightSets, 'weight set')} and ${fmt.plural(atlasRows.length, 'measure')} in ${fmt.plural(groups, 'group')}. Start from a measure or a finding, then open the screen that holds its prompts, tokens and layers.`,
          facts: [
            { label: 'Policies', value: fmt.int(ctx.policies.length) },
            { label: 'Measures', value: fmt.int(atlasRows.length) },
            { label: 'Studies', value: html`<a href="${ctx.href('studies')}">${fmt.int(OLX.studyIndex(ctx.catalog).length)}</a>` },
            ...(claims ? [{ label: 'Findings', value: fmt.int((claims.claims || []).length) }] : []),
          ],
        })}
        ${learning ? guide(ctx) : progress(ctx)}
        ${atlasRows.length ? ctx.part('Where in training did it change?', () => ui.card({
          title: 'Where in training did it change?',
          sub: 'Select a measure to color the training tree. Choose a policy to compare it with its parent.',
          actions: measureSelect(treeRows.length ? treeRows : atlasRows, metric),
          body: html`<div class="split tree-split"><div class="scroll-x">${tree(ctx, ov, metric)}${ui.legend([
              { label: 'Human feedback', color: '#8e99b3' },
              { label: 'AI feedback (dashed ring)', color: '#8e99b3', ring: true },
              { label: 'Darker fill is a lower value', color: 'hsl(226 16% 30%)', square: true },
              { label: 'Not measured', color: '#2f3850', square: true },
            ])}</div><div class="panel">${metricPanel(ctx, ov, metric)}</div></div>`,
        })) : ui.empty('No measures yet', ctx.mode === 'live' ? 'Measures appear as the run writes its evaluations. This page refreshes on its own.' : 'No evaluation data is available for this model.')}
        ${ctx.part('Headline findings', () => headline(ctx))}
        ${atlasRows.length ? ctx.part('Policy atlas', () => atlas(ctx, ov)) : ''}
        ${learning ? '' : ctx.part('Screens', () => modules(ctx))}
        ${learning ? '' : warnings(ctx)}`;
    },
    actions: {
      topic(id, ctx) { ctx.update({topic:id}); },
      metric(id, ctx) { ctx.update({ metric: id }); },
      pickMetric(id, ctx) { ctx.update({ metric: id }); },
      q(v, ctx) { ctx.update({ q: v }); },
      show(v, ctx) { ctx.update({ show: v }); },
      node(id, ctx, ev) {
        if (!ctx.policies.includes(id)) return;
        const [A, B] = ctx.pair;
        const pair = ev && ev.shiftKey ? [id, id === B ? A : B] : [id === A ? B : A, id];
        OLX.dispatch('app.pair', pair);
      },
    },
  });

  function measureSelect(rows, metric) {
    const groups = [];
    rows.forEach((a) => {
      let g = groups.find((x) => x.name === a.group);
      if (!g) groups.push((g = { name: a.group, rows: [] }));
      g.rows.push(a);
    });
    return html`<span class="field"><label for="ov-metric" class="sr">Measure</label><select id="ov-metric" class="ctl sm" style="width:100%;max-width:420px" data-change="pickMetric" data-value="${metric ? metric.id : ''}">
      ${groups.map((g) => html`<optgroup label="${g.name}">${g.rows.map((a) => html`<option value="${a.id}" ${metric && a.id === metric.id ? raw('selected') : ''}>${a.label}</option>`)}</optgroup>`)}
    </select></span>`;
  }
})();
