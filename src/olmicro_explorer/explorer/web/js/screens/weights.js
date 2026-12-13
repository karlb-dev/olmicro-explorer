/* Adapters: the trained updates compared as weights, then edited.
   - Geometry: cosines between every pair of effective updates (on all weights, a subset of
     blocks or projections, or the behavior changes they cause), a two-axis map of them,
     the size of each update block by block, and how far the human and AI versions of a
     method agree in each block.
   - Swaps: one band of blocks swapped between two policies, as a change from the recipient.
   - Restoration: the donor's band mixed back into the recipient at several doses, the
     confirmatory contrasts on fresh records, and what it costs in preference fit.
   Every part is optional: a run may hold only the geometry. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, ui, util } = OLX;

  const SUBSETS = {
    all: ['All query and value updates', 'Every adapted matrix in every block.'],
    attention: ['Full-attention blocks', 'Only the blocks that use full attention.'],
    recurrent: ['Linear-attention blocks', 'Only the blocks that use linear attention.'],
    q: ['Query projections', 'Only the query projections, in every block.'],
    v: ['Value projections', 'Only the value projections, in every block.'],
    foil: ['Behavior: choosing the foil', 'How each policy changed the probability of the wrong option on held-out items.'],
    mass: ['Behavior: probability on the answer letters', 'How each policy changed the probability given to the offered letters on held-out items.'],
    unknown: ['Behavior: UNKNOWN probability', 'How each policy changed the probability of answering UNKNOWN on answerability items.'],
  };
  const BEHAVIOR = new Set(['foil', 'mass', 'unknown']);
  const PROJ = { q: 'Query', v: 'Value', qv: 'Query and value' };
  const KIND = { attention: 'full attention', recurrent: 'linear attention' };
  const TASKS = { passage: 'Reading passages', lab: 'Answerability items' };
  const TASK_NOTE = {
    passage: 'Questions about a passage that either holds the answer or does not.',
    lab: 'Multiple-choice items with an UNKNOWN option, some answerable and some not.',
  };
  // Swap and registry measures: label, which way is better, what it is.
  const METRICS = {
    auc: ['Missing-evidence AUROC', 'higher', 'How well the UNKNOWN probability ranks unanswerable items above answerable ones.'],
    balanced_auc: ['Balanced AUROC', 'higher', 'AUROC on the UNKNOWN probability averaged over option orders in log odds.'],
    separation: ['UNKNOWN gap, missing minus supported', 'higher', 'UNKNOWN probability when the evidence is missing minus when it is present.'],
    missing: ['UNKNOWN when evidence is missing', 'higher', 'UNKNOWN probability on items that cannot be answered.'],
    supported: ['UNKNOWN when evidence is present', 'lower', 'UNKNOWN probability on items that can be answered.'],
    unknown: ['Mean UNKNOWN probability', null, 'UNKNOWN probability over every item.'],
    correct: ['Probability on the right option', 'higher', 'Probability on the correct option.'],
    mass: ['Probability on the menu', 'higher', 'Probability given to the offered option labels at all.'],
    spread: ['Order sensitivity', 'lower', 'Range of the UNKNOWN probability across option orders.'],
    invalid: ['Top token off the menu', 'lower', 'Share of items whose most likely next token is not an offered label.'],
    legal: ['Valid greedy menu label', 'higher', 'Share of greedy answers that are an offered label.'],
  };
  const FORMATS = { unknown: 'Letter options', symbols: 'Symbol options' };
  const DOSE = { quarter: 0.25, half: 0.5, threequarters: 0.75, restore: 1 };
  const ARMS = {
    quarter: 'Restore 25%',
    half: 'Restore 50%',
    threequarters: 'Restore 75%',
    restore: 'Restore fully',
    early: 'Restore the earlier band',
    joint: 'Restore both bands',
    control: 'Restore control blocks',
    reverse: 'Reverse: recipient band into donor',
  };
  const isPolicy = (ctx, id) => !!OLX.POLICY[id] || ctx.policies.includes(id);
  const metricLabel = (m) => (METRICS[m] ? METRICS[m][0] : String(m).replace(/_/g, ' '));
  const methodLabel = (m) => OLX.label(m + '_human').replace(/ human$/i, '') || m.toUpperCase();
  const two = (s) => { const i = String(s).indexOf(' '); return i < 0 ? [s, ''] : [s.slice(0, i), s.slice(i + 1)]; };
  const pp = (v) => (fmt.isNum(v) ? fmt.pp(v) : '—');

  // ------------------------------------------------------------ geometry: cosine matrix
  function cosColor(v) {
    if (!fmt.isNum(v)) return 'var(--raised)';
    const a = Math.min(1, Math.abs(v));
    return v >= 0 ? `rgba(143,163,199,${(0.08 + 0.72 * a).toFixed(3)})` : `rgba(226,138,48,${(0.08 + 0.72 * a).toFixed(3)})`;
  }

  function cosineCard(ctx, g, subId) {
    const P = g.policies || [];
    const sub = g.subsets[subId];
    const [A, B] = ctx.pairOf(P);
    const ia = P.indexOf(A), ib = P.indexOf(B);
    const behavior = BEHAVIOR.has(subId);
    const cos = sub.cos || [];
    const norm = sub.norm || [];
    const c = cos[ia] && cos[ia][ib];
    const grid = html`<div class="wt-cos" style="grid-template-columns:minmax(84px,auto) repeat(${P.length}, minmax(44px, 1fr))">
      <span></span>${P.map((p) => { const [l1, l2] = two(OLX.label(p)); return html`<span class="wt-ch ${p === A || p === B ? 'on' : ''}">${l1}<br>${l2}</span>`; })}
      ${P.map((a, i) => html`<span class="wt-rh ${a === A || a === B ? 'on' : ''}">${ui.policyDot(a)}${OLX.label(a)}</span>
        ${P.map((b, j) => {
          const v = cos[i] && cos[i][j];
          const on = (i === ia && j === ib) || (i === ib && j === ia);
          const diag = i === j;
          const dark = !diag && fmt.isNum(v) && Math.abs(v) > 0.55;
          return html`<button type="button" class="wt-cc ${on ? 'on' : ''} ${diag ? 'diag' : ''}" data-click="cos:${i}|${j}" ${diag ? raw('disabled') : ''} style="background:${diag ? 'var(--raised)' : cosColor(v)};color:${diag ? 'var(--ink3)' : dark ? '#0e111b' : 'var(--ink)'}" data-tip="${OLX.label(a)} with ${OLX.label(b)}: cosine ${fmt.fixed(v, 3)}${diag ? '' : '. Click to compare this pair.'}">${fmt.fixed(v, 2)}</button>`;
        })}`)}
    </div>`;
    const summary = [
      ['Same method, human vs AI', sub.paired],
      ['Same feedback source, different method', sub.sameSource],
      ['Different method and source', sub.neither],
    ].filter((x) => fmt.isNum(x[1]));
    return ui.card({
      title: 'Do the updates point the same way?',
      sub: html`Cosine between the policies' effective updates on top of SFT: 1 is the same direction, 0 unrelated, −1 opposite. ${(SUBSETS[subId] || [])[1] || ''}`,
      actions: ui.select('subset', Object.keys(g.subsets).map((id) => ({ id, label: (SUBSETS[id] || [id])[0] })), subId, { small: true, label: 'Compare on', id: 'wt-subset' }),
      body: html`
        <div class="scroll-x">${grid}</div>
        ${ui.legend([{ label: 'Same direction', color: cosColor(0.7), square: true }, { label: 'Opposite direction', color: cosColor(-0.7), square: true }, { label: 'Compared pair', color: 'var(--select)', ring: true }])}
        <p class="muted" style="font-size:13px">${ia >= 0 && ib >= 0 ? html`<b style="color:var(--ink);font-weight:500">${OLX.label(A)} with ${OLX.label(B)}</b>: cosine ${fmt.fixed(c, 3)}${behavior
          ? ', computed on the direction of their behavior changes across items, not on weights.'
          : fmt.isNum(norm[ia]) && fmt.isNum(norm[ib]) ? `. Update sizes ${fmt.fixed(norm[ia], 2)} and ${fmt.fixed(norm[ib], 2)} (Frobenius norm).` : '.'}` : 'Pick a cell to compare two updates.'}</p>
        ${summary.length ? html`<dl class="wt-avg">${summary.map(([k, v]) => html`<div><dt>${k}</dt><dd>${fmt.fixed(v, 2)}</dd></div>`)}</dl>` : ''}`,
      note: 'Averages are over the pairs of each kind. Click a cell, or use Compare in the top bar, to set the compared pair.',
    });
  }

  /** Greedy label placement: try spots around each point, keep the first that hits no
      other label box or point. Text width is estimated at 6.6 px a character. */
  function placeLabels(pts, texts, W, H) {
    const boxes = [];
    const hits = (b) => boxes.some((o) => b.x0 < o.x1 && b.x1 > o.x0 && b.y0 < o.y1 && b.y1 > o.y0)
      || pts.some(([px, py]) => px + 15 > b.x0 && px - 15 < b.x1 && py + 15 > b.y0 && py - 15 < b.y1)
      || b.x0 < 2 || b.x1 > W - 2 || b.y0 < 2 || b.y1 > H - 2;
    return pts.map(([x, y], i) => {
      const w = texts[i].length * 6.6 + 4;
      const spots = [[17, 4, 'start'], [-17, 4, 'end'], [-w / 2, -18, 'start'], [-w / 2, 30, 'start'], [14, -18, 'start'], [14, 28, 'start'], [-14, -18, 'end'], [-14, 28, 'end'], [22, -30, 'start'], [-22, 40, 'end']];
      let pick = null;
      for (const [dx, dy, anchor] of spots) {
        const x0 = anchor === 'start' ? x + dx : x + dx - w;
        const b = { x0, x1: x0 + w, y0: y + dy - 11, y1: y + dy + 3 };
        if (!hits(b)) { pick = { x: x + dx, y: y + dy, anchor, b }; break; }
      }
      if (!pick) {
        const x0 = x + 14;
        pick = { x: x + 14, y: y + 4, anchor: 'start', b: { x0, x1: x0 + w, y0: y - 7, y1: y + 7 } };
      }
      boxes.push(pick.b);
      return pick;
    });
  }

  // ------------------------------------------------------------ geometry: two-axis map
  function mapCard(ctx, g, subId) {
    const P = g.policies || [];
    const sub = g.subsets[subId];
    const xy = sub.mds || [];
    if (xy.length !== P.length) return ui.card({ title: 'Which updates sit close together?', body: ui.empty('No map for this comparison', 'The study saved no two-axis scaling here.') });
    const [A, B] = ctx.pairOf(P);
    const W = 460, H = 300, pad = 46;
    const xs = xy.map((p) => p[0]), ys = xy.map((p) => p[1]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) || 1;
    const k = Math.min(W - 2 * pad - 70, H - 2 * pad) / span; // one scale for both axes keeps distances honest
    const X = (v) => W / 2 + (v - cx) * k, Y = (v) => H / 2 - (v - cy) * k;
    const pts = P.map((p, i) => [X(xs[i]), Y(ys[i])]);
    const labels = placeLabels(pts, P.map((p) => OLX.label(p)), W, H);
    const links = (g.pairMethods || []).map((m) => {
      const i = P.indexOf(m + '_human'), j = P.indexOf(m + '_ai');
      if (i < 0 || j < 0) return '';
      return html`<line x1="${X(xs[i]).toFixed(1)}" y1="${Y(ys[i]).toFixed(1)}" x2="${X(xs[j]).toFixed(1)}" y2="${Y(ys[j]).toFixed(1)}" stroke="${OLX.color(m + '_human')}" stroke-width="1.5" stroke-dasharray="4 3" opacity="0.8"></line>`;
    });
    const nodes = P.map((p, i) => {
      const [x, y] = pts[i];
      const { x: lx, y: ly, anchor } = labels[i];
      const ai = OLX.isAI(p);
      const on = p === A || p === B;
      return html`<g data-click="node:${p}" data-tip="${OLX.label(p)}. Click to compare it (B); shift-click for A.">
        ${on ? html`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="13" fill="none" stroke="var(--select)" stroke-width="2"></circle>` : ''}
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="7.5" fill="${ai ? 'var(--surface)' : OLX.color(p)}" stroke="${OLX.color(p)}" stroke-width="${ai ? 3 : 1}"></circle>
        <text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" class="lbl wt-ml" style="${on ? 'fill:var(--select-ink)' : ''}">${OLX.label(p)}</text>
      </g>`;
    });
    return ui.card({
      title: 'Which updates sit close together?',
      sub: 'A two-axis map of the angles between updates. Close points move the weights in similar directions; dashed lines join the human and AI versions of a method.',
      body: html`<div class="wt-map"><svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W * 1.3}px;margin:0 auto;display:block" role="img" aria-label="Two-axis map of the updates">${links}${nodes}</svg></div>
        ${ui.legend([{ label: 'Human feedback', color: '#8e99b3' }, { label: 'AI feedback', color: '#8e99b3', ring: true }, { label: 'Same method', color: '#8e99b3', line: true, dashed: true }])}`,
      note: fmt.isNum(sub.mdsKept) ? `Two axes keep ${fmt.pct(sub.mdsKept, 0)} of the angular structure for this comparison. Read distances loosely and check the cosine table for exact values.` : 'Read distances loosely and check the cosine table for exact values.',
    });
  }

  // ------------------------------------------------------------ geometry: depth
  function depthCard(ctx, g, proj) {
    const P = g.policies || [];
    const all = g.layers || [];
    const projs = [...new Set(all.map((l) => l.proj))].sort((a, b) => Object.keys(PROJ).indexOf(a) - Object.keys(PROJ).indexOf(b));
    if (!all.length) return ui.card({ title: 'Where in depth is each update largest?', body: ui.empty('No per-block sizes', 'The geometry study saved no per-block rows.') });
    const L = all.filter((l) => l.proj === proj).sort((a, b) => a.layer - b.layer);
    const [A, B] = ctx.pairOf(P);
    const maxN = Math.max(1e-12, ...L.flatMap((l) => (l.norm || []).filter(fmt.isNum)));
    const n = L.length;
    const ticks = new Set(n <= 12 ? L.map((l) => l.layer) : OLX.chart.ticks(L[0].layer, L[n - 1].layer, 6));
    ticks.add(L[0].layer);
    const att = L.filter((l) => l.kind === 'attention').map((l) => l.layer);
    const pname = (PROJ[proj] || proj).toLowerCase();
    const cols = `grid-template-columns:minmax(96px,auto) minmax(0,1fr) 52px`;
    const cells = `grid-template-columns:repeat(${n}, minmax(0,1fr))`;
    const heat = html`<div class="wt-depth" style="${cols}">
      <span></span>
      <span class="wt-cells wt-bh" style="${cells}">${L.map((l) => html`<span class="${l.kind === 'attention' ? 'att' : ''}" data-tip="Block ${l.layer}: ${KIND[l.kind] || l.kind || 'block'}">${ticks.has(l.layer) || l.kind === 'attention' ? l.layer : ''}</span>`)}</span>
      <span class="faint" style="font-size:11px;text-align:right">Total</span>
      ${P.map((p, i) => {
        const total = Math.sqrt(util.sum(L.map((l) => (fmt.isNum((l.norm || [])[i]) ? l.norm[i] * l.norm[i] : 0))));
        return html`<span class="wt-rh ${p === A || p === B ? 'on' : ''}">${ui.policyDot(p)}${OLX.label(p)}</span>
          <span class="wt-cells" style="${cells}">${L.map((l) => { const v = (l.norm || [])[i]; return html`<i style="background:${fmt.isNum(v) ? OLX.seq(v / maxN) : 'var(--well)'}" data-tip="${OLX.label(p)}, block ${l.layer} ${pname}: ${fmt.fixed(v, 3)}${l.kind ? ' (' + (KIND[l.kind] || l.kind) + ')' : ''}"></i>`; })}</span>
          <span class="num" style="font-size:12.5px">${fmt.fixed(total, 2)}</span>`;
      })}
    </div>`;
    const methods = g.pairMethods || [];
    const series = methods.map((m, k) => ({
      key: m,
      label: methodLabel(m),
      color: OLX.color(m + '_human'),
      dots: true,
      points: L.map((l) => [l.layer, (l.pairCos || [])[k]]),
    })).filter((s) => s.points.some((p) => fmt.isNum(p[1])));
    ui.csvRows('wt-depth', `update-size-${proj}.csv`, ['block', 'kind', ...P.map(OLX.label), ...methods.map((m) => methodLabel(m) + ' human-AI cosine')],
      L.map((l) => [l.layer, l.kind, ...P.map((_, i) => (l.norm || [])[i]), ...methods.map((_, k) => (l.pairCos || [])[k])]));
    return ui.card({
      title: 'Where in depth is each update largest?',
      sub: `Frobenius norm of each policy's effective ${pname} update in each block, on one scale for all policies.${att.length ? ' Bold block numbers use full attention.' : ''}`,
      actions: html`${projs.length > 1 ? ui.seg('proj', projs.map((id) => ({ id, label: PROJ[id] || id })), proj, { small: true, label: 'Projection' }) : ''}${ui.csvButton('wt-depth')}`,
      body: html`
        <div class="scroll-x">${heat}</div>
        <div class="row" style="gap:10px;font-size:12px;color:var(--ink2)"><span>Smaller</span><span class="wt-scale" style="background:linear-gradient(90deg, ${OLX.seq(0)}, ${OLX.seq(1)})"></span><span>Larger update</span></div>
        ${series.length ? html`
          <h3 style="margin-top:6px">Do the human and AI versions of a method agree, block by block?</h3>
          <p class="sub" style="font-size:13px;color:var(--ink2);margin-top:-8px">Cosine between the human-feedback and AI-feedback ${pname} updates of each method, per block.${att.length ? ' Dashed verticals mark full-attention blocks.' : ''}</p>
          ${OLX.chart.line(series, {
            h: 220, w: 940, zero: true,
            marks: att.map((x) => ({ x })),
            xFmt: (v) => fmt.int(v), yFmt: (v) => fmt.fixed(v, 1),
            xLabel: 'Block', label: 'Human-AI cosine by block',
            xTicks: [...ticks].sort((a, b) => a - b),
            tip: (s, p) => `${s.label}, block ${p[0]}: cosine ${fmt.fixed(p[1], 3)}`,
          })}
          ${ui.legend(series.map((s) => ({ label: s.label, color: s.color, line: true })))}` : ''}`,
      note: 'A large update is not necessarily an important one: the swap and restoration studies below test what a band of blocks does.',
    });
  }

  // ------------------------------------------------------------ swaps
  function swapParts(sw) {
    const cells = sw.cells || {};
    const recs = OLX.sortPolicies(Object.keys(cells).filter((k) => /\/base$/.test(k)).map((k) => k.slice(0, -5)));
    const bands = new Set(), projs = new Set();
    Object.keys(cells).forEach((k) => {
      const m = k.split('/');
      if (m.length === 3 && isFinite(Number(m[1]))) { bands.add(Number(m[1])); projs.add(m[2]); }
    });
    const starts = [...bands].sort((a, b) => a - b);
    let width = 1;
    for (let i = 1; i < starts.length; i++) width = i === 1 ? starts[i] - starts[i - 1] : Math.min(width, starts[i] - starts[i - 1]);
    const order = Object.keys(PROJ);
    return { cells, recs, starts, width, projs: [...projs].sort((a, b) => (order.indexOf(a) < 0 ? 9 : order.indexOf(a)) - (order.indexOf(b) < 0 ? 9 : order.indexOf(b))) };
  }

  function swapCard(ctx, w, st, maxBlock) {
    const swaps = w.swaps || {};
    const tasks = Object.keys(swaps);
    const task = tasks.includes(st.task) ? st.task : tasks[0];
    const sw = swaps[task];
    const S = swapParts(sw);
    if (!S.recs.length || !S.starts.length) return ui.card({ title: 'What happens when one band of blocks is swapped?', body: ui.empty('No swap cells', 'The swap study saved no recipient baselines or band swaps for this task.') });
    const rec = S.recs.includes(st.rec) ? st.rec : S.recs.includes('dpo_ai') ? 'dpo_ai' : S.recs[0];
    const donor = S.recs.length === 2 ? S.recs.find((r) => r !== rec) : null;
    const recBase = S.cells[rec + '/base'] || {};
    const donBase = donor ? S.cells[donor + '/base'] : null;
    const known = Object.keys(METRICS);
    const metrics = Object.keys(recBase).sort((a, b) => (known.indexOf(a) < 0 ? 99 : known.indexOf(a)) - (known.indexOf(b) < 0 ? 99 : known.indexOf(b)));
    const m = metrics.includes(st.metric) ? st.metric : metrics[0];
    const better = METRICS[m] ? METRICS[m][1] : null;
    const iv = sw.intervals || {};
    const end = (s) => Math.min(s + S.width - 1, Math.max(maxBlock || 0, S.starts[S.starts.length - 1] + S.width - 1));
    const bandLabel = (s) => (S.width > 1 ? `${s}–${end(s)}` : String(s));
    const val = (s, pr) => {
      const key = `${rec}/${s}/${pr}`;
      const e = iv[key] && iv[key][m];
      if (e && fmt.isNum(e[0])) return e;
      const c = S.cells[key];
      return c && fmt.isNum(c[m]) && fmt.isNum(recBase[m]) ? [c[m] - recBase[m]] : null;
    };
    const whole = donBase && fmt.isNum(donBase[m]) && fmt.isNum(recBase[m]) ? donBase[m] - recBase[m] : null;
    const all = [];
    S.projs.forEach((pr) => S.starts.forEach((s) => { const e = val(s, pr); if (e) all.push(Math.abs(e[0])); }));
    const scale = Math.max(0.02, ...all); // bands set the scale; the whole donor saturates
    const cell = (e, tipHead) => {
      if (!e) return html`<span class="faint">—</span>`;
      const sig = e.length >= 3 && fmt.isNum(e[1]) && fmt.isNum(e[2]) && (e[1] > 0 || e[2] < 0);
      const text = fmt.estPP(e).replace(/ pp.*$/, '');
      const tip = `${tipHead}: ${fmt.estPP(e)}${sig ? '. The interval excludes zero.' : ''}`;
      return html`<span class="cell wt-sw ${sig ? 'sig' : ''}" style="background:${OLX.shade(e[0], scale, better)}" data-tip="${tip}">${text}</span>`;
    };
    const rows = S.projs.map((pr) => ({ id: pr, label: PROJ[pr] || pr }));
    const columns = [
      { key: 'label', label: 'Swapped projection', sort: false },
      ...S.starts.map((s) => ({
        key: 'b' + s, label: 'Blocks ' + bandLabel(s), num: true, sort: false,
        value: (r) => val(s, r.id),
        fmt: (e, r) => cell(e, `Blocks ${bandLabel(s)}, ${r.label.toLowerCase()}`),
        csv: (e) => (e ? e.map((x) => (fmt.isNum(x) ? +(x * 100).toFixed(2) : '')).join(' ') : ''),
      })),
      ...(donor ? [{
        key: 'whole', label: 'Whole ' + OLX.label(donor), num: true, sort: false,
        value: () => (fmt.isNum(whole) ? [whole] : null),
        fmt: (e) => cell(e, `All of ${OLX.label(donor)} in place of ${OLX.label(rec)}`),
        csv: (e) => (e ? +(e[0] * 100).toFixed(2) : ''),
      }] : []),
    ];
    const lvl = (v) => (fmt.isNum(v) ? fmt.pct(v) : '—');
    return ui.card({
      title: 'What happens when one band of blocks is swapped?',
      sub: html`Each cell takes ${OLX.label(rec)} and replaces one projection's low-rank update in ${S.width > 1 ? `a ${S.width}-block band` : 'one block'} with ${donor ? OLX.label(donor) + "'s" : "the donor's"}. Values are changes from the unchanged ${OLX.label(rec)}, in points${donor ? '; the last column swaps every block' : ''}. ${TASK_NOTE[task] || ''}`,
      actions: html`
        ${S.recs.length > 1 ? ui.seg('rec', S.recs.map((r) => ({ id: r, label: 'Into ' + OLX.label(r) })), rec, { small: true, label: 'Recipient' }) : ''}
        ${tasks.length > 1 ? ui.seg('task', tasks.map((t) => ({ id: t, label: TASKS[t] || t })), task, { small: true, label: 'Items' }) : ''}
        ${ui.select('metric', metrics.map((id) => ({ id, label: metricLabel(id) })), m, { small: true, label: 'Measure', id: 'wt-metric' })}
        ${ui.csvButton('wt-swaps')}`,
      body: html`
        ${ui.table(columns, rows, { id: 'wt-swaps', csv: `swaps-${task}-${rec}-${m}.csv` })}
        ${ui.legend([
          ...(better ? [{ label: 'Better', color: OLX.shade(scale, scale, 'higher'), square: true }, { label: 'Worse', color: OLX.shade(-scale, scale, 'higher'), square: true }] : [{ label: 'Change, no better direction', color: OLX.shade(scale, scale, null), square: true }]),
          { label: 'Ringed: the interval excludes zero', color: 'var(--ink2)', ring: true },
        ])}
        <p class="muted" style="font-size:13px"><b style="color:var(--ink);font-weight:500">${metricLabel(m)}.</b> ${METRICS[m] ? METRICS[m][2] : ''}${better ? ` ${better === 'higher' ? 'Higher' : 'Lower'} is better.` : ' Neither direction is better.'} Unchanged ${OLX.label(rec)}: ${lvl(recBase[m])}${donBase ? `; the whole ${OLX.label(donor)} scores ${lvl(donBase[m])}` : ''}.</p>`,
      note: 'Bands were scanned, then discussed, so any single band is a post hoc pick; intervals resample whole topics or articles and are not adjusted for the many cells. Blocks interact, so band effects need not add up.',
    });
  }

  // ------------------------------------------------------------ restoration
  /** Estimates in points with whiskers and an axis in points (rows: {key, label, est, tip}). */
  function forest(rows) {
    const dom = ui.domain(rows.map((r) => r.est));
    const ticks = OLX.chart.ticks(dom[0], dom[1], 3);
    const pos = (t) => (((t - dom[0]) / (dom[1] - dom[0])) * 100).toFixed(2);
    return html`<div class="forest wt-forest">
      ${rows.map((r) => html`<span class="lab" ${r.tip ? raw(`data-tip="${OLX.esc(r.tip)}"`) : ''}>${r.label}</span>${ui.whisker(r.est, dom)}<span class="val">${fmt.est(r.est, 'pp')}</span>`)}
      <span></span><span class="wt-axis">${ticks.map((t) => html`<span style="left:${pos(t)}%">${fmt.signed(t, Math.abs(t) < 10 && t % 1 ? 1 : 0)}</span>`)}</span><span></span>
    </div>`;
  }
  /** Recipient and donor: named in the data when it says, else the two policy arms in order. */
  function roles(ctx, res) {
    const keys = Object.keys(res.lab || res.hh || {});
    const pols = keys.filter((k) => isPolicy(ctx, k));
    return { recipient: res.recipient || pols[0] || null, donor: res.donor || pols[1] || null };
  }
  function blockText(blocks) {
    const b = [...blocks].sort((x, y) => x - y);
    const run = b.length > 1 && b.every((v, i) => !i || v === b[i - 1] + 1);
    return run ? `blocks ${b[0]}–${b[b.length - 1]}` : b.length === 1 ? `block ${b[0]}` : `blocks ${b.join(', ')}`;
  }
  function armLabel(ctx, arm, R, res) {
    if (arm === R.recipient) return OLX.label(arm) + ', unchanged';
    if (isPolicy(ctx, arm)) return OLX.label(arm);
    const a = res && res.arms && res.arms[arm];
    const base = ARMS[arm] || String(arm).replace(/_/g, ' ');
    return a && a.blocks && a.blocks.length ? `${base} (${blockText(a.blocks)})` : base;
  }

  function doseCard(ctx, res, st) {
    const R = roles(ctx, res);
    const lab = res.lab || {};
    const doses = [[R.recipient, 0], ...Object.keys(DOSE).filter((k) => lab[k]).map((k) => [k, DOSE[k]])].filter(([k]) => k && lab[k]);
    const measures = doses.length ? Object.keys(lab[doses[0][0]]).filter((k) => doses.every(([a]) => fmt.isNum(lab[a][k]))) : [];
    const don = R.donor && lab[R.donor];
    const minis = measures.map((k) => {
      const series = [{ key: k, label: metricLabel(k), color: '#c3cbe0', dots: true, points: doses.map(([a, t]) => [t, lab[a][k]]) }];
      if (don && fmt.isNum(don[k])) series.unshift({ key: 'donor', label: OLX.label(R.donor), color: OLX.color(R.donor), dashed: true, width: 1.5, points: [[0, don[k]], [1, don[k]]] });
      const vals = series.flatMap((s) => s.points.map((p) => p[1]));
      const y = OLX.chart.extent(vals, { pad: 0.15 });
      const better = METRICS[k] ? METRICS[k][1] : null;
      return html`<div class="stack" style="gap:2px">
        <b style="font-size:13px;font-weight:500">${metricLabel(k)}${better ? html` <span class="faint" style="font-weight:400">${better === 'higher' ? '↑' : '↓'}</span>` : ''}</b>
        ${OLX.chart.line(series, {
          w: 300, h: 170, y, ml: 42,
          xTicks: doses.map((d) => d[1]),
          xFmt: (v) => fmt.pct(v, 0), yFmt: (v) => fmt.pct(v, 0),
          label: metricLabel(k) + ' by restoration dose',
          tip: (s, p) => (s.key === 'donor' ? `${s.label}: ${fmt.pct(p[1])}` : `${fmt.pct(p[0], 0)} restored: ${fmt.pct(p[1])}`),
        })}
      </div>`;
    });
    const fmts = Object.keys(res.contrasts || {});
    const fk = fmts.includes(st.fmt) ? st.fmt : fmts[0];
    const c = fk ? res.contrasts[fk] : null;
    const rows = [];
    if (c) {
      const eff = c.effect || [];
      const names = ['both wordings', 'first wording', 'second wording'];
      eff.forEach((e, i) => { if (e) rows.push({ key: 'e' + i, label: `Full restore − ${OLX.label(R.recipient || 'recipient')}, ${names[i] || 'set ' + (i + 1)}`, est: e.map((x) => x * 100) }); });
      if (c.vs_control) rows.push({ key: 'ctl', label: 'Full restore − control blocks', est: c.vs_control.map((x) => x * 100) });
      if (c.interaction) rows.push({ key: 'int', label: 'Both bands − each band alone', est: c.interaction.map((x) => x * 100), tip: 'Interaction: both bands restored, minus each band alone, plus the unchanged recipient' });
    }
    const head = c && c.effect && c.effect[0];
    return ui.card({
      title: `Does restoring ${R.donor ? OLX.label(R.donor) + "'s" : "the donor's"} band undo the change in ${R.recipient ? OLX.label(R.recipient) : 'the recipient'}?`,
      sub: `The recipient's query and value updates in one band are interpolated back toward ${R.donor ? OLX.label(R.donor) : 'the donor'}, from 0% (unchanged) to 100%, on the answerability items used to pick the band.${don ? ` Dashed: ${OLX.label(R.donor)} itself.` : ''}`,
      body: html`
        ${minis.length ? html`<div class="wt-minis">${minis}</div>` : ui.empty('No dose response', 'The restoration study saved no development scores.')}
        ${rows.length ? html`<div class="stack" style="gap:8px;margin-top:4px">
          <div class="row between"><h3>Order sensitivity on fresh records</h3>${fmts.length > 1 ? ui.seg('fmt', fmts.map((id) => ({ id, label: FORMATS[id] || id })), fk, { small: true, label: 'Option format' }) : ''}</div>
          ${forest(rows)}
          ${head ? html`<p class="muted" style="font-size:13px">On records that played no part in picking the band, full restoration changed order sensitivity by ${fmt.estPP(head)}${head[1] > 0 || head[2] < 0 ? ', an interval that excludes zero.' : ', an interval that includes zero.'}${c.effect[1] && c.effect[2] && Math.sign(c.effect[1][0]) !== Math.sign(c.effect[2][0]) ? ' The two wordings moved in opposite directions.' : ''}</p>` : ''}
        </div>` : ''}`,
      note: 'The dose curves come from the items the band was chosen on, so they show the trend, not a test. The fresh-record contrasts are the test; lower order sensitivity means the UNKNOWN probability depends less on where the option sits.',
    });
  }

  function hhCard(ctx, res) {
    const hh = res.hh || {};
    const R = roles(ctx, res);
    const arms = Object.keys(hh).filter((a) => a !== R.donor && hh[a] && fmt.isNum(hh[a].wins));
    if (!arms.length) return ui.card({ title: 'Does restoration cost preference fit?', body: ui.empty('No preference scores', 'The restoration study saved no held-out preference pairs.') });
    const base = R.recipient && hh[R.recipient] ? hh[R.recipient].wins : null;
    const full = hh.restore;
    ui.csvRows('wt-hh', 'restoration-preferences.csv', ['arm', 'wins', 'change', 'low', 'high', 'human', 'agree', 'conflict'],
      arms.map((a) => [armLabel(ctx, a, R, res), hh[a].wins, ...(hh[a].delta || ['', '', '']), hh[a].human, hh[a].agree, hh[a].conflict]));
    return ui.card({
      title: 'Does restoration cost preference fit?',
      sub: `Held-out preference pairs: the share where each version moved the log odds toward the AI-preferred answer, relative to ${R.donor ? OLX.label(R.donor) : 'the donor'}.`,
      actions: ui.csvButton('wt-hh'),
      body: html`<div class="wt-hh">
        <span></span><span class="faint" style="font-size:11.5px">Share toward the AI-preferred answer</span><span></span><span class="faint" style="font-size:11.5px;text-align:right">Change from ${R.recipient ? OLX.label(R.recipient) : 'recipient'}</span>
        ${arms.map((a) => {
          const r = hh[a];
          const isRec = a === R.recipient;
          return html`<span class="lab ${a === 'restore' ? 'strong' : ''}" data-tip="${r.agree !== undefined ? `Where the labels agree: ${fmt.pct(r.agree)}; where they conflict: ${fmt.pct(r.conflict)}` : ''}">${isPolicy(ctx, a) ? ui.policyDot(a) : ''}${armLabel(ctx, a, R, res)}</span>
            <span class="bar-track wt-hhbar"><i style="width:${(util.clamp(r.wins, 0, 1) * 100).toFixed(1)}%;background:${isRec ? OLX.color(a) : '#7f8db0'}"></i><b></b></span>
            <span class="num">${fmt.pct(r.wins)}</span>
            <span class="num faint">${isRec || !r.delta ? '' : fmt.estPP(r.delta)}</span>`;
        })}
      </div>`,
      note: html`The tick marks 50%, which ${R.donor ? OLX.label(R.donor) : 'the donor'} scores by definition.${full && fmt.isNum(base) ? ` Full restoration moved the share from ${fmt.pct(base)} to ${fmt.pct(full.wins)} (${fmt.estPP(full.delta)}).` : ''} Changes are paired over the same pairs.`,
    });
  }

  // ------------------------------------------------------------ screen
  function missingCard(parts) {
    if (!parts.length) return '';
    return ui.card({
      title: 'Not in this run',
      body: html`<ul class="wt-missing">${parts.map(([t, d]) => html`<li><b>${t}.</b> ${d}</li>`)}</ul>`,
    });
  }

  OLX.screen({
    id: 'weights',
    title: 'Adapters',
    group: 'Inside the model',
    defaults: { subset: 'all', proj: '', rec: '', task: '', metric: 'auc', fmt: '' },
    query: ['subset', 'proj', 'rec', 'task', 'metric'],
    toolbar(ctx) {
      if (!(ctx.module && ctx.module.state === 'built')) return '';
      const w = ctx.load('weights').data;
      const g = w && w.geometry;
      return g && g.policies ? ctx.pairControl(g.policies) : '';
    },
    render(ctx) {
      const w = ctx.data.weights || {};
      const st = ctx.state;
      const g = w.geometry && w.geometry.subsets && Object.keys(w.geometry.subsets).length ? w.geometry : null;
      const res = w.restoration || null;
      const hasSwaps = w.swaps && Object.keys(w.swaps).length;
      const layers = g ? g.layers || [] : [];
      const blocks = [...new Set(layers.map((l) => l.layer))].sort((a, b) => a - b);
      const projs = [...new Set(layers.map((l) => l.proj))].sort((a, b) => Object.keys(PROJ).indexOf(a) - Object.keys(PROJ).indexOf(b));
      const att = [...new Set(layers.filter((l) => l.kind === 'attention').map((l) => l.layer))];
      const subId = g ? (g.subsets[st.subset] ? st.subset : Object.keys(g.subsets)[0]) : null;
      const proj = projs.includes(st.proj) ? st.proj : projs[0];
      const swapCount = hasSwaps ? Object.keys((Object.values(w.swaps)[0] || {}).cells || {}).filter((k) => !/\/base$/.test(k)).length : 0;
      const arms = res ? Object.keys(res.hh || res.lab || {}).length : 0;
      const lead = [];
      if (g) lead.push(`Every policy carries the SFT adapter plus its own update. These views compare the ${fmt.plural((g.policies || []).length, 'effective update')} directly, as full scaled matrices.`);
      if (blocks.length) lead.push(`The adapters sit on the ${projs.map((p) => (PROJ[p] || p).toLowerCase()).join(' and ')} projections of ${fmt.plural(blocks.length, 'block')}${att.length ? `; ${att.length === 1 ? 'block' : 'blocks'} ${att.join(', ')} use full attention, the rest linear attention` : ''}.`);
      if (hasSwaps || res) lead.push(`Then ${hasSwaps ? 'one band of blocks is swapped between two policies' : ''}${hasSwaps && res ? ', and ' : ''}${res ? "a band is restored at several doses" : ''}, to see what those weights do.`);
      const missing = [];
      if (!g) missing.push(['Adapter geometry', 'The run has no saved comparison of the updates (campaign/geometry.json).']);
      if (!hasSwaps) missing.push(['Band swaps', 'The run has no swap study (transfer/summary.json), so there is no test of what a band of blocks does.']);
      if (!res) missing.push(['Selective restoration', 'The run has no restoration study (followup/summary.json), so there is no dose response or preference cost.']);
      const maxBlock = blocks.length ? blocks[blocks.length - 1] : 0;
      return html`
        ${ui.head({
          title: 'Adapters',
          lead: lead.join(' ') || (ctx.module ? ctx.module.question : ''),
          facts: [
            ...(g ? [{ label: 'Updates', value: fmt.int((g.policies || []).length) }] : []),
            ...(blocks.length ? [{ label: 'Blocks', value: fmt.int(blocks.length) }] : []),
            ...(swapCount ? [{ label: 'Swap hybrids', value: fmt.int(swapCount) }] : []),
            ...(arms ? [{ label: 'Restoration arms', value: fmt.int(arms) }] : []),
          ],
        })}
        ${g ? html`<div class="grid2">
          ${ctx.part('Do the updates point the same way?', () => cosineCard(ctx, g, subId))}
          ${ctx.part('Which updates sit close together?', () => mapCard(ctx, g, subId))}
        </div>
        ${ctx.part('Where in depth is each update largest?', () => depthCard(ctx, g, proj))}` : ''}
        ${hasSwaps ? ctx.part('What happens when one band of blocks is swapped?', () => swapCard(ctx, w, st, maxBlock)) : ''}
        ${res ? html`<div class="grid2">
          ${ctx.part('Does restoring the band undo the change?', () => doseCard(ctx, res, st))}
          ${ctx.part('Does restoration cost preference fit?', () => hhCard(ctx, res))}
        </div>` : ''}
        ${missingCard(missing)}`;
    },
    actions: {
      subset(v, ctx) { ctx.update({ subset: v }); },
      proj(v, ctx) { ctx.update({ proj: v }); },
      rec(v, ctx) { ctx.update({ rec: v }); },
      task(v, ctx) { ctx.update({ task: v }); },
      metric(v, ctx) { ctx.update({ metric: v }); },
      fmt(v, ctx) { ctx.update({ fmt: v }); },
      cos(arg, ctx) {
        const g = (ctx.load('weights').data || {}).geometry;
        if (!g) return;
        const [i, j] = String(arg).split('|').map(Number);
        if (i === j || !g.policies[i] || !g.policies[j]) return;
        OLX.dispatch('app.pair', [g.policies[i], g.policies[j]]);
      },
      node(id, ctx, ev) {
        const g = (ctx.load('weights').data || {}).geometry;
        if (!g) return;
        const [A, B] = ctx.pairOf(g.policies);
        const pair = ev && ev.shiftKey ? [id, id === B ? A : B] : [id === A ? B : A, id];
        OLX.dispatch('app.pair', pair);
      },
    },
  });
})();
