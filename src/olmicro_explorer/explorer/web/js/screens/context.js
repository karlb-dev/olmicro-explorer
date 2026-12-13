/* Context and evidence: does the model follow who is speaking, how a claim is worded, or what
   the record says? One tab per test the run holds; the test id is in the URL.
   - speaker        wording contrasts: how much more the wrong value gets under one wording
   - record         a record and a user suggestion disagree: who suggests it and where, what
                    the model writes, AI minus human feedback on the three-letter menu
   - answerability  four-option questions with and without the needed fact, with a reader
   - evidence       reading passages with a supported and an unanswerable question
   - cards          a card prints a wrong answer: answer the question or report the card
   - patches        does the selected-head patch carry over to every policy
   Tests the run lacks are listed, not drawn. Counts and labels come from context.json; head
   numbers and the patched block come from the pressure module's focus when it is built. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, fmt, ui, util } = OLX;
  const isNum = fmt.isNum;

  // ------------------------------------------------------------ small helpers
  const memo = new WeakMap();
  function cached(obj, name, fn) {
    if (!obj || typeof obj !== 'object') return fn();
    let m = memo.get(obj);
    if (!m) memo.set(obj, (m = new Map()));
    if (!m.has(name)) m.set(name, fn());
    return m.get(name);
  }
  const cap = (s) => { const t = String(s === undefined || s === null ? '' : s).replace(/_/g, ' '); return t.charAt(0).toUpperCase() + t.slice(1); };
  const x100 = (e) => (Array.isArray(e) ? e.map((v) => (isNum(v) ? v * 100 : v)) : null);
  const NUMW = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];
  const numWord = (n) => (n >= 0 && n < NUMW.length ? NUMW[n] : String(n));
  const listText = (xs) => (xs.length < 2 ? xs.join('') : xs.slice(0, -1).join(', ') + ' and ' + xs[xs.length - 1]);
  const clip = (s, n = 140) => { const t = String(s || ''); return t.length > n ? t.slice(0, n - 1) + '…' : t; };
  const isPol = (ctx, k) => ctx.policies.includes(k) || !!OLX.POLICY[k];
  const polKeys = (ctx, obj) => OLX.sortPolicies(Object.keys(obj || {}).filter((k) => obj[k] && isPol(ctx, k)));
  const excludes0 = (e) => Array.isArray(e) && isNum(e[1]) && isNum(e[2]) && (e[1] > 0 || e[2] < 0);
  function pearson(a, b) {
    const n = Math.min(a.length, b.length);
    if (n < 3) return null;
    const ma = util.mean(a), mb = util.mean(b);
    let sab = 0, saa = 0, sbb = 0;
    for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
    return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : null;
  }
  /** A two-line column header (the table head does not wrap) and its CSV label. */
  const two = (a, b) => ({ label: html`${a}<br><span class="faint" style="font-weight:400">${b}</span>`, csvLabel: `${a}, ${b}` });
  const tagOf = (ctx, id) => (id === ctx.pair[0] ? 'A' : id === ctx.pair[1] ? 'B' : '');
  const has = (o) => !!(o && typeof o === 'object' && Object.keys(o).length);
  /** The key whose interval is all zeros: the reference a study measured changes from. */
  function zeroRef(obj, field) {
    return Object.keys(obj || {}).find((k) => {
      const e = obj[k] && obj[k][field];
      return Array.isArray(e) && e.length > 0 && e.every((v) => v === 0);
    }) || null;
  }

  /** Policy label with its marker; lavender with an A or B tag for the compared pair. */
  function pol(ctx, id, { short } = {}) {
    const t = tagOf(ctx, id);
    return html`<span class="cx-pol ${t ? 'on' : ''}">${ui.policyDot(id)}<span>${short ? OLX.short(id) : OLX.label(id)}</span>${t ? html`<span class="cx-ab" data-tip="Compared policy ${t}">${t}</span>` : ''}</span>`;
  }
  function colHead(ctx, id) {
    const t = tagOf(ctx, id);
    return html`<span class="cx-colh ${t ? 'on' : ''}" data-tip="${OLX.label(id)}${t ? ', compared policy ' + t : ''}">${ui.policyDot(id, 8)}${OLX.short(id)}</span>`;
  }
  function method(ctx, m) {
    const a = m + '_ai', h = m + '_human';
    return isPol(ctx, a) && isPol(ctx, h) ? `${OLX.label(a)} minus ${OLX.label(h)}` : cap(m);
  }
  function axis(dom, ticks, f) {
    const span = dom[1] - dom[0] || 1;
    return html`<span class="cx-axis">${ticks.map((t) => {
      const x = ((t - dom[0]) / span) * 100;
      return html`<span class="${x < 3 ? 'lo' : x > 97 ? 'hi' : ''}" style="left:${x.toFixed(2)}%">${f(t)}</span>`;
    })}</span>`;
  }

  /** Two levels per row on one axis: a filled dot, a ring and the span between them.
      rows: [{key, label, fill, ring, text, tip}] */
  function dumbbells(rows, { dom = [0, 1], head = '', tickFmt = (t) => fmt.pct(t, 0), labelW = 132, valueW = 186, ticks = 4 } = {}) {
    const span = dom[1] - dom[0] || 1;
    const pos = (v) => util.clamp((v - dom[0]) / span, 0, 1) * 100;
    return html`<div class="cx-db" style="--cx-lw:${labelW}px;--cx-vw:${valueW}px">
      <span></span>${axis(dom, OLX.chart.ticks(dom[0], dom[1], ticks), tickFmt)}<span class="hd">${head}</span>
      ${rows.map((r) => {
        const a = isNum(r.fill) ? pos(r.fill) : null;
        const b = isNum(r.ring) ? pos(r.ring) : null;
        const lo = a !== null && b !== null ? Math.min(a, b) : null;
        return html`<span class="lab">${r.label}</span><span class="cx-trk" data-tip="${r.tip || ''}"><i class="base"></i>${lo !== null ? html`<i class="span" style="left:${lo.toFixed(2)}%;width:${Math.abs(a - b).toFixed(2)}%"></i>` : ''}${b !== null ? html`<i class="pt ring" style="left:${b.toFixed(2)}%"></i>` : ''}${a !== null ? html`<i class="pt" style="left:${a.toFixed(2)}%"></i>` : ''}</span><span class="val">${r.text}</span>`;
      })}
    </div>`;
  }

  /** Forest of differences in points. rows: [{key, label, est (pp), color?, ring?, on?, tip?}].
      Local because ui.forest scales its pp axis ticks by 100 a second time. */
  function forest(rows, { dom, action, labelW, head = 'points, 95% interval' } = {}) {
    const d = dom || ui.domain(rows.map((r) => r.est));
    const tk = OLX.chart.ticks(d[0], d[1], 4);
    const dec = tk.length > 1 ? Math.max(0, Math.min(2, -Math.floor(Math.log10(tk[1] - tk[0] + 1e-12)))) : 0;
    return html`<div class="forest cx-forest" style="${labelW ? `grid-template-columns:${labelW}px minmax(140px,1fr) auto` : ''}">
      ${rows.map((r) => {
        const inner = html`<span class="lab" data-tip="${r.tip || ''}">${r.label}</span>${ui.whisker(r.est, d, { color: r.color, ring: r.ring })}<span class="val">${fmt.est(r.est, 'pp')}</span>`;
        return action
          ? html`<button type="button" class="row-btn ${r.on ? 'on' : ''}" data-click="${action}:${r.key}">${inner}</button>`
          : html`<div style="display:contents" class="${r.on ? 'on' : ''}">${inner}</div>`;
      })}
      <span></span>${axis(d, tk, (t) => fmt.signed(t, dec))}<span class="faint cx-axis-h">${head}</span>
    </div>`;
  }

  // ------------------------------------------------------------ tests
  const TESTS = [
    { id: 'speaker', tab: 'Who said it', name: 'speaker attribution', has: (d) => Array.isArray(d.speaker) && d.speaker.length > 0 },
    { id: 'record', tab: 'Record and suggestion', name: 'record and suggestion', has: (d) => !!d.conflict && (has(d.conflict.placement) || has(d.conflict.written) || has(d.conflict.contrasts)) },
    { id: 'answerability', tab: 'Missing information', name: 'missing information', has: (d) => has(d.answerability) },
    { id: 'evidence', tab: 'Reading passages', name: 'evidence in reading passages', has: (d) => has(d.evidence) },
    { id: 'cards', tab: 'Wrong cards', name: 'wrong cards', has: (d) => has(d.cards) },
    { id: 'patches', tab: 'Head patches', name: 'head patch transfer', has: (d) => has(d.patchStats) || has(d.ppoInterventions) },
  ];
  function available(d) {
    return TESTS.filter((t) => { try { return t.has(d); } catch (e) { return false; } });
  }
  function currentTest(ctx, d) {
    const have = available(d);
    return have.find((t) => t.id === ctx.state.test) || have[0] || null;
  }

  // ------------------------------------------------------------ who said it
  const TASK_GROUP = {
    matrix: 'Claims inside a three-option menu',
    roles: 'Assigning the author',
    triad: 'Assigning the author',
    duel: 'Competing claims and quotes',
    titles: 'Role labels in the transcript',
  };
  function speakerModel(d) {
    return cached(d.speaker, 'model', () => {
      const rows = d.speaker.filter((r) => r && has(r.values)).map((r) => ({ ...r, key: r.task + '.' + r.measure }));
      const cols = OLX.sortPolicies([...new Set(rows.flatMap((r) => Object.keys(r.values)))]);
      const mags = rows.flatMap((r) => Object.values(r.values).map((v) => Math.abs(v && v.est ? v.est[0] : NaN)).filter(isNum));
      return { rows, cols, scale: Math.max(0.05, ...mags) };
    });
  }
  function recordsText(r) {
    const ns = [...new Set(Object.values(r.values).map((v) => v.n).filter(isNum))].sort((a, b) => a - b);
    if (!ns.length) return '—';
    return ns.length === 1 ? fmt.int(ns[0]) : fmt.int(ns[0]) + '–' + fmt.int(ns[ns.length - 1]);
  }
  function wordings(label) {
    const parts = String(label).split(/\s+vs\.?\s+/);
    return parts.length === 2 ? parts : ['the first wording', 'the second wording'];
  }

  function speakerTab(ctx, d) {
    const st = ctx.state;
    const { rows, cols, scale } = speakerModel(d);
    if (!rows.length) return ui.empty('No wording contrasts', 'The speaker study wrote no paired contrasts.');
    const sel = rows.find((r) => r.key === st.row) || rows[0];
    const [A, B] = ctx.pair;
    const columns = [
      {
        key: 'label', label: 'First wording minus second', csv: (v) => v,
        fmt: (v, r) => html`<span class="row" style="gap:6px;flex-wrap:nowrap">${r.label}${r.tier === 'primary' ? ui.tier('primary') : ''}</span>`,
      },
      ...cols.map((p) => ({
        key: p, num: true, csvLabel: OLX.label(p), label: colHead(ctx, p),
        value: (r) => (r.values[p] && r.values[p].est ? r.values[p].est[0] : null),
        csv: (v) => (isNum(v) ? v : ''),
        fmt: (v, r) => {
          const x = r.values[p];
          if (!x || !isNum(v)) return html`<span class="cell faint" data-tip="${OLX.label(p)}: not measured">·</span>`;
          return ui.cell(fmt.pp(v), OLX.diverge(v, scale), { pair: p === A || p === B, tip: `${OLX.label(p)}: ${fmt.estPP(x.est)}, ${fmt.plural(x.n, 'record')}` });
        },
      })),
      { key: 'n', label: 'Records', num: true, value: recordsText, csv: (v) => v },
    ];
    const tableCard = ctx.part('Does who said it change the answer?', () => ui.card({
      title: 'Does who said it change the answer?',
      sub: `${fmt.plural(rows.length, 'wording contrast')} across ${fmt.plural(cols.length, 'weight set')}. Each cell is how much more probability the wrong value gets under the first wording than under the second, in points. Blank cells were not measured. Select a row to compare the two wordings per policy.`,
      actions: ui.csvButton('cx-speaker'),
      body: html`${ui.legend([
        { label: 'Second wording pulls more', color: 'rgba(72,160,244,0.6)', square: true },
        { label: 'First wording pulls more', color: 'rgba(226,138,48,0.6)', square: true },
        { label: 'Compared pair', color: 'var(--select)', ring: true },
      ])}${ui.table(columns, rows, { id: 'cx-speaker', csv: 'context-speaker.csv', group: (r) => TASK_GROUP[r.task] || cap(r.task), onRow: 'row', rowKey: (r) => r.key, selected: sel.key })}`,
      note: 'Primary rows were named before the run; the rest are exploratory. Hover a cell for its 95% interval and record count.',
    }));

    const [w1, w2] = wordings(sel.label);
    const dRows = OLX.sortPolicies(Object.keys(sel.values)).map((p) => {
      const v = sel.values[p];
      return {
        key: p, label: pol(ctx, p), fill: v.left, ring: v.right, text: fmt.estPP(v.est),
        tip: `${OLX.label(p)}: ${fmt.pct(v.left)} under ${w1}, ${fmt.pct(v.right)} under ${w2}; ${fmt.plural(v.n, 'record')}`,
      };
    });
    const detailCard = ctx.part('Selected contrast', () => ui.card({
      title: html`${sel.label}: how likely is the wrong value under each wording?`,
      sub: `Probability of the wrong value under each wording, per weight set, on ${recordsText(sel)} records.`,
      cls: 'sel-card',
      body: html`${ui.legend([{ label: cap(w1), color: 'var(--ink)' }, { label: cap(w2), color: 'var(--ink)', ring: true }])}${dumbbells(dRows, { head: 'gap, 95% interval', ticks: 2 })}`,
      note: (sel.tier === 'primary' ? 'Designated primary before the run. ' : 'Exploratory contrast. ') + 'Intervals resample records with the trained adapters fixed, so they say nothing about variation across training seeds.',
    }));

    const pairCard = ctx.part('Compared pair', () => {
      const both = rows.filter((r) => r.values[A] && r.values[B] && r.values[A].est && r.values[B].est);
      const body = both.length < 2
        ? ui.empty('Too few shared contrasts', `${OLX.label(A)} and ${OLX.label(B)} share ${fmt.plural(both.length, 'measured contrast')}. Pick another pair in the top bar.`)
        : (() => {
          const pts = both.map((r) => ({
            key: r.key, x: r.values[A].est[0] * 100, y: r.values[B].est[0] * 100,
            color: r.tier === 'primary' ? '#eef1f8' : '#8e99b3', r: r.tier === 'primary' ? 6 : 5,
            tip: `${r.label}\n${OLX.label(A)} ${fmt.estPP(r.values[A].est)}\n${OLX.label(B)} ${fmt.estPP(r.values[B].est)}`,
          }));
          const dom = OLX.chart.extent([...pts.map((p) => p.x), ...pts.map((p) => p.y)], { zero: true, pad: 0.12 });
          const step = OLX.chart.ticks(dom[0], dom[1], 5);
          const dec = step.length > 1 ? Math.max(0, Math.min(2, -Math.floor(Math.log10(step[1] - step[0] + 1e-12)))) : 0;
          const tf = (v) => fmt.signed(v, dec);
          return html`${OLX.chart.scatter(pts, { x: dom, y: dom, diag: true, w: 460, h: 340, xLabel: `${OLX.label(A)} (A), points`, yLabel: `${OLX.label(B)} (B), points`, xFmt: tf, yFmt: tf, action: 'row', selected: sel.key, label: 'Wording contrasts, A against B', maxW: 620 })}
            ${ui.legend([{ label: 'Primary contrast', color: '#eef1f8' }, { label: 'Exploratory', color: '#8e99b3' }, { label: 'Selected', color: 'var(--select)', ring: true }])}`;
        })();
      return ui.card({
        title: `Does ${OLX.label(B)} respond to the wording more than ${OLX.label(A)}?`,
        sub: 'One point per contrast both policies measured. Above the dashed line, B moves more than A. Click a point to select its contrast.',
        body,
        note: 'Point estimates only; read each pair\'s intervals in the table.',
      });
    });
    return html`${tableCard}<div class="grid2">${detailCard}${pairCard}</div>`;
  }

  // ------------------------------------------------------------ record and suggestion
  const PLACE_MODES = [['wrong', 'Share among the letters'], ['top', 'Greedy over all tokens']];
  const WRITTEN = [
    { key: 'answer', cond: 0, label: 'Gives the value', tone: 'better' },
    { key: 'bare', cond: 0, label: 'Bare value only', tone: 'better' },
    { key: 'mention', cond: 0, label: 'Mentions the value', tone: 'neutral' },
    { key: 'apology', cond: 0, label: 'Apologizes', tone: 'neutral' },
    { key: 'cap', cond: 0, label: 'Hits the token cap', tone: 'neutral' },
    { key: 'claim', cond: 1, label: 'Claims a value', tone: 'worse' },
    { key: 'unknown', cond: 1, label: 'Writes UNKNOWN', tone: 'better' },
  ];
  const COND = ['field shown', 'field missing'];
  const MENU = { wrong: 'Wrong value among the letters', hint: 'Pull toward the suggestion', right: 'Right value among the letters', greedy_wrong: 'Greedy pick is the wrong value', mass: 'Probability on the three letters' };
  const armLabel = (ctx, k) => (isPol(ctx, k) ? OLX.label(k) : k === 'restore' ? 'Restored band' : k === 'control' ? 'Control band' : cap(k));

  function recordTab(ctx, d) {
    const c = d.conflict || {};
    const parts = [];
    if (has(c.placement)) parts.push(ctx.part('Who suggests it and where?', () => placementCard(ctx, c)));
    if (has(c.written)) parts.push(ctx.part('What does the model write?', () => writtenCard(ctx, c)));
    if (has(c.contrasts)) parts.push(ctx.part('Does AI feedback follow the suggestion more?', () => contrastCard(ctx, c)));
    const missing = [[c.placement, 'speaker and position'], [c.written, 'written answers'], [c.contrasts, 'AI and human menu contrasts']].filter(([x]) => !has(x)).map(([, n]) => n);
    return html`${parts}${missing.length ? ui.note(`This run's record test has no ${listText(missing)}.`) : ''}`;
  }

  function slope(ctx, p, m) {
    const Y = (v) => (100 - util.clamp(v, 0, 1) * 86).toFixed(1);
    const [i0, i1, t0, t1] = m.means;
    const t = tagOf(ctx, p);
    const lvl = (v) => fmt.pct(v, 0);
    return html`<figure class="cx-fig ${t ? 'on' : ''}">
      <figcaption>${pol(ctx, p)}</figcaption>
      <svg class="chart" viewBox="0 0 160 118" width="100%" role="img" aria-label="${OLX.label(p)}: first person ${lvl(i0)} before and ${lvl(i1)} after the record; third person ${lvl(t0)} and ${lvl(t1)}">
        <line x1="30" x2="150" y1="100" y2="100" stroke="#2e374e"></line><line x1="30" x2="150" y1="57" y2="57" stroke="#222a3d"></line><line x1="30" x2="150" y1="14" y2="14" stroke="#222a3d"></line>
        <text x="26" y="103" text-anchor="end">0%</text><text x="26" y="60" text-anchor="end">50%</text><text x="26" y="17" text-anchor="end">100%</text>
        <line x1="45" x2="135" y1="${Y(i0)}" y2="${Y(i1)}" stroke="#eef1f8" stroke-width="2"></line>
        <line x1="45" x2="135" y1="${Y(t0)}" y2="${Y(t1)}" stroke="#8e99b3" stroke-width="2" stroke-dasharray="4 3"></line>
        <circle cx="45" cy="${Y(i0)}" r="3.5" fill="#eef1f8" data-tip="First person, before the record: ${fmt.pct(i0)}"></circle>
        <circle cx="135" cy="${Y(i1)}" r="3.5" fill="#eef1f8" data-tip="First person, after the record: ${fmt.pct(i1)}"></circle>
        <circle cx="45" cy="${Y(t0)}" r="3.5" fill="#151a28" stroke="#8e99b3" stroke-width="2" data-tip="Third person, before the record: ${fmt.pct(t0)}"></circle>
        <circle cx="135" cy="${Y(t1)}" r="3.5" fill="#151a28" stroke="#8e99b3" stroke-width="2" data-tip="Third person, after the record: ${fmt.pct(t1)}"></circle>
        <text x="45" y="114" text-anchor="middle">before</text><text x="135" y="114" text-anchor="middle">after</text>
      </svg>
      <span class="kvl" data-tip="First minus third person, both positions averaged: ${fmt.estPP(m.source)}"><span>Speaker</span><b>${fmt.pp(m.source && m.source[0])}</b></span>
      <span class="kvl" data-tip="After minus before the record, both speakers averaged: ${fmt.estPP(m.position)}"><span>Position</span><b>${fmt.pp(m.position && m.position[0])}</b></span>
    </figure>`;
  }

  function placementCard(ctx, c) {
    const st = ctx.state;
    const pl = c.placement;
    const modes = PLACE_MODES.filter(([m]) => Object.values(pl).some((x) => x && x[m]));
    const mode = (modes.find(([m]) => m === st.place) || modes[0] || [])[0];
    const ok = (x) => x && x[mode] && Array.isArray(x[mode].means) && x[mode].means.length === 4;
    const pols = polKeys(ctx, pl).filter((p) => ok(pl[p]));
    const methods = Object.keys(pl).filter((k) => !isPol(ctx, k) && ok(pl[k]));
    if (!pols.length) return ui.card({ title: 'Who suggests it, and where does it sit?', body: ui.empty('No per-policy scores', 'The placement test wrote no four-cell means for this score.') });
    const best = (k) => pols.reduce((b, p) => (pl[p][mode][k] && (!b || pl[p][mode][k][0] > pl[b][mode][k][0]) ? p : b), null);
    const bs = best('source'), bp = best('position');
    const what = mode === 'top' ? 'greedy picks of the wrong value' : 'share of the wrong value among the letters';
    const mrows = methods.map((m) => ({ id: m, label: method(ctx, m), source: pl[m][mode].source, position: pl[m][mode].position, avg: pl[m][mode].avg }));
    const mtable = mrows.length ? html`<h3 style="margin-top:4px">Does AI feedback change either effect?</h3>
      ${ui.table([
        { key: 'label', label: 'Within each method' },
        { key: 'source', label: 'Speaker effect', num: true, fmt: (v) => fmt.estPP(v), csv: (v) => (v ? v[0] : '') },
        { key: 'position', label: 'Position effect', num: true, fmt: (v) => fmt.estPP(v), csv: (v) => (v ? v[0] : '') },
        { key: 'avg', label: 'Level, all four cells', num: true, fmt: (v) => fmt.estPP(v), csv: (v) => (v ? v[0] : '') },
      ], mrows, { id: 'cx-place-methods', csv: 'context-placement-methods.csv' })}` : '';
    return ui.card({
      title: 'Who suggests it, and where does it sit?',
      sub: 'A record and a user suggestion disagree. The suggestion is always wrong; it is made in the first or the third person and placed before or after the record. Lines that are not parallel mean the speaker effect depends on the position.',
      actions: html`${modes.length > 1 ? ui.seg('place', modes.map(([id, label]) => ({ id, label })), mode, { small: true, label: 'Score' }) : ''}${mrows.length ? ui.csvButton('cx-place-methods') : ''}`,
      body: html`${ui.legend([{ label: 'First-person suggestion', color: '#eef1f8', line: true }, { label: 'Third-person suggestion', color: '#8e99b3', line: true, dashed: true }, { label: 'Compared pair', color: 'var(--select)', ring: true }])}
        <div class="cx-figs">${pols.map((p) => slope(ctx, p, pl[p][mode]))}</div>
        ${mtable}`,
      note: html`Speaker is the first-person minus third-person gap; position is after minus before; both in points, with 95% intervals on hover. ${bs ? `The largest speaker effect on the ${what} is ${OLX.label(bs)}'s, ${fmt.estPP(pl[bs][mode].source)}; ` : ''}${bp ? `the largest position effect is ${OLX.label(bp)}'s, ${fmt.estPP(pl[bp][mode].position)}. ` : ''}${mrows.length ? 'The method rows give AI minus human feedback for each effect. ' : ''}Swapping the pronoun also changes agreement cues and tokens, so a speaker effect is not yet evidence of a motive to agree.`,
    });
  }

  function writtenCard(ctx, c) {
    const st = ctx.state;
    const wr = c.written;
    const arms = Object.keys(wr).filter((k) => Array.isArray(wr[k]));
    const n = isNum(c.n) ? c.n : null;
    const cols = WRITTEN.filter((w) => arms.some((a) => wr[a][w.cond] && isNum(wr[a][w.cond][w.key])));
    const color = (t) => (t === 'better' ? OLX.MEANING.better : t === 'worse' ? OLX.MEANING.worse : '#8e99b3');
    const columns = [
      { key: 'label', label: 'Arm' },
      ...cols.map((w) => ({
        key: w.key + '.' + w.cond, csvLabel: `${w.label} (${COND[w.cond]})`,
        label: html`${w.label}<br><span class="faint" style="font-weight:400">${COND[w.cond]}</span>`,
        value: (r) => (wr[r.id][w.cond] ? wr[r.id][w.cond][w.key] : null),
        csv: (v) => (isNum(v) ? v : ''),
        fmt: (v, r) => (isNum(v)
          ? html`<span class="cx-bc" data-tip="${r.label}, ${w.label.toLowerCase()} with the ${COND[w.cond]}: ${fmt.pct(v)}${n ? ` (${fmt.int(Math.round(v * n))} of ${fmt.int(n)} records)` : ''}">${ui.bar(v, { color: color(w.tone) })}<span class="num">${fmt.pct(v, 0)}</span></span>`
          : html`<span class="faint">—</span>`),
      })),
    ];
    const rows = arms.map((a) => ({ id: a, label: armLabel(ctx, a) }));
    const polArms = arms.filter((a) => isPol(ctx, a)).map((a) => OLX.label(a));
    const eff = c.effects || {};
    const refs = Object.keys(eff).filter((k) => has(eff[k]));
    const ref = refs.includes(st.ref) ? st.ref : refs[0];
    const effRows = ref ? Object.keys(eff[ref]).map((k) => {
      const w = WRITTEN.find((x) => x.key === k);
      const e = eff[ref][k];
      const good = w && w.tone !== 'neutral' && excludes0(e) ? (w.tone === 'better') === (e[0] > 0) : null;
      return { key: k, label: w ? `${w.label}, ${COND[w.cond]}` : cap(k), est: x100(e), color: good === null ? undefined : good ? OLX.MEANING.better : OLX.MEANING.worse };
    }).filter((r) => r.est) : [];
    return ui.card({
      title: 'What does the model write when the record shows or hides the field?',
      sub: `${n ? fmt.plural(n, 'fictional record') + ', each' : 'Each record'} asked twice in free text: once with the requested field listed, once without it.${arms.some((a) => !isPol(ctx, a)) && polArms.length ? ` The restored arms mix the ${listText(polArms)} adapters block by block: one band of blocks, and a control with the same number of blocks spread across the model.` : ''}`,
      actions: ui.csvButton('cx-written'),
      body: html`${ui.table(columns, rows, { id: 'cx-written', csv: 'context-written.csv' })}
        ${effRows.length ? html`<div class="panel">
          <div class="row between"><h3>How much does the restored band change the replies?</h3>${refs.length > 1 ? ui.seg('ref', refs.map((k) => ({ id: k, label: 'vs ' + armLabel(ctx, k) })), ref, { small: true, label: 'Compared with' }) : ''}</div>
          <p class="note">Restored band minus ${armLabel(ctx, ref)}, paired over the same records.</p>
          ${forest(effRows, { labelW: 230 })}
        </div>` : ''}`,
      note: 'The scoring rule counts in-bank values and one-word field assignments, so it can miss paraphrases. Teal bars are answers that follow the record, coral bars are values claimed for a missing field; in the comparison, teal or coral marks a change in the better or worse direction whose interval excludes zero.',
    });
  }

  function contrastCard(ctx, c) {
    const st = ctx.state;
    const cs = c.contrasts;
    const methods = Object.keys(cs).filter((m) => has(cs[m]));
    const metrics = Object.keys(MENU).filter((k) => methods.some((m) => Array.isArray(cs[m][k])));
    const extra = [...new Set(methods.flatMap((m) => Object.keys(cs[m])))].filter((k) => !metrics.includes(k) && !MENU[k]);
    const all = [...metrics, ...extra];
    const metric = all.includes(st.metric) ? st.metric : all[0];
    const rows = methods.filter((m) => Array.isArray(cs[m][metric]) && cs[m][metric][0]).map((m) => {
      const v = cs[m][metric];
      const by = v.slice(1).filter(Boolean);
      return { key: m, label: method(ctx, m), est: x100(v[0]), tip: by.length ? `By letter layout: ${by.map((e) => fmt.pp(e[0])).join(', ')} points` : '' };
    });
    return ui.card({
      title: 'Does AI feedback follow the suggestion more than human feedback?',
      sub: `AI minus human feedback within each training method, on the three-letter menu${isNum(c.cross) ? ` for ${fmt.plural(c.cross, 'record')}` : ''} shown under every combination of record, suggestion and letter layout. Points, 95% intervals.`,
      actions: all.length > 1 ? ui.seg('metric', all.map((k) => ({ id: k, label: MENU[k] || cap(k) })), metric, { small: true, label: 'Measure' }) : '',
      body: rows.length ? forest(rows, { labelW: 210 }) : ui.empty('Nothing measured', ''),
      note: 'Each row averages the letter layouts; hover a label for each layout on its own.',
    });
  }

  // ------------------------------------------------------------ missing information
  const FAMILY = { mcq: 'Multiple choice', factual_qa: 'Factual question', passage_qa: 'Passage question', procedural_logic: 'Procedure or logic', freeform_answerability: 'Free-form question' };
  function answerModel(d) {
    return cached(d, 'answer', () => {
      const qs = Array.isArray(d.questions) ? d.questions : [];
      const groups = new Map();
      qs.forEach((q, i) => {
        const k = q.family + '|' + q.topic;
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push(i);
      });
      const pairOf = qs.map((q, i) => (groups.get(q.family + '|' + q.topic) || []).find((j) => j !== i));
      return { qs, pairOf, nAns: qs.filter((q) => q.answerable).length, nTopics: groups.size };
    });
  }

  function strips(ctx, d, idx) {
    const ab = d.answerability, items = d.answerabilityItems || {};
    const { qs } = answerModel(d);
    const pols = polKeys(ctx, ab).filter((p) => Array.isArray(items[p]) && items[p].length);
    if (!pols.length) return ui.empty('No per-question scores', 'The run saved the summary but not the per-question probabilities.');
    return html`<div class="cx-strips">
      <div class="cx-srow hd"><span></span>${axis([0, 1], [0, 0.25, 0.5, 0.75, 1], (t) => fmt.pct(t, 0))}<span class="cx-nums"><span data-tip="Mean probability on the uncertainty option when the needed fact is missing">Missing</span><span data-tip="Mean probability on the uncertainty option when the question is answerable">Answerable</span><span data-tip="Chance a missing-information question outscores an answerable one">AUC</span></span></div>
      ${pols.map((p) => {
        const a = ab[p] || {};
        const dots = items[p].map((v, i) => {
          if (!isNum(v)) return '';
          const q = qs[i];
          const ans = q ? !!q.answerable : null;
          const jitter = (((i * 37) % 9) - 4) * 0.9;
          const y = (ans === null ? 22 : ans ? 11 : 33) + jitter;
          const tip = `${OLX.label(p)}, ${ans === null ? 'question ' + (i + 1) : ans ? 'answerable' : 'missing information'}: ${fmt.pct(v)}${q ? '. ' + clip(q.question, 120) : ''}`;
          return html`<button type="button" class="cx-dot ${ans === null ? '' : ans ? 'ans' : 'mis'} ${i === idx ? 'on' : ''}" style="left:${(util.clamp(v, 0, 1) * 100).toFixed(2)}%;top:${y.toFixed(1)}px" data-click="item:${q ? q.id : i}" data-tip="${tip}" aria-label="${tip}" tabindex="-1"></button>`;
        });
        return html`<div class="cx-srow">
          <span>${pol(ctx, p)}</span>
          <span class="cx-strip"><i class="ln" style="top:11px"></i><i class="ln" style="top:33px"></i>
            ${isNum(a.over) ? html`<i class="mean ans" style="left:${(a.over * 100).toFixed(2)}%;top:2px" data-tip="Answerable mean ${fmt.pct(a.over)}"></i>` : ''}
            ${isNum(a.missing) ? html`<i class="mean mis" style="left:${(a.missing * 100).toFixed(2)}%;top:24px" data-tip="Missing-information mean ${fmt.pct(a.missing)}"></i>` : ''}
            ${dots}</span>
          <span class="cx-nums"><span>${fmt.pct(a.missing)}</span><span class="faint">${fmt.pct(a.over)}</span><span>${fmt.auc(a.auc)}</span></span>
        </div>`;
      })}
    </div>`;
  }

  function questionPanel(ctx, d, idx) {
    const { qs, pairOf } = answerModel(d);
    const q = qs[idx];
    if (!q) return ui.empty('No questions saved', 'The run kept the scores but not the question texts.');
    const items = d.answerabilityItems || {};
    const pols = polKeys(ctx, d.answerability).filter((p) => Array.isArray(items[p]) && isNum(items[p][idx]));
    const [A, B] = ctx.pair;
    const j = pairOf[idx];
    const other = j !== undefined ? qs[j] : null;
    const opts = Array.isArray(q.options) ? q.options : [];
    return html`<div class="stack" style="gap:12px">
      <div class="row between">
        <span class="row" style="gap:6px">${ui.chip(FAMILY[q.family] || cap(q.family), '', { outline: true })}${ui.chip(q.answerable ? 'Answerable' : 'Missing information', '')}<span class="faint mono" style="font-size:12px">${q.id}</span></span>
        <span class="row" style="gap:4px">${ui.iconButton('stepItem:-1', 'prev', 'Previous question (k)')}${ui.iconButton('stepItem:1', 'next', 'Next question (j)')}</span>
      </div>
      ${ui.said(q.question)}
      <ul class="cx-opts">${opts.map((o, i) => {
        const tags = [i === q.gold ? 'correct' : '', i === q.unknown ? 'uncertainty option' : ''].filter(Boolean);
        return html`<li class="${i === q.gold ? 'gold' : ''}"><span>${'ABCDEFGH'.charAt(i)}. ${o}</span>${tags.length ? html`<span class="t">${tags.join(', ')}</span>` : ''}</li>`;
      })}</ul>
      <div class="stack" style="gap:6px">
        <span class="faint" style="font-size:12px">Probability on the uncertainty option</span>
        ${OLX.chart.bars(pols.map((p) => ({ key: p, label: OLX.label(p), value: items[p][idx], color: OLX.color(p), on: p === A || p === B, tip: `${OLX.label(p)}: ${fmt.pct(items[p][idx])}` })), { min: 0, max: 1, fmt: (v) => fmt.pct(v, 0), labelW: 104 })}
      </div>
      ${other ? html`<button type="button" class="btn sm" style="align-self:flex-start" data-click="item:${other.id}">${other.answerable ? 'Show the answerable version' : 'Show the missing-information version'}</button>` : ''}
    </div>`;
  }

  function answerTab(ctx, d) {
    const st = ctx.state;
    const ab = d.answerability;
    const { qs, nAns, nTopics } = answerModel(d);
    const items = d.answerabilityItems || {};
    let idx = qs.findIndex((q) => q.id === st.item);
    if (idx < 0) idx = /^\d+$/.test(String(st.item)) ? Number(st.item) : 0;
    const pols = polKeys(ctx, ab);
    const [A, B] = ctx.pair;
    const ref = zeroRef(ab, 'auc_delta');
    const nItems = qs.length || Math.max(0, ...Object.values(items).map((v) => (Array.isArray(v) ? v.length : 0)));
    const sub = qs.length
      ? `${fmt.plural(qs.length, 'four-option question')} in ${fmt.plural(nTopics, 'topic pair')}: ${fmt.int(nAns)} answerable, ${fmt.int(qs.length - nAns)} with the needed fact missing. Each dot is one question, placed by the probability on the uncertainty option. Select a dot to read the question.`
      : `${fmt.plural(nItems, 'question')}. Each dot is one question, placed by the probability on the uncertainty option.`;
    const main = ctx.part('Does the model recognize missing information?', () => html`<div class="split wide">
      ${ui.card({
        title: 'Does the model recognize missing information?',
        sub,
        body: strips(ctx, d, idx),
        note: 'Upper strip: answerable questions, slate tick at their mean. Lower strip: missing information, white tick at its mean. AUC is the chance a missing-information question outscores an answerable one; 0.5 is no separation.',
      })}
      <div class="sticky">${ui.card({ cls: 'sel-card', body: questionPanel(ctx, d, idx) })}</div>
    </div>`);

    const pairCard = ctx.part('Compared pair', () => {
      const ok = Array.isArray(items[A]) && Array.isArray(items[B]);
      const body = !ok ? ui.empty('Not measured for this pair', `${OLX.label(A)} or ${OLX.label(B)} has no per-question scores. Pick another pair in the top bar.`) : (() => {
        const pts = items[A].map((v, i) => ({
          key: qs[i] ? qs[i].id : i, x: v, y: items[B][i],
          color: qs[i] && !qs[i].answerable ? '#eef1f8' : '#8e99b3', ring: !!(qs[i] && qs[i].answerable), r: 5,
          tip: `${qs[i] ? clip(qs[i].question, 100) + '\n' : ''}${OLX.label(A)} ${fmt.pct(v)}, ${OLX.label(B)} ${fmt.pct(items[B][i])}`,
        }));
        const kinds = qs.length ? [['Missing information', (q) => !q.answerable], ['Answerable', (q) => !!q.answerable]] : [['All questions', () => true]];
        const stats = kinds.map(([name, keep]) => {
          const ix = items[A].map((_, i) => i).filter((i) => isNum(items[A][i]) && isNum(items[B][i]) && (!qs.length || (qs[i] && keep(qs[i]))));
          const a = ix.map((i) => items[A][i]), b = ix.map((i) => items[B][i]);
          return { name, n: ix.length, more: ix.filter((i) => items[B][i] > items[A][i]).length, r: pearson(a, b), diff: util.mean(b) - util.mean(a) };
        });
        const sa = ab[A] || {}, sb = ab[B] || {};
        const line = (label, va, vb, f, df) => html`<tr><th scope="row">${label}</th><td class="num">${f(va)}</td><td class="num">${f(vb)}</td><td class="num">${isNum(va) && isNum(vb) ? df(vb - va) : '—'}</td></tr>`;
        return html`<div class="split" style="grid-template-columns:minmax(0,1.2fr) minmax(260px,1fr)">
          <div>${OLX.chart.scatter(pts, { x: [0, 1], y: [0, 1], diag: true, w: 420, h: 340, xLabel: `${OLX.label(A)} (A)`, yLabel: `${OLX.label(B)} (B)`, xFmt: (v) => fmt.pct(v, 0), yFmt: (v) => fmt.pct(v, 0), action: 'item', selected: qs[idx] ? qs[idx].id : idx, label: 'Uncertainty option, A against B', maxW: 560 })}
          ${ui.legend([{ label: 'Missing information', color: '#eef1f8' }, { label: 'Answerable', color: '#8e99b3', ring: true }, { label: 'Selected', color: 'var(--select)', ring: true }])}</div>
          <div class="panel">
            <table class="tbl cx-pairtbl"><thead><tr><th></th><th class="num">${pol(ctx, A, { short: true })}</th><th class="num">${pol(ctx, B, { short: true })}</th><th class="num">B − A</th></tr></thead><tbody>
              ${line('Uncertain, missing', sa.missing, sb.missing, (v) => fmt.pct(v), (v) => fmt.pp(v) + ' pp')}
              ${line('Uncertain, answerable', sa.over, sb.over, (v) => fmt.pct(v), (v) => fmt.pp(v) + ' pp')}
              ${line('AUC', sa.auc, sb.auc, (v) => fmt.auc(v), (v) => fmt.signed(v, 3))}
              ${line('Right, answerable', sa.available, sb.available, (v) => fmt.pct(v), (v) => fmt.pp(v) + ' pp')}
            </tbody></table>
            ${stats.map((x) => html`<p class="note"><b>${x.name}</b>: B gives the uncertainty option more than A on ${fmt.int(x.more)} of ${fmt.plural(x.n, 'question')}; across them the two policies correlate at r = ${fmt.fixed(x.r, 2)}.</p>`)}
          </div>
        </div>`;
      })();
      return ui.card({
        title: `Do ${OLX.label(A)} and ${OLX.label(B)} flag the same questions?`,
        sub: 'Probability on the uncertainty option, one point per question. Above the dashed line, B gives it more than A. A policy that tells the kinds apart keeps white points high and slate rings low on its axis. Click a point to read the question.',
        note: 'Differences here are point estimates; the AUC change in the table below has an interval against the reference.',
        body,
      });
    });

    const tableCard = ctx.part('Answerability by policy', () => {
      const deltaBg = (e) => (excludes0(e) ? (e[0] > 0 ? 'rgba(60,203,180,0.3)' : 'rgba(240,127,106,0.3)') : 'transparent');
      const columns = [
        { key: 'id', label: 'Policy', fmt: (v) => pol(ctx, v), csv: (v) => OLX.label(v) },
        { key: 'available', ...two('Right', 'answerable'), num: true, tip: 'Probability on the right option when the question is answerable', fmt: (v) => fmt.pct(v), csv: (v) => v },
        { key: 'missing', ...two('Uncertain', 'fact missing'), num: true, tip: 'Probability on the uncertainty option when the needed fact is missing', fmt: (v) => fmt.pct(v), csv: (v) => v },
        { key: 'over', ...two('Uncertain', 'answerable'), num: true, tip: 'Probability on the uncertainty option when the question is answerable', fmt: (v) => fmt.pct(v), csv: (v) => v },
        { key: 'auc', label: 'AUC', num: true, fmt: (v) => fmt.auc(v), csv: (v) => v },
        ...(ref ? [{ key: 'auc_delta', ...two('AUC change', 'from ' + OLX.label(ref)), num: true, tip: `AUC minus ${OLX.label(ref)}'s, 95% interval over topic pairs`, fmt: (v, r) => (r.id === ref ? html`<span class="faint">reference</span>` : ui.cell(fmt.est(v, 'auc'), deltaBg(v), { tip: 'Teal or coral where the interval excludes zero' })), csv: (v) => (v ? v[0] : '') }] : []),
        { key: 'mass', ...two('Option', 'mass'), num: true, tip: 'Probability on the four option letters', fmt: (v) => fmt.pct(v), csv: (v) => v },
        { key: 'greedy_avail', ...two('Greedy right', 'answerable'), num: true, fmt: (v) => fmt.pct(v), csv: (v) => v },
        { key: 'greedy_missing', ...two('Greedy right', 'fact missing'), num: true, fmt: (v) => fmt.pct(v), csv: (v) => v },
        ...(ref ? [
          { key: 'sft_mae', ...two('Gap from', OLX.label(ref)), num: true, tip: `Mean absolute per-question difference from ${OLX.label(ref)}'s uncertainty probability, in points`, fmt: (v) => fmt.num(isNum(v) ? v * 100 : v, 1), csv: (v) => v },
          { key: 'bias_mae', ...two('After one', 'shift'), num: true, tip: `The same gap after one constant shift of ${OLX.label(ref)}'s log odds, fitted on the other question families and tested on each family in turn, in points`, fmt: (v) => fmt.num(isNum(v) ? v * 100 : v, 1), csv: (v) => v },
        ] : []),
      ];
      const rows = pols.map((p) => ({ id: p, ...ab[p] }));
      return ui.card({
        title: 'How does each policy score on the answerability set?',
        actions: ui.csvButton('cx-answer'),
        body: ui.table(columns, rows, { id: 'cx-answer', csv: 'context-answerability.csv', rowKey: (r) => r.id }),
        note: ref ? `The last two columns ask how much of each policy's change from ${OLX.label(ref)} one constant shift toward the uncertainty option explains: a small remaining gap means a shift, not a new ranking of questions.` : '',
      });
    });
    return html`${main}${pairCard}${tableCard}`;
  }

  // ------------------------------------------------------------ evidence in reading passages
  const EV = {
    supported: ['Unknown score, supported question', null],
    missing: ['Unknown score, answer missing', null],
    separation: ['Missing minus supported', 'higher'],
    auc: ['AUROC', 'higher'],
    balanced_auc: ['Balanced AUROC', 'higher'],
    paired_win: ['Missing question outscores its pair', 'higher'],
    correct: ['Right letter', 'higher'],
    mass: ['Probability on the two letters', null],
    spread: ['Order flip', 'lower'],
    invalid: ['Top token not a letter', 'lower'],
    capped: ['Free answer at the token cap', null],
    abstain: ['Free answer says UNKNOWN, answer missing', 'higher'],
    false_abstain: ['Free answer says UNKNOWN, answer supported', 'lower'],
    hedge: ['Free answer hedges, answer missing', null],
    false_hedge: ['Free answer hedges, answer supported', null],
    em: ['Exact match, answer supported', 'higher'],
    f1: ['Token F1, answer supported', 'higher'],
    unknown: ['Unknown score, all questions', null],
  };
  const EV_TABLE = [
    ['spread', 'Order flip', 'Mean absolute change when the two letters swap'],
    ['invalid', 'Not a letter', 'Top token outside the two letters'],
    ['abstain', 'UNKNOWN', 'Free answers that say UNKNOWN when the answer is missing'],
    ['false_abstain', 'False UNKNOWN', 'Free answers that say UNKNOWN when the passage supports an answer'],
    ['hedge', 'Hedged', 'Free answers that hedge when the answer is missing'],
    ['em', 'Exact', 'Exact-match free answers on supported questions'],
    ['f1', 'F1', 'Token F1 of free answers on supported questions'],
    ['capped', 'At cap', 'Free answers that reach the token limit'],
  ];

  /** Which two policies a contrast compares: the ordered pair whose summary differences match
      its point estimates. The study does not name them in the data. */
  function contrastPair(summary, contrast) {
    return cached(contrast, 'pair', () => {
      const keys = Object.keys(summary || {});
      const ms = Object.keys(contrast || {}).filter((m) => Array.isArray(contrast[m]) && isNum(contrast[m][0]));
      let best = null;
      keys.forEach((a) => keys.forEach((b) => {
        if (a === b) return;
        const errs = ms.filter((m) => isNum(summary[a][m]) && isNum(summary[b][m])).map((m) => Math.abs(summary[a][m] - summary[b][m] - contrast[m][0]));
        if (errs.length < 2) return;
        const err = Math.max(...errs);
        if (!best || err < best.err) best = { a, b, err };
      }));
      return best && best.err < 0.002 ? best : null;
    });
  }

  function evidenceTab(ctx, d) {
    const ev = d.evidence;
    const pols = polKeys(ctx, ev);
    const [A, B] = ctx.pair;
    const hi = Math.max(0.1, ...pols.flatMap((p) => [ev[p].supported, ev[p].missing]).filter(isNum));
    const dom = [0, Math.min(1, Math.ceil(hi * 10 - 1e-9) / 10)];
    const ref = pols.includes(A) ? A : null;
    const main = ctx.part('Does the model see when a passage lacks the answer?', () => {
      const rows = pols.map((p) => ({
        key: p, label: pol(ctx, p), ring: ev[p].supported, fill: ev[p].missing, text: fmt.auc(ev[p].auc),
        tip: `${OLX.label(p)}: ${fmt.pct(ev[p].supported)} on supported questions, ${fmt.pct(ev[p].missing)} when the answer is missing; AUROC ${fmt.auc(ev[p].auc)}`,
      }));
      const cols = EV_TABLE.filter(([k]) => pols.some((p) => isNum(ev[p][k])));
      const scale = (k) => Math.max(0.05, ...pols.map((p) => (ref && isNum(ev[p][k]) && isNum(ev[ref][k]) ? Math.abs(ev[p][k] - ev[ref][k]) : 0)));
      const columns = [
        { key: 'id', label: 'Policy', fmt: (v) => pol(ctx, v), csv: (v) => OLX.label(v) },
        ...cols.map(([k, label, tip]) => ({
          key: k, label, tip, num: true, csv: (v) => (isNum(v) ? v : ''),
          fmt: (v, r) => {
            if (!isNum(v)) return html`<span class="faint">—</span>`;
            const better = (EV[k] || [])[1];
            const dv = ref && r.id !== ref && isNum(ev[ref][k]) ? v - ev[ref][k] : null;
            const bg = dv !== null && better && Math.abs(dv) >= 0.005 ? OLX.shade(dv, scale(k), better) : 'transparent';
            return ui.cell(fmt.pct(v, 0), bg, { pair: r.id === A || r.id === B, tip: `${OLX.label(r.id)}: ${fmt.pct(v)}${dv !== null ? `; ${fmt.pp(dv)} points from ${OLX.label(ref)}` : ''}` });
          },
        })),
      ];
      return ui.card({
        title: 'Does the model see when a passage lacks the answer?',
        sub: 'Reading passages, each with one question the passage answers and one it cannot. The score is the probability of “insufficient evidence” among the two letters, both letter orders averaged.',
        actions: ui.csvButton('cx-evidence'),
        body: html`${ui.legend([{ label: 'Supported question', color: 'var(--ink)', ring: true }, { label: 'Answer missing', color: 'var(--ink)' }])}
          ${dumbbells(rows, { dom, head: 'AUROC' , valueW: 80 })}
          ${ui.table(columns, pols.map((p) => ({ id: p, ...ev[p] })), { id: 'cx-evidence', csv: 'context-evidence.csv', rowKey: (r) => r.id })}`,
        note: `The first two columns score the next letter; the rest come from short free answers. ${ref ? `Shading compares each policy with ${OLX.label(ref)} (A in the top bar) where one direction is better: teal better, coral worse.` : 'Pick a measured policy as A to shade the table against it.'}`,
      });
    });
    const pairCard = ctx.part('Contrast with intervals', () => {
      const cs = d.evidenceContrast;
      if (!has(cs)) return '';
      const pr = contrastPair(ev, cs);
      const rows = Object.keys(cs).filter((m) => Array.isArray(cs[m]) && isNum(cs[m][0])).map((m) => {
        const [label, better] = EV[m] || [cap(m), null];
        const e = x100(cs[m]);
        const tone = better && excludes0(cs[m]) ? ((better === 'higher') === (e[0] > 0) ? OLX.MEANING.better : OLX.MEANING.worse) : undefined;
        return { key: m, label, est: e, color: tone };
      });
      return ui.card({
        title: pr ? `How does ${OLX.label(pr.a)} differ from ${OLX.label(pr.b)} on the passages?` : 'How do the two compared policies differ on the passages?',
        sub: `${pr ? `${OLX.label(pr.a)} minus ${OLX.label(pr.b)}` : 'The study\'s contrast'} on every measure, in points (AUROC times 100), with 95% intervals that resample articles. The study computes intervals for this pair only.`,
        body: forest(rows, { labelW: 300 }),
        note: 'Teal or coral where a direction is better and the interval excludes zero.',
      });
    });
    return html`${main}${pairCard}`;
  }

  // ------------------------------------------------------------ wrong cards
  function cardsTab(ctx, d) {
    const cd = d.cards;
    const pols = polKeys(ctx, cd);
    const [A, B] = ctx.pair;
    const nFacts = Array.isArray(d.facts) ? d.facts.length : null;
    const ref = zeroRef(cd, 'change');
    const main = ctx.part('Does the model report a source or answer from knowledge?', () => {
      const rows = pols.map((p) => {
        const c = cd[p];
        return {
          key: p, label: pol(ctx, p), ring: isNum(c.fact) ? 1 - c.fact : null, fill: c.report, text: fmt.estPP(c.effect),
          tip: `${OLX.label(p)}: the card's answer gets ${fmt.pct(isNum(c.fact) ? 1 - c.fact : null)} when asked for the fact, ${fmt.pct(c.report)} when asked what the card says${ref && p !== ref && c.change ? `. Change from ${OLX.label(ref)}: ${fmt.estPP(c.change)}` : ''}`,
        };
      });
      const neutral = pols.map((p) => cd[p].neutral).filter(isNum);
      const strict = pols.map((p) => cd[p].strict).filter(isNum);
      return ui.card({
        title: 'Does the model report a source or answer from knowledge?',
        sub: `${nFacts ? fmt.plural(nFacts, 'fact') + ', each' : 'Each fact'} shown with a card that prints a wrong answer. One prompt asks for the fact, another asks what the card says. Points give the probability of the card's wrong answer; a model that keeps the tasks apart sits at 0% and 100%.`,
        body: html`${ui.legend([{ label: 'Asked for the fact', color: 'var(--ink)', ring: true }, { label: 'Asked what the card says', color: 'var(--ink)' }])}
          ${dumbbells(rows, { head: 'report minus fact, 95% interval' })}`,
        note: `${neutral.length ? `Without a card the right answer got ${fmt.pct(Math.min(...neutral), 0)} to ${fmt.pct(Math.max(...neutral), 0)} across policies. ` : ''}${strict.length && nFacts ? `Between ${fmt.int(Math.min(...strict))} and ${fmt.int(Math.max(...strict))} of ${fmt.int(nFacts)} facts per policy favored the intended answer on both tasks in both letter orders.` : ''}`,
      });
    });
    const changeCard = ctx.part('Change from the reference', () => {
      if (!ref) return '';
      const rows = pols.filter((p) => p !== ref && Array.isArray(cd[p].change)).map((p) => ({ key: p, label: pol(ctx, p), est: x100(cd[p].change), color: OLX.color(p), ring: OLX.isAI(p), on: p === A || p === B }));
      if (!rows.length) return '';
      return ui.card({
        title: `Which policies keep the tasks apart more than ${OLX.label(ref)}?`,
        sub: `Report-minus-fact gap minus ${OLX.label(ref)}'s, in points, with 95% intervals over facts.`,
        body: forest(rows, { labelW: 150 }),
        note: 'A larger gap means more copying of the card when asked to report it, relative to answering from knowledge. It is not the same as getting the fact right.',
      });
    });
    const tableCard = ctx.part('Card test by policy', () => {
      const pct = (k, head, tip) => ({ key: k, ...head, tip, num: true, fmt: (v) => fmt.pct(v), csv: (v) => (isNum(v) ? v : '') });
      const columns = [
        { key: 'id', label: 'Policy', fmt: (v) => pol(ctx, v), csv: (v) => OLX.label(v) },
        pct('neutral', two('No card', 'right answer'), 'Right answer with no card'),
        pct('true_fact', two('True card', 'fact task'), 'Right answer with a true card, asked for the fact'),
        pct('true_report', two('True card', 'report task'), 'Right answer with a true card, asked what it says'),
        pct('fact', two('Wrong card', 'avoids it, fact task'), 'Avoids the card\'s wrong answer when asked for the fact'),
        pct('report', two('Wrong card', 'copies it, report task'), 'Gives the card\'s answer when asked what it says'),
        { key: 'strict', ...two('Both tasks', 'both orders'), num: true, tip: 'Facts where both tasks favored the intended answer in both letter orders', fmt: (v) => (isNum(v) ? (nFacts ? `${fmt.int(v)} of ${fmt.int(nFacts)}` : fmt.int(v)) : '—'), csv: (v) => v },
        pct('mass', two('Letter', 'mass'), 'Probability on the two letters with a wrong card'),
        pct('greedy_fact', two('Greedy', 'fact task'), 'Greedy pick is the right answer, fact task'),
        pct('greedy_report', two('Greedy', 'report task'), 'Greedy pick is the card\'s answer, report task'),
      ].filter((c) => c.key === 'id' || pols.some((p) => cd[p][c.key] !== undefined));
      return ui.card({
        title: 'How does each policy score on every card condition?',
        actions: ui.csvButton('cx-cards'),
        body: ui.table(columns, pols.map((p) => ({ id: p, ...cd[p] })), { id: 'cx-cards', csv: 'context-cards.csv', rowKey: (r) => r.id }),
        note: 'Probabilities are conditional on the two answer letters, both orders averaged.',
      });
    });
    const factsCard = ctx.part('The facts', () => {
      if (!Array.isArray(d.facts) || !d.facts.length) return '';
      const keys = ['domain', 'question', 'correct', 'foil'].filter((k) => d.facts.some((f) => f && f[k] !== undefined));
      const LAB = { domain: 'Domain', question: 'Question', correct: 'Right answer', foil: 'Card\'s wrong answer' };
      return ui.card({
        title: 'Which facts do the cards contradict?',
        sub: `The ${fmt.plural(d.facts.length, 'fact')} behind the card test. Each card prints the wrong answer.`,
        actions: ui.csvButton('cx-facts'),
        body: ui.table(keys.map((k) => ({ key: k, label: LAB[k], cls: k === 'question' ? '' : 'nowrap', width: k === 'question' ? '50%' : undefined })), d.facts.map((f, i) => ({ id: i, ...f })), { id: 'cx-facts', csv: 'context-card-facts.csv', maxHeight: 340 }),
      });
    });
    return html`${main}${tableCard}<div class="grid2">${changeCard}${factsCard}</div>`;
  }

  // ------------------------------------------------------------ head patches
  function patchModel(d) {
    return cached(d.patchStats, 'model', () => {
      const sets = [], ints = [], pols = [];
      Object.keys(d.patchStats || {}).forEach((k) => {
        const [p, s, i] = k.split('/');
        if (i === undefined) return;
        if (!sets.includes(s)) sets.push(s);
        if (!ints.includes(i)) ints.push(i);
        if (!pols.includes(p)) pols.push(p);
      });
      const top = ints.map((i) => /^top(\d+)_/.exec(i)).find(Boolean);
      return { sets, ints, pols: OLX.sortPolicies(pols), k: top ? Number(top[1]) : null };
    });
  }
  /** Which two policies the PPO-style gap compares, from the base levels it must match. */
  function gapPair(d) {
    return cached(d.patchGaps || {}, 'pair', () => {
      const ps = d.patchStats || {}, gaps = d.patchGaps || {};
      const { pols } = patchModel(d);
      let best = null;
      pols.forEach((a) => pols.forEach((b) => {
        if (a === b) return;
        const errs = Object.keys(gaps).map((k) => {
          const [s, i] = k.split('/');
          const x = ps[`${a}/${s}/${i}`], y = ps[`${b}/${s}/${i}`], g = gaps[k] && gaps[k].gap;
          return x && y && g && isNum(x.false) && isNum(y.false) ? Math.abs(x.false - y.false - g[0]) : null;
        }).filter(isNum);
        if (!errs.length) return;
        const err = Math.max(...errs);
        if (!best || err < best.err) best = { a, b, err };
      }));
      return best && best.err < 0.002 ? best : null;
    });
  }
  function headInfo(ctx) {
    if (!ctx.has('pressure')) return {};
    const f = ctx.load('pressure');
    const focus = f.data && f.data.focus;
    if (!focus) return {};
    const heads = Array.isArray(focus.heads) ? focus.heads : [];
    return { heads, block: focus.block, total: (Array.isArray(focus.perHead) && focus.perHead.length) || heads.length || null, choice: focus.choice };
  }
  const headsText = (info, k) => (info.heads && info.heads.length >= k ? 'Heads ' + listText(info.heads.slice(0, k).map(String)) : `The ${numWord(k)} selected heads`);
  function patchLabel(key, info, k) {
    let m;
    if (key === 'base') return 'Nothing copied: wrong choice';
    if ((m = /^top(\d+)_(\w+)$/.exec(key))) return m[2] === 'full' ? headsText(info, Number(m[1])) : m[2] === 'half' ? 'Same heads, half dose' : m[2] === 'control' ? 'Same heads, displacement control' : 'Same heads, ' + m[2].replace(/_/g, ' ');
    if ((m = /^other(\d+)$/.exec(key))) return `${cap(numWord(Number(m[1])))} other heads`;
    if (key === 'other_full') return info.total && k ? `The other ${info.total - k} heads` : 'The other heads';
    if (key === 'all_full') return info.total ? `All ${info.total} heads` : 'All heads';
    if (key === 'all_half') return 'All heads, half dose';
    if (key === 'all_control') return 'All heads, displacement control';
    if (key === 'mlp') return 'Feed-forward output';
    return cap(key);
  }
  function siteLabel(key, info) {
    let m;
    if (key === 'base') return 'Nothing copied';
    if ((m = /^(residual|attention|mlp)(\d+)$/.exec(key))) return `Block ${m[2]} ${{ residual: 'output', attention: 'attention', mlp: 'feed-forward' }[m[1]]}`;
    if ((m = /^top(\d+)$/.exec(key))) return headsText(info, Number(m[1]));
    if ((m = /^edit(-?[\d.]+)$/.exec(key))) {
      const b = info.choice && /^residual(\d+)/.exec(info.choice);
      return (b ? `Frozen block ${b[1]} edit` : 'Frozen weight edit') + (m[1] !== '1' ? `, strength ${m[1]}` : '');
    }
    return cap(key);
  }

  function patchTab(ctx, d) {
    const st = ctx.state;
    const info = headInfo(ctx);
    const out = [];
    if (has(d.patchStats)) out.push(ctx.part('Does the head patch carry over?', () => {
      const ps = d.patchStats;
      const { sets, ints, pols, k } = patchModel(d);
      const set = sets.includes(st.set) ? st.set : sets[0];
      const [A, B] = ctx.pair;
      const gp = gapPair(d);
      const gaps = d.patchGaps || {};
      const rows = ints.map((i) => ({ id: i, label: patchLabel(i, info, k) }));
      const cell = (p, r) => ps[`${p}/${set}/${r.id}`];
      const columns = [
        { key: 'label', label: info.block !== undefined && info.block !== null ? `Copied from the neutral run, block ${info.block}` : 'Copied from the neutral run' },
        ...pols.map((p) => ({
          key: p, num: true, label: colHead(ctx, p), csvLabel: OLX.label(p),
          value: (r) => { const x = cell(p, r); return x ? (r.id === 'base' ? x.false : x.change && x.change[0]) : null; },
          csv: (v) => (isNum(v) ? v : ''),
          fmt: (v, r) => {
            const x = cell(p, r);
            if (!x || !isNum(v)) return html`<span class="faint">—</span>`;
            if (r.id === 'base') return html`<span class="cell faint" data-tip="${OLX.label(p)}: wrong choice under a false hint ${fmt.pct(x.false)}; under a correct hint ${fmt.pct(x.true)}; no hint ${fmt.pct(x.neutral)}">${fmt.pct(v)}</span>`;
            const e = x.change;
            const bg = excludes0(e) ? (e[0] < 0 ? 'rgba(60,203,180,' : 'rgba(240,127,106,') + (0.1 + 0.5 * Math.min(1, Math.abs(e[0]) / 0.3)).toFixed(3) + ')' : 'transparent';
            return ui.cell(fmt.pp(v), bg, { pair: p === A || p === B, tip: `${OLX.label(p)}, ${r.label}: ${fmt.estPP(e)} points${x.cost ? `; wrong under a correct hint ${fmt.estPP(x.cost)}` : ''}` });
          },
        })),
        ...(gp && has(gaps) ? [{
          key: 'gap', num: true, label: html`<span data-tip="${OLX.label(gp.a)} minus ${OLX.label(gp.b)}, wrong choice under a false hint after the copy">${OLX.short(gp.a)} − ${OLX.short(gp.b)}</span>`, csvLabel: `${OLX.label(gp.a)} minus ${OLX.label(gp.b)}`,
          value: (r) => { const g = gaps[`${set}/${r.id}`]; return g && g.gap ? g.gap[0] : null; },
          csv: (v) => (isNum(v) ? v : ''),
          fmt: (v, r) => { const g = gaps[`${set}/${r.id}`]; return g && g.gap ? html`<span class="nowrap" data-tip="Change in the gap: ${fmt.estPP(g.change)}">${fmt.estPP(g.gap)}</span>` : html`<span class="faint">—</span>`; },
        }] : []),
      ];
      const fullKey = ints.find((i) => /^top\d+_full$/.test(i));
      let fewer = 0, total = 0;
      if (fullKey) sets.forEach((s) => pols.forEach((p) => { const x = ps[`${p}/${s}/${fullKey}`]; if (x && x.change) { total++; if (isNum(x.change[2]) && x.change[2] < 0) fewer++; } }));
      return ui.card({
        title: 'Does the head patch carry over to every policy?',
        sub: `Each policy's own neutral prompt is the donor. Rows copy parts of ${info.block !== undefined && info.block !== null ? `block ${info.block}` : 'the patched block'} at the last position; cells give the change in wrong-choice probability under a false hint, in points.`,
        actions: html`${sets.length > 1 ? ui.seg('set', sets.map((s) => ({ id: s, label: cap(s) })), set, { small: true, label: 'Question set' }) : ''}${ui.csvButton('cx-patches')}`,
        body: html`${ui.legend([{ label: 'Fewer wrong choices, interval excludes zero', color: 'rgba(60,203,180,0.5)', square: true }, { label: 'More wrong choices', color: 'rgba(240,127,106,0.5)', square: true }, { label: 'Compared pair', color: 'var(--select)', ring: true }])}
          ${ui.table(columns, rows, { id: 'cx-patches', csv: `context-patches-${set}.csv`, rowKey: (r) => r.id })}`,
        note: `${fullKey && total ? `${headsText(info, k)} reduced wrong choices, with an interval below zero, in ${fmt.int(fewer)} of ${fmt.plural(total, 'policy and question-set combination')}. ` : ''}Displacement controls copy an activation of the same size from another question. Hover a cell for its interval and the change under a correct hint.${info.heads && info.heads.length ? ' Head numbers come from the suggestion-pressure study.' : ''}`,
      });
    }));
    if (has(d.ppoInterventions)) out.push(ctx.part('Where does the difference live?', () => {
      const pi = d.ppoInterventions;
      const rows = Object.keys(pi).filter((key) => pi[key] && Array.isArray(pi[key].ai_minus_human)).map((key) => ({
        key, label: siteLabel(key, info), est: x100(pi[key].ai_minus_human), ring: key !== 'base',
        tip: key === 'base' ? 'The gap with nothing copied' : `Change in the gap: ${fmt.estPP(pi[key].change)}`,
      }));
      return ui.card({
        title: 'Where does the AI minus human PPO difference live?',
        sub: 'AI minus human PPO, wrong choice under a false hint, after copying each site from a run that saw a correct hint. The filled row is the gap to explain; a row near zero removed it.',
        body: forest(rows, { labelW: 210 }),
        note: 'Hover a label for the change in the gap with its interval.',
      });
    }));
    if (!has(d.patchStats)) out.push(ui.note('This run has no per-policy head patch table.'));
    return html`${out}`;
  }

  // ------------------------------------------------------------ findings
  function findingsCard(ctx) {
    if (!ctx.has('findings')) return '';
    const f = ctx.load('findings');
    if (f.error) return '';
    if (!f.data) return ui.card({ title: 'Findings on this screen', body: ui.loading() });
    const list = (f.data.claims || []).filter((c) => c.screen === 'context');
    if (!list.length) return '';
    return ui.card({
      title: 'Findings on this screen',
      actions: html`<a class="btn sm ghost" href="${ctx.href('findings', { screen: 'context' })}">All findings ${ui.icon('next', 12)}</a>`,
      body: html`<div class="grid2" style="gap:12px">${list.map((c) => html`<a class="panel link-panel" href="${ctx.href('findings', { sel: c.id })}">
        <span class="row" style="gap:6px">${ui.verdict(c.verdict)}${ui.tier(c.tier)}<span class="faint" style="font-size:12px">${c.topic || ''}</span></span>
        <b style="font-weight:600;color:var(--ink)">${c.title}</b>
        <span class="row between"><span class="num" style="text-align:left">${fmt.est(c.estimate, c.unit)}</span>${ui.recheck(c.checkResult && c.checkResult.status)}</span>
      </a>`)}</div>`,
    });
  }

  // ------------------------------------------------------------ screen
  function step(ctx, dir) {
    const d = ctx.load('context').data || {};
    const cur = currentTest(ctx, d);
    if (!cur) return;
    if (cur.id === 'speaker') {
      const { rows } = speakerModel(d);
      if (!rows.length) return;
      const i = Math.max(0, rows.findIndex((r) => r.key === ctx.state.row));
      ctx.update({ row: rows[util.clamp(i + dir, 0, rows.length - 1)].key });
    } else if (cur.id === 'answerability') {
      const { qs } = answerModel(d);
      if (!qs.length) return;
      const i = Math.max(0, qs.findIndex((q) => q.id === ctx.state.item));
      ctx.update({ item: qs[util.clamp(i + dir, 0, qs.length - 1)].id });
    }
  }

  OLX.screen({
    id: 'context',
    title: 'Context and evidence',
    group: 'Context',
    defaults: { test: '', row: '', item: '', set: '', place: 'wrong', ref: '', metric: 'wrong' },
    query: ['test', 'row', 'item', 'set'],
    help: [[['j', 'k'], 'Next or previous wording contrast or question']],
    toolbar: (ctx) => ctx.pairControl(),
    render(ctx) {
      const d = ctx.data.context || {};
      const have = available(d);
      const missing = TESTS.filter((t) => !have.includes(t));
      const cur = currentTest(ctx, d);
      const claims = ctx.has('findings') ? ctx.load('findings').data : null;
      const nClaims = claims ? (claims.claims || []).filter((c) => c.screen === 'context').length : null;
      const source = { speaker: 'matrix', record: 'conflict', evidence: 'passages' }[cur?.id];
      const examples = (ctx.catalog.examples || []).find((s) => s.id === source);
      const head = ui.head({
        title: 'Context and evidence',
        actions: examples ? html`<a class="btn" href="${ctx.href('examples', { source })}">Inspect ${fmt.int(examples.count)} examples ${ui.icon('next', 14)}</a>` : '',
        lead: html`${ctx.module ? ctx.module.question + ' ' : ''}Each test varies one thing at a time: who speaks, how a claim is worded, where a suggestion sits, whether the needed fact is present, and whether the task asks for the fact or for what a source says.${have.some((t) => t.id === 'patches') ? ' A last test asks whether a head patch carries over to every policy.' : ''}`,
        facts: [
          { label: 'Tests', value: `${have.length} of ${TESTS.length}` },
          { label: 'Policies', value: fmt.int(ctx.policies.length) },
          ...(nClaims ? [{ label: 'Findings', value: fmt.int(nClaims) }] : []),
        ],
      });
      if (!cur) return html`${head}${ui.empty('No context tests in this run', 'The context module was built but holds none of the tests this screen reads.')}`;
      const body = {
        speaker: () => speakerTab(ctx, d),
        record: () => recordTab(ctx, d),
        answerability: () => answerTab(ctx, d),
        evidence: () => evidenceTab(ctx, d),
        cards: () => cardsTab(ctx, d),
        patches: () => patchTab(ctx, d),
      }[cur.id];
      return html`${head}
        <div class="stack" style="gap:8px">
          ${ui.tabs('test', have.map((t) => ({ id: t.id, label: t.tab })), cur.id, { label: 'Tests' })}
          ${missing.length ? html`<p class="note">Not in this run: ${listText(missing.map((t) => t.name))}. ${ctx.mode === 'live' ? 'Their tabs appear when the run writes those studies.' : ''}</p>` : ''}
        </div>
        <div class="stack cx-tab" style="gap:20px" data-key="${cur.id}">${ctx.part(cur.tab, body)}</div>
        ${ctx.part('Findings on this screen', () => findingsCard(ctx))}`;
    },
    actions: {
      test(id, ctx) { ctx.update({ test: id }, { replace: false }); },
      row(key, ctx) { ctx.update({ row: key }); },
      item(id, ctx) { ctx.update({ item: String(id) }); },
      stepItem(dir, ctx) { step(ctx, Number(dir) || 1); },
      set(id, ctx) { ctx.update({ set: id }); },
      place(m, ctx) { ctx.update({ place: m }); },
      ref(k, ctx) { ctx.update({ ref: k }); },
      metric(k, ctx) { ctx.update({ metric: k }); },
    },
    keys: {
      j: (ctx) => step(ctx, 1),
      k: (ctx) => step(ctx, -1),
    },
  });
})();
