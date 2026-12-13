/* Findings: every claim written about the run set, with its tier, verdict, interval, source
   and whether the build could recompute it from the run's data. Findings live in the run
   set file (runsets/<id>.json), not in code. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, fmt, ui } = OLX;

  const VERDICTS = ['supported', 'not supported', 'mixed', 'inconclusive'];
  const TIERS = ['primary', 'exploratory', 'descriptive'];
  const VCOLOR = { supported: ['#143b37', '#84e6d6'], 'not supported': ['#3e221d', '#f8b5a6'], mixed: ['#3b3017', '#f2cf86'], inconclusive: ['#2a2f3c', '#cbd1dc'] };
  const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

  function checkNote(c) {
    const r = c.checkResult || { status: 'unchecked' };
    if (r.status === 'match') return `The build recomputed this number from the run's data: ${fmt.est(r.data, c.unit)}.`;
    if (r.status === 'mismatch') return `The run's data gives ${fmt.est(r.data, c.unit)}, which differs from the stated estimate by more than rounding. The write-up or the data has moved on.`;
    if (r.status === 'error') return 'The recheck could not run: ' + (r.error || 'no detail') + '.';
    if (r.status === 'missing') return 'The screen this recheck reads is not built for this run.';
    return 'Stated in the write-up; the explorer data does not hold this number, so it is not recomputed.';
  }
  function sourceLink(ctx, c) {
    const s = c.source || {};
    if (!s.doc) return html`<span class="faint">Not recorded</span>`;
    const repo = ctx.setInfo && ctx.setInfo.repo;
    if (s.where) return html`<span class="mono">${s.doc}</span> <span class="faint">in the ${s.where}</span>`;
    const text = html`<span class="mono">${s.doc}</span>${s.section ? html`, ${s.section}` : ''}`;
    if (!repo) return text;
    const href = repo.replace(/\/$/, '') + '/blob/main/' + s.doc + (s.anchor ? '#' + s.anchor : '');
    return html`<a href="${href}" target="_blank" rel="noopener">${text} ${ui.icon('external', 12)}</a>`;
  }
  function screenTitle(id) {
    const s = OLX.screens.find((x) => x.id === id);
    return s ? s.title : id || 'Other';
  }
  function ownWhisker(c, w) {
    const e = c.estimate || [];
    const dom = ui.domain([e], { zero: c.unit !== 'pct', pad: 0.15 });
    return html`<span style="display:block;width:${w || 150}px">${ui.whisker(e, dom, { zero: c.unit !== 'pct' })}</span>`;
  }

  function filters(ctx, all, base) {
    const st = ctx.state;
    const screens = [...new Set(all.map((c) => c.screen))];
    return html`<div class="stack" style="gap:12px">
      <div class="verdict-grid" role="group" aria-label="Filter by tier and verdict">
        <span></span>${VERDICTS.map((v) => html`<span class="faint vg-h">${cap(v)}</span>`)}
        ${TIERS.map((t) => html`<span class="vg-t">${cap(t)}</span>${VERDICTS.map((v) => {
          const n = base.filter((c) => c.tier === t && c.verdict === v).length;
          const on = st.tier === t && st.verdict === v;
          return html`<button type="button" class="vg-c" data-click="grid" data-arg='${JSON.stringify([t, v])}' aria-pressed="${String(on)}" data-tip="${n} ${t} ${v}" style="background:${n ? VCOLOR[v][0] : 'var(--surface)'};color:${VCOLOR[v][1]}" ${n ? '' : OLX.raw('disabled')}>${n || ''}</button>`;
        })}`)}
      </div>
      <div class="row">
        ${ui.seg('screenF', [{ id: '', label: 'All screens' }, ...screens.map((s) => ({ id: s, label: screenTitle(s) }))], st.screen, { small: true, label: 'Screen' })}
      </div>
      <div class="row">
        ${ui.seg('check', [{ id: '', label: 'Any recheck' }, { id: 'match', label: 'Rechecked' }, { id: 'other', label: 'Not rechecked' }], st.check, { small: true, label: 'Recheck' })}
        ${all.some(c=>c.evidence) ? ui.select('evidence',[{id:'',label:'All evidence'},...Array.from(new Set(all.map(c=>c.evidence).filter(Boolean))).map(id=>({id,label:id}))],st.evidence,{label:'Evidence',small:true}) : ''}
        ${ui.search('q', st.q, 'Search findings', { id: 'find-q' })}
        ${st.tier || st.verdict || st.screen || st.check || st.evidence || st.q ? ui.button('clear', 'Clear filters', { small: true, ghost: true }) : ''}
      </div>
    </div>`;
  }

  function list(ctx, shown, sel) {
    if (!shown.length) return ui.empty('No finding matches these filters', html`${ui.button('clear', 'Clear filters', { small: true })}`);
    const order = OLX.screens.map((s) => s.id);
    const groups = [...new Set(shown.map((c) => c.screen))].sort((a, b) => order.indexOf(a) - order.indexOf(b));
    return html`<div class="stack" style="gap:16px">${groups.map((g) => {
      const items = shown.filter((c) => c.screen === g);
      const built = ctx.has(g);
      return html`<div class="stack" style="gap:6px">
        <div class="row between"><span class="faint" style="font-weight:500">${screenTitle(g)} <span>${items.length}</span></span>${built ? html`<a class="btn sm ghost" href="${ctx.href(g)}">Open screen ${ui.icon('next', 12)}</a>` : ''}</div>
        ${items.map((c) => html`<button type="button" class="finding ${c.id === sel ? 'on' : ''}" data-click="sel:${c.id}" data-key="${c.id}">
          <span class="row" style="gap:6px">${ui.verdict(c.verdict)}${ui.tier(c.tier)}${c.evidence?ui.chip(c.evidence):''}<span class="faint" style="font-size:12px">${c.topic || ''}</span><span class="grow"></span>${ui.recheck(c.checkResult && c.checkResult.status)}</span>
          <span class="f-title">${c.title}</span>
          <span class="row" style="gap:12px">${ownWhisker(c)}<span class="num">${fmt.est(c.estimate, c.unit)}</span></span>
        </button>`)}
      </div>`;
    })}</div>`;
  }

  function detail(ctx, c) {
    if (!c) return ui.empty('Select a finding', '');
    const r = c.checkResult || { status: 'unchecked' };
    const e = c.estimate || [];
    const dom = ui.domain([e, r.data], { zero: c.unit !== 'pct', pad: 0.2 });
    return html`<div class="stack" style="gap:14px">
      <span class="row" style="gap:6px">${ui.verdict(c.verdict)}${ui.tier(c.tier)}${c.evidence?ui.chip(c.evidence):''}<span class="faint" style="font-size:12px">${c.topic || ''}</span></span>
      <h2 style="font-size:19px;line-height:1.3">${c.title}</h2>
      <p style="color:var(--ink2)">${c.statement}</p>
      ${c.falsifier?html`<details class="panel"><summary style="cursor:pointer">How to challenge this finding</summary>
        <p><b>Alternative explanation</b> · ${c.cheap_explanation}</p>
        <p><b>Decisive control</b> · ${c.killer_control}</p>
        <p><b>What would change the conclusion?</b> ${c.falsifier}</p>
        <p><b>Beyond this evidence</b> · ${c.does_not_show}</p></details>`:''}
      ${c.detectable ? ui.note('Planning sensitivity · about '+c.detectable+' pp at 80% power for this contrast. Based on observed paired discordance, before multiple testing. Smaller differences remain plausible.') : ''}
      <div class="panel" style="gap:6px">
        <span class="faint" style="font-size:12px">${c.metric}</span>
        <span class="row" style="gap:10px;align-items:baseline"><span style="font-size:24px;font-weight:600">${fmt.est([e[0]], c.unit)}</span><span class="muted">${e.length >= 3 ? fmt.est(e, c.unit).replace(/^[^[]*/, '') : 'no interval stated'}</span></span>
        ${ui.whisker(e, dom, { zero: c.unit !== 'pct' })}
        ${r.status === 'match' || r.status === 'mismatch' ? html`<span class="row" style="gap:8px;font-size:12px"><span class="faint">Recomputed</span>${ui.whisker(r.data, dom, { zero: c.unit !== 'pct', ring: true, color: r.status === 'match' ? 'var(--better)' : 'var(--worse)' })}</span>` : ''}
      </div>
      <dl class="kv">
        <dt>Sample</dt><dd>${c.n || '—'}</dd>
        <dt>Policies</dt><dd><span class="row" style="gap:10px">${(c.policies || []).map((p) => ui.policy(p))}</span></dd>
        <dt>Source</dt><dd>${sourceLink(ctx, c)}</dd>
        <dt>Recheck</dt><dd><div class="stack" style="gap:4px">${ui.recheck(r.status, r.error)}<span class="note">${checkNote(c)}</span></div></dd>
      </dl>
      ${ctx.has(c.screen) ? html`<a class="btn primary" style="align-self:flex-start" href="${ctx.href(c.screen, c.tab ? {tab:c.tab} : {})}">Inspect in ${screenTitle(c.screen)} ${ui.icon('next', 12)}</a>` : ''}
    </div>`;
  }

  function filterClaims(all, st) {
    const q = st.q.trim().toLowerCase();
    const text = (c) => [c.title, c.statement, c.metric, c.topic, c.id, (c.source || {}).doc, (c.source || {}).section].join(' ').toLowerCase();
    const pass = (c, grid) => (grid || ((!st.tier || c.tier === st.tier) && (!st.verdict || c.verdict === st.verdict)))
      && (!st.evidence || c.evidence === st.evidence)
      && (!st.screen || c.screen === st.screen)
      && (!st.check || (st.check === 'match' ? (c.checkResult || {}).status === 'match' : (c.checkResult || {}).status !== 'match'))
      && (!q || text(c).includes(q));
    const shown = all.filter((c) => pass(c, false));
    const base = all.filter((c) => pass(c, true));
    const cur = shown.find((c) => c.id === st.sel) || shown[0] || null;
    return { shown, base, cur };
  }

  OLX.screen({
    id: 'findings',
    title: 'Findings',
    group: 'Run',
    defaults: { sel: '', tier: '', verdict: '', screen: '', check: '', evidence: '', q: '' },
    query: ['sel', 'tier', 'verdict', 'screen', 'check', 'evidence'],
    help: [[['j', 'k'], 'Next or previous finding']],
    render(ctx) {
      const st = ctx.state;
      const all = ctx.data.findings.claims || [];
      const { shown, base, cur } = filterClaims(all, st);
      const checked = all.filter((c) => (c.checkResult || {}).status === 'match').length;
      const disagree = all.filter((c) => ['mismatch', 'error'].includes((c.checkResult || {}).status)).length;
      return html`
        ${ui.head({
          title: 'Findings',
          lead: html`Every claim written about ${ctx.setInfo ? ctx.setInfo.title : 'this run set'}, with its tier, its interval and the screen where you can inspect it. Where the run's data holds the number, the explorer recomputes it and flags any disagreement.`,
          facts: [
            { label: 'Findings', value: fmt.int(all.length) },
            { label: 'Primary', value: fmt.int(all.filter((c) => c.tier === 'primary').length) },
            { label: 'Rechecked', value: fmt.int(checked) },
            { label: 'Disagree', value: html`<span style="${disagree ? 'color:var(--worse)' : ''}">${fmt.int(disagree)}</span>` },
          ],
        })}
        ${disagree ? ui.warn(html`${fmt.plural(disagree, 'finding')} no longer match the run's data. Filter by <b>Not rechecked</b> to see them; update the estimate in the run set file or the write-up.`) : ''}
        <div class="split">
          <div class="stack" style="gap:16px">
            ${ui.card({ body: filters(ctx, all, base) })}
            <p class="faint" style="font-size:12.5px">${shown.length === all.length ? `${all.length} findings` : `${shown.length} of ${all.length} findings`}</p>
            ${list(ctx, shown, cur && cur.id)}
          </div>
          <div class="sticky">${ui.card({ body: detail(ctx, cur), cls: 'sel-card' })}</div>
        </div>
        ${ui.note('Primary findings were named before the run; exploratory ones after looking; descriptive ones report a level without a test. Intervals are paired bootstraps over prompts, facts or records with the trained weights fixed, so none covers variation across training seeds.')}`;
    },
    actions: {
      sel(id, ctx) { ctx.update({ sel: id }); },
      grid(arg, ctx) {
        const [t, v] = arg;
        const on = ctx.state.tier === t && ctx.state.verdict === v;
        ctx.update(on ? { tier: '', verdict: '' } : { tier: t, verdict: v });
      },
      screenF(v, ctx) { ctx.update({ screen: v }); },
      evidence(v,ctx) { ctx.update({ evidence:v, sel:'' }); },
      check(v, ctx) { ctx.update({ check: v }); },
      q(v, ctx) { ctx.update({ q: v }); },
      clear(_, ctx) { ctx.update({ tier: '', verdict: '', screen: '', check: '', evidence: '', q: '' }); },
    },
    keys: {
      j: (ctx) => step(ctx, 1),
      k: (ctx) => step(ctx, -1),
    },
  });

  function step(ctx, dir) {
    const all = (ctx.load('findings').data || {}).claims || [];
    const { shown, cur } = filterClaims(all, ctx.state);
    if (!cur) return;
    const i = Math.max(0, Math.min(shown.length - 1, shown.indexOf(cur) + dir));
    const next = shown[i];
    ctx.update({ sel: next.id });
  }
})();
