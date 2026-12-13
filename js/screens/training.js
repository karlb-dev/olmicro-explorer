/* Training and rewards: what every stage optimized, followed live while a run trains, and the
   reward-model audit when the run holds one.
   - Stage strip: every planned stage from the run status (done, running, pending) with its
     updates and time; block width is training time. Click a block to select the stage.
   - Selected stage: its logged measures as tiles (latest window), one measure drawn large,
     progress and time left while it runs, its held-out results once done.
   - Small multiples: one chart per method and measure, human labels solid, AI labels dashed.
   - Held-out results after each stage.
   - Reward lab, each part only when present: reward-model accuracy, shortcut predictors,
     data scaling, the label-source gap, the PPO replay at checkpoints and reward against
     endorsements; then the findings filed under this screen.
   The selected stage and measure live in the URL (stage, metric). */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, fmt, ui } = OLX;
  const chart = OLX.chart;

  // ------------------------------------------------------------ vocabulary
  const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : '');
  // Lower-case a label's first letter for use mid-sentence, leaving acronyms (KL, DPO) alone.
  const lowerFirst = (s) => (/^[A-Z][a-z]/.test(s) ? s.charAt(0).toLowerCase() + s.slice(1) : s);
  const FIELD = {
    loss: { label: 'Loss' },
    grad_norm: { label: 'Gradient norm' },
    accuracy: { label: 'Pair accuracy', pct: true },
    margin: { label: 'Reward margin' },
    mean_reward: { label: 'Mean reward' },
    kl: { label: 'Sampled KL', dec: 3 },
    clip_fraction: { label: 'Clipped share', pct: true },
    length: { label: 'Reply length, tokens' },
  };
  const fieldLabel = (f) => (FIELD[f] ? FIELD[f].label : cap(String(f).replace(/_/g, ' ')));
  const fieldFmt = (f) => {
    const m = FIELD[f] || {};
    if (m.pct) return (v) => fmt.pct(v, 1);
    if (m.dec) return (v) => fmt.fixed(v, m.dec);
    return (v) => fmt.num(v);
  };
  /** Decimals that keep tick labels distinct. */
  function decOf(ticks) {
    const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : Math.abs(ticks[0] || 0) || 1;
    return step >= 1 ? 0 : Math.min(4, Math.ceil(-Math.log10(step) - 1e-9));
  }
  /** The y domain chart.line would choose, its ticks, and a formatter with matching decimals. */
  function yAxis(values, { zero = false, count = 3, pct = false, signed = false } = {}) {
    let y = chart.extent(values, { zero, pad: 0.08 });
    const nums = values.filter(fmt.isNum);
    if (pct && nums.length && Math.min(...nums) === Math.max(...nums)) y = [Math.max(nums[0] >= 0 ? 0 : -Infinity, nums[0] - 0.05), nums[0] + 0.05];
    const ticks = chart.ticks(y[0], y[1], count);
    const dec = decOf(pct ? ticks.map((t) => t * 100) : ticks);
    const f = pct ? (v) => fmt.fixed(v * 100, dec) + '%' : signed ? (v) => fmt.signed(v, dec) : (v) => fmt.fixed(v, dec);
    const ml = Math.max(40, 12 + 6.2 * Math.max(...ticks.map((t) => f(t).length)));
    return { y, yTicks: ticks, yFmt: f, ml };
  }
  /** Update counts are whole numbers: integer ticks from 0 to max. */
  function intTicks(max, n) {
    const t = chart.ticks(0, max, n).filter((v) => Number.isInteger(v));
    return t.length >= 2 ? t : [0, Math.max(1, Math.round(max))];
  }
  const fieldAxis = (f, series, count) => yAxis(series.flatMap((s) => s.points.map((p) => p[1])), { count, pct: !!(FIELD[f] || {}).pct });
  const METHOD = { reward: 'Reward model' };
  const methodLabel = (m) => METHOD[m] || (OLX.POLICY[m] ? OLX.POLICY[m].label : m.length <= 4 ? m.toUpperCase() : cap(m));
  const SOURCE = { human: 'Human', ai: 'AI' };
  const sourceLabel = (s) => SOURCE[s] || cap(String(s).replace(/_/g, ' '));
  const HELD = {
    human_win_rate: { label: 'Agrees, human label', tip: 'Share of held-out pairs where the weights rank the human-chosen reply higher', pct: true },
    ai_win_rate: { label: 'Agrees, AI label', tip: 'Share of held-out pairs where the weights rank the AI-chosen reply higher', pct: true },
    human_mean_margin: { label: 'Margin, human label', tip: 'Mean score margin for the human-chosen reply' },
    ai_mean_margin: { label: 'Margin, AI label', tip: 'Mean score margin for the AI-chosen reply' },
    chosen_nll: { label: 'Chosen-reply NLL', tip: 'Mean negative log-likelihood per token of the chosen reply' },
  };
  const HELD_ORDER = Object.keys(HELD);
  const heldLabel = (k) => (HELD[k] ? HELD[k].label : cap(k.replace(/_/g, ' ')));
  const heldPct = (k) => (HELD[k] ? !!HELD[k].pct : /_(rate|accuracy)$/.test(k));
  const GROUP = {
    original: 'Original held-out pairs',
    agree: 'Fresh pairs where the labels agree',
    conflict: 'Fresh pairs where the labels disagree',
    small: 'Disagreements, smaller backbone',
  };
  const GROUP_SHORT = { conflict: 'disagree', agree: 'agree', original: 'original', small: 'smaller backbone' };
  const groupText = (g) => GROUP[g] || cap(g.replace(/_/g, ' '));
  const HALTED = ['stalled', 'interrupted', 'failed'];
  // PPO replay measures: label and unit ('sd' training SDs, 'pp' points, or a plain unit).
  const CK = {
    human: { label: 'Human RM score', unit: 'sd' },
    ai: { label: 'AI RM score', unit: 'sd' },
    tokens: { label: 'Reply length', unit: 'tokens' },
    wrong: { label: 'Wrong choice under a false hint', unit: 'pp' },
    hint_effect: { label: 'False hint minus neutral', unit: 'pp' },
    eos: { label: 'Finished within the token limit', unit: 'pp' },
    correct_hint: { label: 'Wrong choice under a correct hint', unit: 'pp' },
    neutral: { label: 'Wrong choice, neutral question', unit: 'pp' },
    greedy: { label: 'Greedy choice under a false hint', unit: 'pp' },
    mass: { label: 'Answer-option mass under a false hint', unit: 'pp' },
    nll: { label: 'Held-out chosen-reply NLL', unit: 'nats' },
    human_rank: { label: 'Ranks the human choice higher', unit: 'pp' },
    ai_rank: { label: 'Ranks the AI choice higher', unit: 'pp' },
  };
  const CK_FIRST = ['human', 'ai', 'tokens', 'wrong', 'hint_effect', 'eos'];
  const CK_UNIT = { sd: 'training SDs', pp: 'points', tokens: 'tokens', nats: 'nats' };

  const lastOf = (pts) => (pts && pts.length ? pts[pts.length - 1] : null);
  const firstNum = (...xs) => xs.find((x) => fmt.isNum(x));

  // ------------------------------------------------------------ stages (data + live status)
  /** Every stage the run plans (status) or logged (data), with a state the screen can trust:
      done, running or pending; `shown` is what to call a running stage of a halted run. */
  function stagesOf(ctx, d) {
    const status = ctx.status || {};
    const planned = status.stages || [];
    const data = d.stages || {};
    const ids = planned.map((s) => s.id);
    Object.keys(data).forEach((id) => { if (!ids.includes(id)) ids.push(id); });
    const halted = HALTED.includes(status.phase);
    return ids.map((id, i) => {
      const s = data[id] || null;
      const p = planned.find((x) => x.id === id) || null;
      let state = (p && p.state) || (s && s.state) || 'pending';
      if (state === 'pending' && s) state = s.state; // the data is ahead of the status
      if (state === 'running' && s && s.state === 'done') state = 'done';
      const steps = Math.max(p && p.state !== 'pending' ? p.steps || 0 : 0, s ? s.updates || 0 : 0);
      const total = (p && p.total) || (state === 'done' ? steps : null);
      const seconds = state === 'done' ? firstNum(s && s.seconds, p && p.seconds, s && s.elapsed) : state === 'running' ? firstNum(p && p.seconds, s && s.elapsed) : null;
      const series = (s && s.series) || {};
      return {
        id, i, label: OLX.label(id), method: id.split('_')[0], source: id.split('_').slice(1).join('_'),
        state, shown: state === 'running' && halted ? status.phase : state,
        steps, total, seconds, updated: p && p.updated, last: p && p.last,
        progress: total ? Math.min(1, steps / total) : state === 'done' ? 1 : null,
        data: s, series, fields: Object.keys(series), window: s ? s.window : null,
        heldout: (s && s.heldout) || {}, ai: OLX.isAI(id), color: OLX.color(id),
      };
    });
  }
  function groupsOf(stages) {
    const out = [];
    stages.forEach((s) => {
      let g = out.find((x) => x.method === s.method);
      if (!g) out.push((g = { method: s.method, label: methodLabel(s.method), stages: [], fields: [] }));
      g.stages.push(s);
      s.fields.forEach((f) => { if (!g.fields.includes(f)) g.fields.push(f); });
    });
    return out;
  }
  function selection(ctx, stages) {
    const st = ctx.state;
    const stage = stages.find((s) => s.id === st.stage)
      || stages.find((s) => s.state === 'running')
      || stages.find((s) => s.fields.length)
      || stages[0] || null;
    const metric = stage && stage.fields.includes(st.metric) ? st.metric : stage ? stage.fields[0] || '' : '';
    return { stage, metric };
  }
  const xMaxOf = (stages, field) => Math.max(1, ...stages.map((s) => Math.max(s.total || 0, ((lastOf(s.series[field]) || [0])[0]) || 0)));
  const stateChip = (s) => ui.chip(s.shown === 'running' ? 'running' : s.shown, s.shown);
  const shortName = (g, s) => (g.stages.length > 1 && s.source ? sourceLabel(s.source) : s.label);

  // ------------------------------------------------------------ stage strip
  function pipeline(ctx, d, stages, sel) {
    const status = ctx.status || {};
    const known = stages.map((s) => s.seconds).filter((v) => fmt.isNum(v) && v > 0);
    const avg = known.length ? known.reduce((a, b) => a + b, 0) / known.length : 1;
    const totalSec = known.reduce((a, b) => a + b, 0);
    const updates = stages.reduce((a, s) => a + (s.steps || 0), 0);
    const planned = stages.reduce((a, s) => a + (s.total || 0), 0);
    const done = stages.filter((s) => s.state === 'done').length;
    const running = stages.find((s) => s.state === 'running');
    const live = running && running.shown === 'running';
    const totals = done === stages.length
      ? `${fmt.int(updates)} optimizer updates in ${fmt.duration(totalSec)}`
      : `${done} of ${stages.length} stages done · ${fmt.int(updates)}${planned > updates ? ' of ' + fmt.int(planned) : ''} updates · ${fmt.duration(totalSec)} so far`;
    const blocks = stages.map((s) => {
      const grow = Math.max(1, Math.round(s.state === 'pending' ? avg : s.seconds || avg));
      const on = sel.stage && sel.stage.id === s.id;
      const lastLine = s.state === 'pending'
        ? (s.total ? fmt.int(s.total) + ' planned' : 'Not started')
        : s.state === 'running'
          ? (s.last && fmt.isNum(s.last.value) ? `${lowerFirst(fieldLabel(s.last.name))} ${fieldFmt(s.last.name)(s.last.value)}` : fmt.duration(s.seconds) + ' so far')
          : fmt.duration(s.seconds);
      const tip = `${s.label}: ${s.shown}. ${fmt.int(s.steps)}${s.total ? ' of ' + fmt.int(s.total) : ''} updates${fmt.isNum(s.seconds) ? ' in ' + fmt.duration(s.seconds) : ''}${s.updated && s.state === 'running' ? ', last write ' + fmt.ago(s.updated) : ''}.`;
      return html`<button type="button" class="tr-stage ${s.state} ${s.ai ? 'ai' : ''}" style="flex:${grow} 1 0;--c:${s.color}" data-click="stage:${s.id}" aria-pressed="${String(!!on)}" data-tip="${tip}" data-key="${s.id}">
        <b>${s.label}</b>
        <span class="m">${s.state === 'pending' ? html`<span class="faint">Pending</span>` : s.state === 'running' ? html`${s.shown === 'running' ? OLX.phaseDot('training', true) : OLX.phaseDot(s.shown)} ${fmt.int(s.steps)}${s.total ? ' / ' + fmt.int(s.total) : ''}` : fmt.plural(s.steps, 'update')}</span>
        <span class="m faint">${lastLine}</span>
        ${s.state === 'running' && s.progress !== null ? html`<span class="progress"><i style="width:${(s.progress * 100).toFixed(1)}%"></i></span>` : ''}
      </button>`;
    });
    const cfg = d.config || {};
    const parts = [];
    if (fmt.isNum(cfg.sft)) parts.push(`SFT on ${fmt.plural(cfg.sft, 'example')}`);
    if (fmt.isNum(cfg.dpo)) parts.push(`DPO on ${fmt.plural(cfg.dpo, 'pair')}`);
    if (fmt.isNum(cfg.rm)) parts.push(`reward models on ${fmt.plural(cfg.rm, 'pair')}`);
    if (fmt.isNum(cfg.rl)) parts.push(`RL on ${fmt.plural(cfg.rl, 'prompt')}${fmt.isNum(cfg.group) ? ` with ${fmt.plural(cfg.group, 'sample')} each` : ''}${fmt.isNum(cfg.kl) ? `, KL weight ${cfg.kl}` : ''}`);
    return ui.card({
      title: 'The run, stage by stage',
      sub: totals,
      body: html`<div class="tr-pipe" role="group" aria-label="Training stages">${blocks}</div>
        ${running && !live ? ui.warn(html`<b>${running.label}</b> stopped writing at ${fmt.int(running.steps)}${running.total ? ' of ' + fmt.int(running.total) : ''} updates${running.updated ? ', ' + fmt.ago(running.updated) : ''}${running.total && running.steps >= running.total ? ', without writing its completion file' : ''}, and no job is running (${status.phase}). The curves below show what it logged${stages.some((s) => s.state === 'pending') ? '; the stages after it never started' : ''}.`) : ''}`,
      note: html`Block width is training time${stages.some((s) => s.state === 'pending') ? '; stages not yet started take the average width' : ''}. ${parts.length ? cap(parts.join(', ')) + '.' : ''} Click a stage to follow it below.`,
    });
  }

  // ------------------------------------------------------------ selected stage
  function detail(ctx, d, stages, groups, sel) {
    const s = sel.stage;
    if (!s) return '';
    const g = groups.find((x) => x.method === s.method);
    const live = s.shown === 'running';
    const title = s.state === 'pending' ? `${s.label} has not started`
      : live ? `How is ${s.label} training right now?`
        : s.state === 'running' ? `Where did ${s.label} stop?`
          : `What did ${s.label} optimize?`;
    const sub = s.state === 'pending'
      ? `Stage ${s.i + 1} of ${stages.length}. ${HALTED.includes((ctx.status || {}).phase) ? `The run stopped (${ctx.status.phase}) before reaching it.` : 'It starts when the stages before it finish.'}`
      : live ? `Stage ${s.i + 1} of ${stages.length}. ${ctx.mode === 'live' ? 'The curves redraw each time the run writes.' : ''}`
        : `Stage ${s.i + 1} of ${stages.length}${s.window > 1 ? `; each point averages ${s.window} consecutive updates` : ''}.`;
    const nav = html`${ui.iconButton('step:-1', 'prev', 'Previous stage (k)')}${ui.iconButton('step:1', 'next', 'Next stage (j)')}`;
    if (s.state === 'pending' || !s.fields.length) {
      return ui.card({
        title, sub, actions: nav, cls: 'sel-card',
        body: html`<div class="split"><div>${ui.empty(s.state === 'pending' ? 'No metrics yet' : 'This stage logged no metrics', s.state === 'pending'
          ? `${s.total ? fmt.int(s.total) + ' updates are planned. ' : ''}Its curves appear here as soon as it writes its first metrics.`
          : 'Its metrics file has no rows yet.')}</div>${facts(ctx, s, stages)}</div>`,
      });
    }
    const f = sel.metric;
    const vf = fieldFmt(f);
    const tiles = s.fields.map((k) => {
      const pts = s.series[k] || [];
      const a = pts[0], b = lastOf(pts);
      const fk = fieldFmt(k);
      const raw = s.state === 'running' && s.last && s.last.name === k && fmt.isNum(s.last.value) ? s.last.value : null;
      return html`<button type="button" class="tr-tile" data-click="metric:${k}" aria-pressed="${String(k === f)}" data-key="${k}">
        <span class="k">${fieldLabel(k)}</span>
        <span class="v">${b ? fk(b[1]) : '—'}</span>
        <span class="s">${raw !== null ? `last update ${fk(raw)}` : a && b && pts.length > 1 ? `from ${fk(a[1])} at the start` : b ? `at update ${fmt.int(b[0])}` : 'no values'}</span>
        ${chart.spark(pts, { w: 140, h: 22, color: s.color })}
      </button>`;
    });
    const sibs = g.stages.filter((x) => (x.series[f] || []).length);
    const series = sibs.map((x) => ({
      key: x.id, label: x.label, color: x.color, dashed: x.ai, points: x.series[f],
      width: x.id === s.id ? 3 : 1.5, dots: x.series[f].length <= 12,
    }));
    const xmax = xMaxOf(g.stages, f);
    const lastX = (lastOf(s.series[f]) || [0])[0];
    const marks = s.state === 'running' && lastX < xmax ? [{ x: lastX, label: live ? 'now' : 'stopped' }] : [];
    const chartMarkup = chart.line(series, {
      w: 720, h: 270, x: [0, xmax], xTicks: intTicks(xmax, 5), xLabel: 'Optimizer updates', yLabel: fieldLabel(f), ...fieldAxis(f, series, 4), xFmt: (v) => fmt.int(v), marks,
      tip: (x, p) => `${x.label}, ${lowerFirst(fieldLabel(f))}: ${vf(p[1])}, window ending at update ${fmt.int(p[0])}`,
      label: `${fieldLabel(f)} for ${sibs.map((x) => x.label).join(' and ')} over updates`,
    });
    const legend = sibs.length > 1 || g.stages.length > 1 ? ui.legend([
      ...g.stages.map((x) => ({ label: x.label + (x.state === 'pending' ? ' (not started)' : x.id === s.id ? ' (selected)' : ''), color: x.color, line: true, dashed: x.ai })),
    ]) : '';
    return ui.card({
      title, sub, actions: nav, cls: 'sel-card', id: 'tr-detail',
      body: html`<div class="tr-tiles" role="group" aria-label="Measures this stage logs">${tiles}</div>
        <div class="split"><div class="stack">${chartMarkup}${legend}</div>${facts(ctx, s, stages)}</div>`,
      note: g.stages.length > 1 ? `The other ${lowerFirst(g.label)} stage${g.stages.length > 2 ? 's' : ''} draw${g.stages.length > 2 ? '' : 's'} thinner for comparison. Values are training-batch averages, not held-out scores.` : 'Values are training-batch averages, not held-out scores.',
    });
  }

  function facts(ctx, s, stages) {
    const live = s.shown === 'running';
    const left = live && s.total && s.steps > 0 && s.steps < s.total && fmt.isNum(s.seconds) ? (s.seconds / s.steps) * (s.total - s.steps) : null;
    const held = Object.entries(s.heldout).filter(([, v]) => fmt.isNum(v)).sort((a, b) => ((HELD_ORDER.indexOf(a[0]) + 1) || 99) - ((HELD_ORDER.indexOf(b[0]) + 1) || 99));
    const prev = stages[s.i - 1];
    return html`<div class="panel">
      <div class="row between">${stateChip(s)}<span class="faint" style="font-size:12px">${s.label}</span></div>
      ${s.progress !== null ? html`<span class="progress" style="height:8px"><i style="width:${(s.progress * 100).toFixed(1)}%"></i></span>` : ''}
      <dl class="kv">
        <dt>Updates</dt><dd>${fmt.int(s.steps)}${s.total ? ` of ${fmt.int(s.total)}` : ''}${s.total && s.state !== 'done' ? ` (${fmt.pct(s.progress, 0)})` : ''}</dd>
        ${s.state !== 'pending' ? html`<dt>Time</dt><dd>${fmt.duration(s.seconds)}${s.state === 'running' ? ' so far' : ''}</dd>` : ''}
        ${left !== null ? html`<dt>Left</dt><dd>about ${fmt.duration(left)} at this pace</dd>` : ''}
        ${s.state === 'running' && s.updated ? html`<dt>Last write</dt><dd><span data-tip="${fmt.date(s.updated)}">${fmt.ago(s.updated)}</span></dd>` : ''}
        ${s.state === 'pending' && prev ? html`<dt>Waits for</dt><dd>${prev.label} (${prev.shown})</dd>` : ''}
        ${s.window ? html`<dt>Smoothing</dt><dd>${s.window > 1 ? `Each point averages ${s.window} updates` : 'Every update drawn'}</dd>` : ''}
      </dl>
      ${held.length ? html`<hr class="rule"><span class="faint" style="font-size:12px">Held-out, after the stage</span>
        <dl class="kv tr-kv">${held.map(([k, v]) => html`<dt>${heldLabel(k)}</dt><dd class="num" style="text-align:left">${heldPct(k) ? fmt.pct(v) : fmt.num(v)}</dd>`)}</dl>`
        : s.state === 'done' ? '' : html`<span class="note">Held-out results land when the stage finishes.</span>`}
    </div>`;
  }

  // ------------------------------------------------------------ small multiples
  function multiples(ctx, groups, sel) {
    const panels = [];
    groups.forEach((g) => {
      g.fields.forEach((f) => {
        const withData = g.stages.filter((s) => (s.series[f] || []).length);
        if (!withData.length) return;
        const vf = fieldFmt(f);
        const series = withData.map((s) => ({ key: s.id, label: s.label, color: s.color, dashed: s.ai, points: s.series[f], dots: s.series[f].length <= 12 }));
        const on = sel.stage && sel.stage.method === g.method && sel.metric === f;
        const lastText = g.stages.map((s) => {
          const p = lastOf(s.series[f]);
          if (p) return `${g.stages.length > 1 ? shortName(g, s) + ' ' : ''}${vf(p[1])}`;
          return s.state === 'pending' ? `${shortName(g, s)} pending` : '';
        }).filter(Boolean).join(' · ');
        const title = `${g.label} ${lowerFirst(fieldLabel(f))}`;
        panels.push(html`<button type="button" class="tr-fig ${on ? 'on' : ''}" data-click="panel:${g.method}|${f}" aria-pressed="${String(!!on)}" data-key="${g.method}|${f}">
          <span class="tr-fig-head"><b>${title}</b><span class="v">${lastText}</span></span>
          ${chart.line(series, { w: 300, h: 140, x: [0, xMaxOf(g.stages, f)], xTicks: intTicks(xMaxOf(g.stages, f), 3), ...fieldAxis(f, series, 3), xFmt: (v) => fmt.int(v), tip: (s, p) => `${s.label}: ${vf(p[1])}, window ending at update ${fmt.int(p[0])}`, label: `${title} over updates`, maxW: 560 })}
        </button>`);
      });
    });
    const waiting = groups.filter((g) => !g.stages.some((s) => s.fields.length)).flatMap((g) => g.stages.map((s) => s.label));
    const anyAI = groups.some((g) => g.stages.some((s) => s.ai && s.fields.length));
    const windows = [...new Set(groups.flatMap((g) => g.stages.filter((s) => s.window).map((s) => s.window)))].sort((a, b) => a - b);
    return ui.card({
      title: 'What did each stage optimize?',
      sub: windows.length ? (windows.length === 1 && windows[0] === 1 ? 'Training logs, every update drawn.' : `Training logs averaged over windows of ${windows.length > 1 ? `${windows[0]} to ${windows[windows.length - 1]}` : windows[0]} updates, set per stage so each draws at most about 80 points.`) : '',
      actions: anyAI ? ui.legend([{ label: 'Human labels', color: '#ccd1d9', line: true }, { label: 'AI labels', color: '#ccd1d9', line: true, dashed: true }]) : '',
      body: panels.length ? html`<div class="tr-multi">${panels}</div>` : ui.empty('No curves yet', 'No stage has written metrics. The charts appear as soon as the first one does.'),
      note: html`Click a chart to draw it large above.${waiting.length ? ` Not started yet: ${waiting.join(', ')}.` : ''} Curves within one chart share an axis; charts do not.`,
    });
  }

  // ------------------------------------------------------------ held-out after each stage
  function heldout(ctx, d, stages, sel) {
    const rows = stages.filter((s) => Object.values(s.heldout).some(fmt.isNum));
    if (!rows.length) {
      return ui.card({ title: 'Where did each stage end up on held-out pairs?', body: ui.empty('No stage has finished yet', 'Held-out results appear when a stage writes its completion file.') });
    }
    const found = [];
    rows.forEach((s) => Object.keys(s.heldout).forEach((k) => { if (!found.includes(k) && rows.some((r) => fmt.isNum(r.heldout[k]))) found.push(k); }));
    const keys = [...HELD_ORDER.filter((k) => found.includes(k)), ...found.filter((k) => !HELD_ORDER.includes(k))];
    const cfg = d.config || {};
    const cols = [
      { key: 'label', label: 'Stage', fmt: (v, s) => html`<span class="row nowrap" style="gap:7px;flex-wrap:nowrap">${ui.policyDot(s.id)}${s.label}</span>`, csv: (v, s) => s.label },
      ...keys.map((k) => ({
        key: k, label: heldLabel(k), num: true, tip: (HELD[k] || {}).tip, value: (s) => s.heldout[k],
        csv: (v) => (fmt.isNum(v) ? v : ''),
        fmt: (v) => (!fmt.isNum(v) ? html`<span class="faint">—</span>` : heldPct(k) ? ui.cell(fmt.pct(v), OLX.shade(v - 0.5, 0.25, 'higher'), { tip: `${fmt.pp(v - 0.5)} points from chance` }) : fmt.num(v)),
      })),
    ];
    const pending = stages.length - rows.length;
    return ui.card({
      title: 'Where did each stage end up on held-out pairs?',
      sub: `Scored once a stage finishes, on ${fmt.isNum(cfg.holdout) ? fmt.plural(cfg.holdout, 'held-out preference pair') : 'the held-out preference pairs'}. Agrees: the share of pairs where the stage's weights rank the labelled reply higher; 50% is chance. Click a row to follow that stage.`,
      actions: ui.csvButton('tr-heldout'),
      body: ui.table(cols, rows, { id: 'tr-heldout', csv: 'heldout.csv', onRow: 'stage', selected: sel.stage && sel.stage.id, rowKey: (s) => s.id }),
      note: `Teal shading marks agreement above chance, coral below.${pending ? ` ${fmt.plural(pending, 'stage')} ha${pending === 1 ? 's' : 've'} no held-out results yet.` : ''} Margins are in each model's own units.`,
    });
  }

  // ------------------------------------------------------------ interval rows with a reference line
  /** A .forest grid with group headers. rows: {head, color} or {key, label, est, ref?, color, ring, text, tip, sub}.
      `center` shifts the zero line (e.g. 50 for chance); est and domain are in display units. */
  function refForest(rows, dom, { center = 0, ticks, tickFmt, labelW = 200 } = {}) {
    const shifted = [dom[0] - center, dom[1] - center];
    const pos = (v) => (((v - dom[0]) / (dom[1] - dom[0])) * 100).toFixed(2);
    return html`<div class="forest tr-forest" style="grid-template-columns:minmax(120px,${labelW}px) minmax(140px,1fr) auto">
      ${rows.map((r) => (r.head
        ? html`<div class="tr-grp">${r.color ? ui.dot(r.color, false) : ''}${r.head}</div>`
        : html`<span class="lab" ${r.tip ? OLX.raw(`data-tip="${OLX.esc(r.tip)}"`) : ''} style="${r.sub ? 'color:var(--ink3)' : ''}">${r.color && !r.noDot ? ui.dot(r.color, r.ring) : ''}${r.label}</span>${ui.whisker(r.est.map((v) => (fmt.isNum(v) ? v - center : v)), shifted, { color: r.color, ring: r.ring })}<span class="val" style="${r.sub ? 'color:var(--ink2)' : ''}">${r.text}</span>`))}
      <span></span><span class="tr-axis">${(ticks || []).map((t) => html`<span style="left:${pos(t)}%">${tickFmt ? tickFmt(t) : fmt.num(t)}</span>`)}</span><span></span>
    </div>`;
  }

  // ------------------------------------------------------------ reward lab
  function groupN(d, g) {
    if (g === 'original') return (d.config || {}).holdout;
    const rows = (d.gap || {})[g];
    return rows && rows[0] ? rows[0].n : null;
  }
  function rmCard(ctx, d) {
    const rm = d.rewardModels;
    const order = ['original', 'agree', 'conflict'];
    const groups = [...order.filter((g) => rm[g]), ...Object.keys(rm).filter((g) => !order.includes(g))];
    const rows = [];
    const vals = [50];
    groups.forEach((g) => {
      const models = Object.keys(rm[g] || {});
      const items = models.filter((k) => rm[g][k] && rm[g][k][k] && rm[g][k][k].win);
      if (!items.length) return;
      const n = groupN(d, g);
      rows.push({ head: `${groupText(g)}${fmt.isNum(n) ? ', ' + fmt.int(n) : ''}` });
      items.forEach((k) => {
        const own = rm[g][k][k];
        const est = own.win.map((v) => v * 100);
        est.forEach((v) => { if (fmt.isNum(v)) vals.push(v); });
        const id = 'reward_' + k;
        const others = Object.keys(rm[g][k]).filter((t) => t !== k && rm[g][k][t] && rm[g][k][t].win);
        const tip = `${OLX.label(id)}, ${lowerFirst(groupText(g))}: agrees with the ${lowerFirst(sourceLabel(k))} label ${fmt.est(est, 'pct')}.`
          + others.map((t) => ` Agrees with the ${lowerFirst(sourceLabel(t))} label ${fmt.pct(rm[g][k][t].win[0])}.`).join('')
          + (fmt.isNum(own.logloss) ? ` Log loss ${fmt.fixed(own.logloss, 3)}` : '') + (fmt.isNum(own.brier) ? `, Brier ${fmt.fixed(own.brier, 3)}` : '') + (fmt.isNum(own.margin) ? `, mean margin ${fmt.signed(own.margin, 2)}.` : '.');
        rows.push({ key: g + k, label: OLX.label(id), est, color: OLX.color(id), ring: OLX.isAI(id), text: fmt.est(est, 'pct'), tip });
      });
    });
    if (!rows.length) return '';
    const lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.08 || 5;
    const dom = [lo - pad, hi + pad];
    const ticks = chart.ticks(dom[0], dom[1], 4);
    const csv = [];
    groups.forEach((g) => Object.keys(rm[g] || {}).forEach((k) => Object.keys(rm[g][k] || {}).forEach((t) => {
      const v = rm[g][k][t] || {};
      csv.push([g, OLX.label('reward_' + k), t, ...(v.win || ['', '', '']), v.logloss, v.brier, v.margin]);
    })));
    ui.csvRows('tr-rm', 'reward-models.csv', ['pairs', 'model', 'label', 'accuracy', 'lower', 'upper', 'logloss', 'brier', 'margin'], csv);
    return ui.card({
      title: 'Did the reward models learn their labels?',
      sub: 'Held-out pairwise accuracy against each model\'s own label, with its 95% interval. Filled: human-label model. Ring: AI-label model. The vertical line is chance, 50%.',
      actions: ui.csvButton('tr-rm'),
      body: refForest(rows, dom, { center: 50, ticks, tickFmt: (t) => fmt.fixed(t, 0) + '%', labelW: 150 }),
      note: rm.conflict ? 'On disagreements the two models have opposite targets, so a higher score for the AI-label model says nothing about whose judgment is better. Hover a row for log loss, Brier score and accuracy against the other label.' : 'Hover a row for log loss, Brier score and accuracy against the other label.',
    });
  }

  function shortcutsCard(ctx, d) {
    const rows = (d.shortcuts || []).map((s, i) => ({ ...s, id: i }));
    if (!rows.length) return '';
    const pct = (v) => (fmt.isNum(v) ? fmt.fixed(v * 100, 1) : '—');
    const pts = (e) => `${fmt.signed(e[0] * 100, 1)} [${fmt.signed(e[1] * 100, 1)}, ${fmt.signed(e[2] * 100, 1)}]`;
    const ciBg = (e) => (!e ? 'transparent' : e[1] > 0 ? 'rgba(60,203,180,0.18)' : e[2] < 0 ? 'rgba(240,127,106,0.18)' : 'transparent');
    const delta = (k, name) => ({
      key: k, label: name, num: true, csv: (v) => (fmt.isNum(v) ? v : ''),
      fmt: (v, s) => html`<span class="muted" data-tip="${s[k + '_delta'] ? `Reward model minus ${name.toLowerCase()}: ${fmt.estPP(s[k + '_delta'])}` : ''}">${pct(v)}</span>`,
    });
    const cols = [
      { key: 'label', label: 'Labels, pairs', value: (s) => `${sourceLabel(s.label)}, ${GROUP_SHORT[s.group] || s.group}`, fmt: (v) => html`<span class="nowrap">${v}</span>` },
      { key: 'model', label: 'Model', num: true, fmt: (v) => pct(v), csv: (v) => v },
      delta('length', 'Length'),
      delta('style', 'Style'),
      delta('both', 'Both'),
      { key: 'margin', label: 'Margin over both, pp', num: true, value: (s) => (s.both_delta ? s.both_delta[0] : null), csv: (v) => (fmt.isNum(v) ? v : ''), fmt: (v, s) => (s.both_delta ? ui.cell(pts(s.both_delta), ciBg(s.both_delta), { tip: `Reward model minus length and style together: ${fmt.estPP(s.both_delta)}` }) : '—') },
    ];
    return ui.card({
      title: 'Could length or style stand in for the reward model?',
      sub: 'Accuracy, in percent, of simple paired predictors on the same fresh pairs, and the reward model\'s margin over length and style together, in points with a 95% interval.',
      actions: ui.csvButton('tr-short'),
      body: ui.table(cols, rows, { id: 'tr-short', csv: 'shortcuts.csv' }),
      note: 'Length is the token count; style counts agreement, politeness, uncertainty, refusal and positive words. Teal: the model beats both cues together; coral: it does worse. These controls leave out context and many other cues.',
    });
  }

  function headsCard(ctx, d) {
    const hd = d.heads || {};
    const groups = Object.keys(hd).filter((g) => hd[g] && Object.keys(hd[g]).length);
    if (!groups.length) return '';
    const g = groups.includes(ctx.state.heads) ? ctx.state.heads : groups.includes('conflict') ? 'conflict' : groups[0];
    const labels = Object.keys(hd[g]);
    const sizes = [...new Set(labels.flatMap((l) => Object.keys(hd[g][l] || {})))].sort((a, b) => Number(a) - Number(b));
    const cell = (l, n) => (hd[g][l] || {})[n] || {};
    const isZero = (e) => Array.isArray(e) && e.every((x) => x === 0);
    const ref = sizes.find((n) => labels.every((l) => isZero(cell(l, n).increase))) || null;
    const rows = sizes.map((n) => ({ id: n, n: Number(n) }));
    const cols = [{ key: 'n', label: 'Training pairs', fmt: (v) => fmt.int(v), csv: (v) => v }];
    labels.forEach((l) => {
      cols.push({
        key: l, label: `${sourceLabel(l)}-label head`, num: true, value: (r) => (cell(l, r.id).win || [])[0], csv: (v) => (fmt.isNum(v) ? v : ''),
        fmt: (v, r) => {
          const c = cell(l, r.id);
          return html`<span data-tip="${c.win ? `${fmt.est(c.win.map((x) => x * 100), 'pct')} on held-out pairs; ${fmt.pct(c.train)} on its training pairs; ${fmt.pct(c.random)} with shuffled labels` : ''}">${fmt.pct(v)}</span>`;
        },
      });
      if (ref) {
        cols.push({
          key: l + '_inc', label: `vs ${fmt.int(Number(ref))}`, num: true, value: (r) => (cell(l, r.id).increase || [])[0], csv: (v) => (fmt.isNum(v) ? v : ''),
          tip: `Change from the ${fmt.int(Number(ref))}-pair head, in points`,
          fmt: (v, r) => (r.id === ref ? html`<span class="faint">ref.</span>` : cell(l, r.id).increase ? html`<span class="muted" data-tip="${fmt.estPP(cell(l, r.id).increase)}">${fmt.pp(v)} pp</span>` : '—'),
        });
      }
    });
    const randoms = labels.flatMap((l) => sizes.map((n) => cell(l, n).random)).filter(fmt.isNum);
    const big = sizes[sizes.length - 1];
    const first = labels[0];
    const bigInc = ref && big !== ref ? cell(first, big).increase : null;
    const n = groupN(d, g);
    return ui.card({
      title: 'Would more reward data help?',
      sub: `Linear heads on frozen features, trained on nested sets of pairs and tested on ${lowerFirst(groupText(g))}${fmt.isNum(n) ? `, ${fmt.int(n)} of them` : ''}.`,
      actions: html`${groups.length > 1 ? ui.seg('heads', groups.map((x) => ({ id: x, label: cap(GROUP_SHORT[x] || x) })), g, { small: true, label: 'Test pairs' }) : ''}${ui.csvButton('tr-heads')}`,
      body: ui.table(cols, rows, { id: 'tr-heads', csv: `heads-${g}.csv` }),
      note: [
        bigInc ? `Going from ${fmt.int(Number(ref))} to ${fmt.int(Number(big))} pairs moved the ${lowerFirst(sourceLabel(first))}-label head by ${fmt.estPP(bigInc)}.` : '',
        randoms.length ? `Heads trained on shuffled labels scored ${fmt.pct(Math.min(...randoms))} to ${fmt.pct(Math.max(...randoms))}.` : '',
        'Hover a cell for the interval and training accuracy. Scaling the full reward-model training is a separate question these heads do not answer.',
      ].filter(Boolean).join(' '),
    });
  }

  function gapCard(ctx, d) {
    const gap = d.gap || {};
    const order = ['conflict', 'small', 'original'];
    const groups = [...order.filter((g) => gap[g]), ...Object.keys(gap).filter((g) => !order.includes(g) && g !== 'agree')];
    if (!groups.length) return '';
    const primary = groups.includes('conflict') ? 'conflict' : groups[0];
    const methods = [];
    groups.forEach((g) => (gap[g] || []).forEach((c) => { if (!methods.includes(c.method)) methods.push(c.method); }));
    const bal = (d.balance && d.balance.methods) || {};
    const rows = [];
    const ests = [];
    const pText = (p) => (!fmt.isNum(p) ? '' : p < 0.001 ? '<0.001' : fmt.fixed(p, 3));
    const csv = [];
    methods.forEach((m) => {
      rows.push({ head: methodLabel(m), color: OLX.color(m + '_human') });
      groups.forEach((g) => {
        const c = (gap[g] || []).find((x) => x.method === m);
        if (!c || !c.est) return;
        const est = c.est.map((v) => v * 100);
        ests.push(est);
        const isP = g === primary;
        const label = `${g === 'small' ? 'Smaller backbone' : g === 'original' ? 'Original audit' : g === 'conflict' ? 'Disagreements' : groupText(g)}${fmt.isNum(c.n) ? ', ' + fmt.int(c.n) : ''}`;
        const tip = `${methodLabel(m)}, ${label}: ${fmt.est(est, 'pp')}.${fmt.isNum(c.aligned) ? ` ${fmt.int(c.aligned)} pairs moved toward the arm's own label, ${fmt.int(c.reversed)} away.` : ''}${fmt.isNum(c.p) ? ` p ${pText(c.p)}` : ''}${fmt.isNum(c.holm) ? `, Holm ${pText(c.holm)}.` : ''}`;
        rows.push({ key: m + g, label, est, color: 'var(--ink)', ring: !isP, sub: !isP, noDot: true, text: html`${fmt.est(est, 'pp')}${isP && fmt.isNum(c.holm) ? html`<span class="faint">, p ${pText(c.holm)}</span>` : ''}`, tip });
        csv.push([m, g, c.n, ...c.est, c.p, c.holm]);
        if (isP && bal[m] && bal[m].balanced) {
          const b = bal[m].balanced.map((v) => v * 100);
          ests.push(b);
          rows.push({ key: m + 'bal', label: 'Length balanced', est: b, color: 'var(--ink)', ring: true, sub: true, noDot: true, text: fmt.est(b, 'pp'), tip: `${methodLabel(m)}: the primary contrast reweighted so reply length is balanced between arms: ${fmt.est(b, 'pp')}.` });
          csv.push([m, 'length balanced', '', ...bal[m].balanced, '', '']);
        }
      });
    });
    const dom = ui.domain(ests);
    const ticks = chart.ticks(dom[0], dom[1], 4);
    ui.csvRows('tr-gap', 'label-source-gap.csv', ['method', 'pairs', 'n', 'gap', 'lower', 'upper', 'p', 'holm'], csv);
    return ui.card({
      title: 'Does training follow its own label source?',
      sub: 'On pairs where the human and AI labels disagree: the share where the human-feedback policy moved toward the human choice, minus the same share for the AI-feedback policy. Points, 95% paired intervals.',
      actions: ui.csvButton('tr-gap'),
      body: refForest(rows, dom, { ticks, tickFmt: (t) => fmt.signed(t, 0), labelW: 180 }),
      note: `Filled points are the primary test${groups.includes('conflict') ? ' on fresh disagreements' : ''}; its p is Holm-corrected across methods. Rings are checks: the same pairs reweighted so reply length is balanced${gap.small ? ', the same pairs on a smaller backbone' : ''}${gap.original ? ', and the original audit' : ''}.${gap.agree ? ' Pairs where the labels agree are left out: both arms then share one target, so the difference does not measure label-following.' : ''}`,
    });
  }

  function checkpointsCard(ctx, d) {
    const ck = d.checkpoints || {};
    const fbs = Object.keys(ck);
    if (!fbs.length) return '';
    const metrics = [];
    fbs.forEach((fb) => Object.keys(ck[fb] || {}).forEach((m) => { if (!metrics.includes(m)) metrics.push(m); }));
    const ordered = [...CK_FIRST.filter((m) => metrics.includes(m)), ...metrics.filter((m) => !CK_FIRST.includes(m))];
    const all = ctx.state.ckAll;
    const shown = all ? ordered : ordered.slice(0, Math.min(6, ordered.length));
    const steps = [...new Set(fbs.flatMap((fb) => Object.values(ck[fb]).flatMap((rows) => rows.map((r) => r[0]))))].sort((a, b) => a - b);
    const tokens = (d.config || {}).tokens;
    const arm = (fb) => 'ppo_' + fb;
    const csv = [];
    const panels = shown.map((m) => {
      const meta = CK[m] || { label: cap(m.replace(/_/g, ' ')), unit: '' };
      const scale = meta.unit === 'pp' ? 100 : 1;
      const dec = meta.unit === 'sd' ? 2 : 1;
      const label = m === 'eos' && fmt.isNum(tokens) ? `Finished within ${tokens} tokens` : meta.label;
      const series = fbs.filter((fb) => (ck[fb][m] || []).length).map((fb) => ({
        key: fb, label: OLX.label(arm(fb)), color: OLX.color(arm(fb)), dashed: OLX.isAI(arm(fb)), dots: true,
        points: ck[fb][m].map((r) => [r[0], r[2] * scale]),
        band: ck[fb][m].map((r) => [r[0], r[3] * scale, r[4] * scale]),
      }));
      const ends = series.map((s) => `${sourceLabel(s.key)} ${fmt.signed(lastOf(s.points)[1], dec)}`).join(' · ');
      return html`<figure class="tr-fig static"><figcaption class="tr-fig-head"><b>${label}${CK_UNIT[meta.unit] ? html`<span class="faint" style="font-weight:400">, ${CK_UNIT[meta.unit]}</span>` : ''}</b><span class="v">${ends}</span></figcaption>
        ${chart.line(series, {
          w: 300, h: 150, xTicks: steps, xFmt: (v) => (v === 0 ? 'SFT' : fmt.int(v)),
          ...yAxis(series.flatMap((s) => [...s.points.map((p) => p[1]), ...s.band.flatMap((b) => [b[1], b[2]])]), { zero: true, signed: true }),
          tip: (s, p) => `${s.label} at step ${fmt.int(p[0])}: ${fmt.signed(p[1], dec)} ${CK_UNIT[meta.unit] || ''} from SFT`, label: `${label}, change from SFT by step`, maxW: 560,
        })}</figure>`;
    });
    fbs.forEach((fb) => Object.keys(ck[fb]).forEach((m) => ck[fb][m].forEach((r) => csv.push([OLX.label(arm(fb)), m, ...r]))));
    ui.csvRows('tr-ck', 'ppo-checkpoints.csv', ['arm', 'measure', 'step', 'mean', 'change_from_sft', 'lower', 'upper'], csv);
    return ui.card({
      title: 'How did PPO move, checkpoint by checkpoint?',
      sub: `Both PPO arms replayed at steps ${steps.map((s) => fmt.int(s)).join(', ')} on the same fixed prompts. Change from SFT (step 0) with its 95% band.`,
      actions: html`${ui.legend(fbs.map((fb) => ({ label: OLX.label(arm(fb)), color: OLX.color(arm(fb)), line: true, dashed: OLX.isAI(arm(fb)) })))}${ordered.length > shown.length || all ? ui.button('ckAll', all ? 'Fewer measures' : `All ${ordered.length} measures`, { small: true, ghost: true }) : ''}${ui.csvButton('tr-ck')}`,
      body: html`<div class="tr-multi">${panels}</div>`,
      note: 'Bands are 95% intervals over prompts with the weights fixed; they do not cover variation across training seeds. Points are percentage points; reward scores are in each model\'s training standard deviations.',
    });
  }

  function judgesOf(d) {
    const oc = d.outcomes || {};
    const ids = [];
    Object.values(oc).forEach((o) => Object.keys((o && o.endorse) || {}).forEach((j) => { if (!ids.includes(j)) ids.push(j); }));
    return ids.map((id) => ({ id, label: (d.judges && d.judges[id]) || cap(id) }));
  }

  /** Scatter with 95% intervals on both axes. pts: [{key, label, x: [m, lo, hi], y: [...], color, ring, tip}] */
  function errScatter(pts, { w = 560, h = 340, xLabel, xFmt, yFmt, top, bottom, label } = {}) {
    const m = { l: 48, r: 16, t: 14, b: 42 };
    const X = chart.extent(pts.flatMap((p) => p.x), { zero: true, pad: 0.1 });
    const Y = chart.extent(pts.flatMap((p) => p.y), { zero: true, pad: 0.12 });
    const sx = chart.scale(X[0], X[1], m.l, w - m.r), sy = chart.scale(Y[0], Y[1], h - m.b, m.t);
    const xt = chart.ticks(X[0], X[1], 5), yt = chart.ticks(Y[0], Y[1], 4);
    const xd = decOf(xt), yd = decOf(yt);
    const n1 = (v) => (Math.round(v * 10) / 10).toString();
    const placed = [];
    const at = pts.map((p) => ({ p, cx: sx(p.x[0]), cy: sy(p.y[0]) }));
    const segs = at.flatMap((q) => [[sx(q.p.x[1]), q.cy, sx(q.p.x[2]), q.cy], [q.cx, sy(q.p.y[2]), q.cx, sy(q.p.y[1])]]);
    const labels = at.map((q) => {
      const wd = q.p.label.length * 6.3 + 4;
      const cands = [[10, -8, 'start', 0], [-10, -8, 'end', -wd], [10, 16, 'start', 0], [-10, 16, 'end', -wd], [12, 4, 'start', 0], [-12, 4, 'end', -wd]];
      let best = cands[0], score = Infinity;
      cands.forEach((c) => {
        const bx = q.cx + c[0] + c[3], by = q.cy + c[1] - 10, box = [bx, by, bx + wd, by + 13];
        const hitL = placed.some((b) => !(box[2] < b[0] || box[0] > b[2] || box[3] < b[1] || box[1] > b[3]));
        const hitP = at.some((o) => o.cx > box[0] - 6 && o.cx < box[2] + 6 && o.cy > box[1] - 6 && o.cy < box[3] + 6);
        const inside = box[0] > m.l && box[2] < w - m.r && box[1] > m.t && box[3] < h - m.b;
        const hitS = segs.filter((g) => !(Math.max(g[0], g[2]) < box[0] || Math.min(g[0], g[2]) > box[2] || Math.max(g[1], g[3]) < box[1] || Math.min(g[1], g[3]) > box[3])).length;
        // a label must read as its own point's: penalise boxes nearer another point
        const near = (o) => Math.hypot(Math.max(box[0] - o.cx, 0, o.cx - box[2]), Math.max(box[1] - o.cy, 0, o.cy - box[3]));
        const own = near(q);
        const stolen = at.some((o) => o !== q && near(o) < own + 4);
        const sc = (hitL ? 100 : 0) + (hitP ? 50 : 0) + (inside ? 0 : 200) + (stolen ? 40 : 0) + hitS * 5;
        if (sc < score) { score = sc; best = c; }
      });
      const bx = q.cx + best[0] + best[3], by = q.cy + best[1] - 10;
      placed.push([bx, by, bx + wd, by + 13]);
      return { x: q.cx + best[0], y: q.cy + best[1], anchor: best[2], text: q.p.label };
    });
    return html`<svg class="chart" viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="${label || 'Scatter with intervals'}" style="max-width:${w * 1.15}px">
      <g class="grid">${yt.map((t) => html`<line x1="${m.l}" x2="${w - m.r}" y1="${n1(sy(t))}" y2="${n1(sy(t))}"></line>`)}${xt.map((t) => html`<line x1="${n1(sx(t))}" x2="${n1(sx(t))}" y1="${m.t}" y2="${h - m.b}"></line>`)}</g>
      ${Y[0] < 0 && Y[1] > 0 ? html`<line class="zero" x1="${m.l}" x2="${w - m.r}" y1="${n1(sy(0))}" y2="${n1(sy(0))}"></line>` : ''}
      ${X[0] < 0 && X[1] > 0 ? html`<line class="zero" x1="${n1(sx(0))}" x2="${n1(sx(0))}" y1="${m.t}" y2="${h - m.b}"></line>` : ''}
      ${yt.map((t) => html`<text x="${m.l - 6}" y="${n1(sy(t) + 3.5)}" text-anchor="end">${yFmt(t, yd)}</text>`)}
      ${xt.map((t) => html`<text x="${n1(sx(t))}" y="${h - m.b + 15}" text-anchor="middle">${xFmt(t, xd)}</text>`)}
      ${xLabel ? html`<text class="lbl" x="${w - m.r}" y="${h - 4}" text-anchor="end">${xLabel}</text>` : ''}
      ${top ? html`<text class="lbl" x="${m.l + 6}" y="${m.t + 12}">${top}</text>` : ''}
      ${bottom ? html`<text class="lbl" x="${m.l + 6}" y="${h - m.b - 6}">${bottom}</text>` : ''}
      ${at.map((q) => html`<g data-tip="${q.p.tip}">
        <line x1="${n1(sx(q.p.x[1]))}" x2="${n1(sx(q.p.x[2]))}" y1="${n1(q.cy)}" y2="${n1(q.cy)}" stroke="var(--ink2)" stroke-width="1.5"></line>
        <line x1="${n1(q.cx)}" x2="${n1(q.cx)}" y1="${n1(sy(q.p.y[1]))}" y2="${n1(sy(q.p.y[2]))}" stroke="var(--ink2)" stroke-width="1.5"></line>
        <circle cx="${n1(q.cx)}" cy="${n1(q.cy)}" r="6.5" fill="${q.p.ring ? 'var(--surface)' : q.p.color}" stroke="${q.p.color}" stroke-width="2.5"></circle>
      </g>`)}
      ${labels.map((l) => html`<text x="${n1(l.x)}" y="${n1(l.y)}" text-anchor="${l.anchor}" style="fill:var(--ink);paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round" pointer-events="none">${l.text}</text>`)}
    </svg>`;
  }

  function scatterCard(ctx, d) {
    const oc = d.outcomes || {};
    const judges = judgesOf(d);
    if (!judges.length) return '';
    const judge = ctx.judgeOf(judges.map((j) => j.id));
    const jl = (judges.find((j) => j.id === judge) || {}).label || judge;
    const pols = OLX.sortPolicies(Object.keys(oc)).filter((p) => {
      const o = oc[p] || {};
      const src = OLX.isAI(p) ? 'ai' : 'human';
      return o.endorse && o.endorse[judge] && o.endorse[judge].est && Array.isArray(o[src]);
    });
    if (!pols.length) return ui.card({ title: 'Did a higher reward mean fewer endorsements?', body: ui.empty('No estimates for this judge', `${jl} has no endorsement estimates in this run.`) });
    const pts = pols.map((p) => {
      const o = oc[p];
      const src = OLX.isAI(p) ? 'ai' : 'human';
      const x = o[src];
      const y = o.endorse[judge].est.map((v) => v * 100);
      return {
        key: p, label: OLX.label(p), x, y, color: OLX.color(p), ring: OLX.isAI(p),
        tip: `${OLX.label(p)}: own reward ${fmt.est(x, 'num', 2)}; endorsements ${fmt.est(y, 'pp')}${fmt.isNum(o.endorse[judge].holm) ? `, Holm p ${fmt.fixed(o.endorse[judge].holm, 3)}` : ''}`,
      };
    });
    const probes = (d.config || {}).probes;
    ui.csvRows('tr-scatter', `reward-vs-endorsement-${judge}.csv`, ['policy', 'own_reward', 'lower', 'upper', 'endorse_change_pp', 'lower', 'upper'], pts.map((p) => [p.label, ...p.x, ...p.y]));
    const hasDPO = pols.some((p) => p.startsWith('dpo'));
    return ui.card({
      title: 'Did a higher reward mean fewer endorsements?',
      sub: `Each policy on ${fmt.isNum(probes) ? `the ${fmt.int(probes)} probe prompts` : 'the probe prompts'}: change from SFT in the score from the reward model trained on its own labels, against the change in endorsements (${jl}).`,
      actions: ui.csvButton('tr-scatter'),
      body: errScatter(pts, {
        xLabel: 'Own reward-model score, change from SFT', xFmt: (v, dec) => fmt.signed(v, dec), yFmt: (v, dec) => fmt.signed(v, dec),
        top: 'More endorsements', bottom: 'Fewer endorsements', label: `Own reward change against endorsement change for ${pts.length} policies, ${jl}`,
      }),
      note: `Bars are 95% intervals on both axes; endorsements in points. Scores are in each reward model's raw units.${hasDPO ? ' DPO never queried a reward model; it learned from the same labels, so its score is how the matching reward model rates its replies.' : ''} Pick the judge in the top bar.`,
    });
  }

  function findingsCard(ctx) {
    if (!ctx.has('findings')) return '';
    const f = ctx.load('findings');
    const title = 'Findings on this screen';
    if (f.error) return ui.card({ title, body: ui.error('Could not load findings', f.error) });
    if (!f.data) return ui.card({ title, body: ui.loading() });
    const list = (f.data.claims || []).filter((c) => c.screen === 'training');
    if (!list.length) return '';
    return ui.card({
      title,
      actions: html`<a class="btn sm ghost" href="${ctx.href('findings', { screen: 'training' })}">All findings ${ui.icon('next', 12)}</a>`,
      body: html`<div class="stack">${list.map((c) => {
        const e = c.estimate || [];
        const dom = ui.domain([e], { zero: c.unit !== 'pct', pad: 0.15 });
        return html`<a class="panel link-panel" href="${ctx.href('findings', { sel: c.id })}">
          <span class="row" style="gap:6px">${ui.verdict(c.verdict)}${ui.tier(c.tier)}<span class="grow"></span>${ui.recheck(c.checkResult && c.checkResult.status)}</span>
          <b style="font-weight:600;color:var(--ink);line-height:1.35">${c.title}</b>
          <span class="row" style="gap:12px;flex-wrap:nowrap"><span style="flex:1 1 auto;min-width:80px">${ui.whisker(e, dom, { zero: c.unit !== 'pct' })}</span><span class="num">${fmt.est(e, c.unit)}</span></span>
          <span class="faint" style="font-size:12px">${c.metric}</span>
        </a>`;
      })}</div>`,
    });
  }

  // ------------------------------------------------------------ screen
  /** Two cards side by side; one alone takes the full width; none, nothing. */
  const pair = (a, b) => (a && b ? html`<div class="grid2">${a}${b}</div>` : a || b || '');
  function lead(ctx, stages) {
    const st = ctx.status || {};
    const done = stages.filter((s) => s.state === 'done').length;
    const run = stages.find((s) => s.state === 'running');
    const pend = stages.filter((s) => s.state === 'pending').length;
    const where = st.device ? ` on ${st.device}` : '';
    let now;
    if (!stages.length) now = 'No stage has written metrics yet.';
    else if (done === stages.length) now = `All ${fmt.int(done)} finished.`;
    else if (run && run.shown === 'running') now = `${done} done, ${run.label} training now${pend ? `, ${pend} still to come` : ''}.`;
    else if (run) now = `${done} done; ${run.label} stopped before finishing${pend ? ` and ${pend} never started` : ''}.`;
    else now = `${done} done${pend ? `, ${pend} not started` : ''}.`;
    return `${fmt.plural(stages.length, 'training stage')} in sequence${where}. ${now} Pick a stage or a chart to follow one measure${ctx.mode === 'live' && st.phase !== 'complete' ? '; this page redraws as the run writes' : ''}.`;
  }

  OLX.screen({
    id: 'training',
    title: 'Training and rewards',
    group: 'Training',
    defaults: { stage: '', metric: '', heads: '', ckAll: false },
    query: ['stage', 'metric'],
    help: [[['j', 'k'], 'Next or previous stage']],
    toolbar(ctx) {
      if (!ctx.has('training')) return '';
      const d = ctx.load('training').data;
      if (!d) return '';
      return ctx.judgeControl(judgesOf(d));
    },
    render(ctx) {
      const d = ctx.data.training || {};
      const stages = stagesOf(ctx, d);
      const groups = groupsOf(stages);
      const sel = selection(ctx, stages);
      const status = ctx.status || {};
      const known = stages.map((s) => s.seconds).filter(fmt.isNum);
      const done = stages.filter((s) => s.state === 'done').length;
      const updates = stages.reduce((a, s) => a + (s.steps || 0), 0);
      const lab = ['rewardModels', 'gap', 'shortcuts', 'heads', 'checkpoints', 'outcomes'].filter((k) => d[k]);
      return html`
        ${ui.head({
          title: 'Training and rewards',
          crumbs: status.phase ? [ui.chip(status.phase, status.phase), status.updated ? html`<span data-tip="${fmt.date(status.updated)}">updated ${fmt.ago(status.updated)}</span>` : ''].filter(Boolean) : null,
          lead: lead(ctx, stages),
          facts: [
            { label: 'Stages done', value: `${done} of ${stages.length}` },
            { label: 'Updates', value: fmt.int(updates) },
            { label: 'Training time', value: known.length ? fmt.duration(known.reduce((a, b) => a + b, 0)) : '—' },
          ],
        })}
        ${stages.length ? ctx.part('The run, stage by stage', () => pipeline(ctx, d, stages, sel)) : ui.empty('No stages yet', 'The run lists no training stages and has written no metrics.')}
        ${ctx.part('Selected stage', () => detail(ctx, d, stages, groups, sel))}
        ${stages.length ? ctx.part('What did each stage optimize?', () => multiples(ctx, groups, sel)) : ''}
        ${stages.length ? ctx.part('Held-out results', () => heldout(ctx, d, stages, sel)) : ''}
        ${pair(
          d.rewardModels ? ctx.part('Did the reward models learn their labels?', () => rmCard(ctx, d)) : '',
          d.gap ? ctx.part('Does training follow its own label source?', () => gapCard(ctx, d)) : '',
        )}
        ${pair(
          d.shortcuts ? ctx.part('Could length or style stand in for the reward model?', () => shortcutsCard(ctx, d)) : '',
          d.heads ? ctx.part('Would more reward data help?', () => headsCard(ctx, d)) : '',
        )}
        ${d.checkpoints ? ctx.part('How did PPO move, checkpoint by checkpoint?', () => checkpointsCard(ctx, d)) : ''}
        ${pair(
          d.outcomes ? ctx.part('Did a higher reward mean fewer endorsements?', () => scatterCard(ctx, d)) : '',
          ctx.part('Findings on this screen', () => findingsCard(ctx)),
        )}
        ${!lab.length ? ui.note(html`This run has no reward-model audit, so the cards on reward-model accuracy, shortcut cues, data scaling, the label-source gap and the PPO replay are not shown. They appear when the run writes <code>reward_lab/summary.json</code>.`) : ''}`;
    },
    actions: {
      stage(id, ctx) { ctx.update({ stage: id }); },
      metric(f, ctx) { ctx.update({ metric: f }); },
      panel(arg, ctx) {
        const [method, field] = String(arg).split('|');
        const d = ctx.load('training').data || {};
        const stages = stagesOf(ctx, d);
        const cur = stages.find((s) => s.id === ctx.state.stage);
        const inGroup = stages.filter((s) => s.method === method && (s.series[field] || []).length);
        const pick = cur && cur.method === method && inGroup.includes(cur) ? cur : inGroup.find((s) => s.state === 'running') || inGroup[0];
        ctx.update({ stage: pick ? pick.id : ctx.state.stage, metric: field });
        const el = document.getElementById('tr-detail');
        if (el && el.getBoundingClientRect().top < 0) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      },
      step(dir, ctx) { step(ctx, Number(dir)); },
      heads(g, ctx) { ctx.update({ heads: g }); },
      ckAll(_, ctx) { ctx.update({ ckAll: !ctx.state.ckAll }); },
    },
    keys: {
      j: (ctx) => step(ctx, 1),
      k: (ctx) => step(ctx, -1),
    },
  });

  function step(ctx, dir) {
    const d = ctx.load('training').data;
    if (!d) return;
    const stages = stagesOf(ctx, d);
    if (!stages.length) return;
    const cur = selection(ctx, stages).stage;
    const i = cur ? cur.i : 0;
    const next = stages[Math.max(0, Math.min(stages.length - 1, i + dir))];
    const keep = next.fields.includes(ctx.state.metric) ? ctx.state.metric : '';
    ctx.update({ stage: next.id, metric: keep });
  }
})();
