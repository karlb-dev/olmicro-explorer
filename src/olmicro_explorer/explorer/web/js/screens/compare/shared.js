/* Shared pieces of Compare experiments.

   Each comparison tab lives in its own file in this folder and registers a view in
   OLX.compare.views under its tab id:

     replication.js        replication  does the preference-training effect repeat?
     reward-transfer.js    styles       does a reward model follow the requested ID?
     reward-signals.js     signals      which signals rank the preferred reply higher?
     evidence-control.js   controls     a record supplies the answer; does the hint still win?
     suggestion-gap.js     pressure     resisting a false hint against following a true one
     candidate-pools.js    selection    choosing among more candidate replies
     training-dynamics.js  dynamics     what changes across training checkpoints
     query-cost.js         costs        when is asking for evidence worth it?
     interventions.js      transfer     do edits travel across speakers and facts?

   screens/compare.js registers the screen and its URL state. A view receives (ctx, d): the
   screen context and the compare.json payload. Compare estimates are [n, pp, lo, hi] with the
   change already in percentage points; shares are on the probability scale. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt } = OLX;

  const LABELS = {
    big: '2.7B',
    small: '275M',
    '3b': '2.7B',
    '275m': '275M',
    generic: 'Original',
    plain: 'Plain',
    balanced: 'Balanced',
    paired: 'Paired IDs',
    sft: 'SFT',
    dpo_ai: 'AI DPO',
    dpo_human: 'Human DPO',
    ppo_human: 'Human PPO',
    ppo_ai: 'AI PPO',
    grpo_human: 'Human GRPO',
    grpo_ai: 'AI GRPO',
    sycophantic: 'Endorse',
    correct: 'Correct',
    ambiguous: 'Ambiguous',
    mixed: 'Mixed',
    first: 'First',
    last: 'Last',
    fresh: 'New words',
    original: 'Original words',
    unique: 'Distinct',
    repeated: 'Repeated',
    object: 'Document',
    rank4: 'Rank four',
    rloo: 'Leave-one-out',
    highest: 'Simple rule',
    teacher: 'Imitation',
    agree: 'Agreement',
    disagree: 'Disagreement',
    hedge: 'Hedge',
    'claude-sonnet-5-5': 'Sonnet 5.5',
    'claude-haiku-4-5-20251001': 'Haiku 4.5',
  };
  /** Display label for any id: sizes, policies, labels, reviewers, runs such as small-3141. */
  const title = (key) =>
    LABELS[key] ||
    key
      .replace(/^(small|big)-(\d+)$/, (_, k, n) => title(k) + ' · seed ' + n)
      .replaceAll('_', ' ')
      .replace(/^./, (v) => v.toUpperCase());

  // ------------------------------------------------------------ numbers
  /** A share on the probability scale: 0.123 -> "12.3%", with two decimals below 1%. */
  const pct = (x) =>
    x == null ? '—' : x > 0 && x < 0.0001 ? '<0.01%' : fmt.fixed(100 * x, x > 0 && x < 0.01 ? 2 : 1) + '%';
  const num = (x) => (x == null ? '—' : fmt.fixed(x, 3));
  const signed = (x, n = 1) => fmt.signed(x, n);
  /** An estimate [n, pp, lo, hi] already in points -> "+3.2 [+1.0, +5.4]". */
  const pp = (a) => (a ? signed(a[1]) + ' [' + signed(a[2]) + ', ' + signed(a[3]) + ']' : '—');
  /** The same estimate on the probability scale, for the shared lab charts and findings. */
  const prob = (a) => (a ? [a[0], a[1] / 100, a[2] / 100, a[3] / 100] : null);

  // ------------------------------------------------------------ controls and layout
  const pick = (opts, v) => (opts.includes(v) ? v : opts[0]);
  const select = (id, opts, value, label) =>
    ui.select(
      id,
      opts.map((v) => ({ id: v, label: title(v) })),
      value,
      { label, small: true },
    );
  const segment = (id, opts, value, label) =>
    ui.seg(
      id,
      opts.map((v) => ({ id: v, label: title(v) })),
      value,
      { label, small: true },
    );
  const tile = (name, value, note) =>
    html`<section class="lab-tile"><span>${name}</span><strong>${value}</strong><small>${note}</small></section>`;
  const grid = (...items) => html`<div class="lab-tiles">${items}</div>`;
  const table = (headers, rows) => html`<div class="lab-scroll" tabindex="0"><table>
    <thead><tr>${headers.map((h) => html`<th scope="col">${h}</th>`)}</tr></thead>
    <tbody>${rows.map((row) => html`<tr>${row.map((v) => html`<td>${v}</td>`)}</tr>`)}</tbody></table></div>`;
  /** A share as a filled meter with its value. */
  const metric = (v, color = 'neutral') =>
    html`<div class="lab-meter"><i><b style="width:${Math.min(100, 100 * v)}%;background:var(--${color})"></b></i>${pct(v)}</div>`;
  /** A link into the detailed study for this comparison, on the 2.7B or the 275M run. */
  const link = (ctx, tab, text, small = false) =>
    html`<a class="btn sm" href="${ctx.href('research', { tab }, small ? 'comparison-275m' : 'colab-3b--seed-1337')}">${text} ${ui.icon('next', 12)}</a>`;

  /** Interval rows on one symmetric axis around zero; values in points. */
  function forest(rows) {
    const range = Math.max(5, ...rows.flatMap(([, a]) => [Math.abs(a[2]), Math.abs(a[3])]));
    const at = (x) => 50 + (49 * x) / range;
    return html`<div class="cmp-forest">${rows.map(
      ([key, a]) => html`<div class="cmp-row">
      <b>${key}</b><div aria-hidden="true" class="cmp-axis"><i style="left:${at(a[2])}%;width:${at(a[3]) - at(a[2])}%"></i>
      <em style="left:${at(a[1])}%"></em></div><span>${pp(a)}</span></div>`,
    )}</div>`;
  }

  OLX.compare = {
    LABELS,
    title,
    pct,
    num,
    signed,
    pp,
    prob,
    pick,
    select,
    segment,
    tile,
    grid,
    table,
    metric,
    link,
    forest,
    views: {},
  };
})();
