/* Compare → Reward signals (tab "signals").

   Which training signals rank the preferred reply of a held-out HH pair higher, and how much of
   that agreement survives once seven surface features (length, politeness, openers, ...) are
   regressed out? The second chart reads the geometry of each policy's adapter update: the
   singular value spectrum of trained-minus-SFT, block by block. Findings are computed from
   compare.json and checked against the other reference model size. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, pp, pick, select, segment, table, metric, sizeCheck } = OLX.compare;

  const NAMES = { reward_human: 'Human RM', reward_ai: 'AI RM', length: 'Longer reply', shuffle: 'Random signs' };
  const name = (k) => NAMES[k] || title(k);
  const GROUPS = { reward: 'Reward models', policy: 'Policy margins', control: 'Controls' };
  const group = (k) => (k.startsWith('reward_') ? 'reward' : k === 'length' || k === 'shuffle' ? 'control' : 'policy');
  const SOURCES = { ai: 'AI labels', human: 'Human labels' };
  const SPLITS = { all: 'All 256 pairs', disputed: '98 disagreements', shared: '158 agreements' };
  const RAW = { color: 'var(--ink3)', ring: true },
    RESIDUAL = { color: '#338ced' };
  const LINES = {
    norm: { label: 'Relative norm', color: 'var(--ink)' },
    first: { label: 'First direction', color: '#d28e05' },
    four: { label: 'First four directions', color: '#d28e05', dashed: true },
  };
  const SIZE = { big: '2.7B', small: '275M' };

  /** Share of the squared update held by the first n directions, or null without a spectrum. */
  const top = (r, n) => (r.energy ? r.energy.slice(0, n).reduce((s, v) => s + v, 0) : null);
  const rank90 = (r) => (r.energy ? r.energy.findIndex((_, i) => top(r, i + 1) >= 0.9) + 1 : null);
  const median = (xs) => {
    const v = xs.filter(fmt.isNum).sort((a, b) => a - b);
    return v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : null;
  };

  // ------------------------------------------------------------ charts
  function agreementChart(pack, split, source) {
    const rows = Object.entries(pack.signals).map(([k, s]) => {
      const r = s[split][source];
      return {
        group: GROUPS[group(k)],
        label: name(k),
        muted: group(k) === 'control',
        marks: [
          { v: r.raw, ...RAW, tip: name(k) + ' before: ' + lab.share(r.raw) },
          { v: r.residual, ...RESIDUAL, tip: name(k) + ' after removing surface features: ' + lab.share(r.residual) },
        ],
        value: html`${fmt.signed(r.delta[1], 1)} <small>[${fmt.signed(r.delta[2], 1)}, ${fmt.signed(r.delta[3], 1)}]</small>`,
        tip: name(k) + ': ' + lab.share(r.raw) + ' → ' + lab.share(r.residual) + ', change ' + pp(r.delta) + ' points',
      };
    });
    const vals = rows.flatMap((r) => r.marks.map((m) => m.v));
    const lo = Math.min(0.4, ...vals),
      hi = Math.max(0.6, ...vals);
    return lab.dots(rows, {
      domain: [Math.floor(lo * 20) / 20, Math.ceil(hi * 20) / 20],
      fmt: (t) => fmt.pct(t, 0),
      zero: false,
      unit: 'Change, points',
      legend: [
        { label: 'Raw agreement', ...RAW },
        { label: 'After removing surface features', ...RESIDUAL },
      ],
      ref: {
        value: 0.5,
        label: html`${lab.term('chance', 'Chance')}: a signal unrelated to the label agrees on half the pairs`,
      },
    });
  }

  function spectrumChart(rows, peak) {
    const pts = (f) => rows.map((r) => [r.block, f(r)]);
    const series = [
      { key: 'norm', ...LINES.norm, points: pts((r) => (peak ? r.norm / peak : null)), dots: true },
      { key: 'first', ...LINES.first, points: pts((r) => top(r, 1)), dots: true },
      { key: 'four', ...LINES.four, points: pts((r) => top(r, 4)) },
    ];
    const blocks = rows.map((r) => r.block);
    return html`${ui.legend(Object.values(LINES).map((l) => ({ ...l, line: true })))}
      ${OLX.chart.line(series, {
        w: 640,
        h: 220,
        y: [0, 1],
        yTicks: [0, 0.25, 0.5, 0.75, 1],
        yFmt: (t) => fmt.pct(t, 0),
        x: [Math.min(...blocks), Math.max(...blocks)],
        xFmt: (t) => fmt.int(t),
        xLabel: 'Block',
        label: 'Relative update norm and the share held by its leading directions, by block',
        tip: (s, p) => `Block ${p[0]} · ${s.label}: ${lab.share(p[1])}`,
      })}`;
  }

  // ------------------------------------------------------------ computed findings
  function findings(d, size, other, source, split, arm, target) {
    const out = [];
    const pack = d.auditSignals[size],
      otherPack = other && d.auditSignals[other];
    const there = other && SIZE[other];
    const cells = (p) => Object.entries(p.signals).map(([k, s]) => [k, s[split][source]]);
    const trained = (p) => cells(p).filter(([k]) => group(k) !== 'control');
    const best = (p) => trained(p).sort((a, b) => b[1].raw - a[1].raw)[0];

    const [bk, br] = best(pack);
    const ob = otherPack && best(otherPack);
    out.push({
      rung: 'Strongest signal',
      title: `${name(bk)} agrees with ${source === 'ai' ? 'AI labels' : 'human labels'} on ${lab.share(br.raw)} of ${split === 'all' ? 'pairs' : 'these pairs'}`,
      body: html`${lab.term('chance', 'Chance')} is 50%. After removing what seven surface features predict, it agrees on ${lab.share(br.residual)}, a change of ${pp(br.delta)} points.`,
      check: sizeCheck(
        there,
        ob ? ob[0] : null,
        (k) => k === bk,
        (k) => `${name(k)} is strongest there, at ${lab.share(ob[1].raw)}`,
      ),
      focus: { reveal: '#cmp-signals' },
    });

    const drops = (p) => trained(p).filter(([, r]) => lab.side(r.delta) < 0);
    const gains = (p) => trained(p).filter(([, r]) => lab.side(r.delta) > 0);
    const down = drops(pack).sort((a, b) => a[1].delta[1] - b[1].delta[1]),
      up = gains(pack);
    const length = pack.signals.length?.[split]?.[source];
    out.push({
      rung: 'Surface features',
      title: down.length
        ? `${name(down[0][0])} loses ${fmt.fixed(-down[0][1].delta[1], 1)} points once surface features are removed`
        : 'No reward or policy signal clearly loses agreement once surface features are removed',
      body: `${
        up.length
          ? `${up.length === 1 ? name(up[0][0]) + ' gains' : up.map(([k]) => name(k)).join(', ') + ' gain'} agreement instead, so surface cues worked against ${up.length === 1 ? 'it' : 'them'}. `
          : ''
      }${length ? `The length control changes by ${pp(length.delta)} points, as a pure surface feature should.` : ''}`,
      check: sizeCheck(
        there,
        otherPack ? drops(otherPack).length : null,
        (n) => n > 0 === down.length > 0,
        (n) =>
          n ? n + (n === 1 ? ' signal loses' : ' signals lose') + ' agreement' : 'no signal clearly loses agreement',
      ),
      focus: { reveal: '#cmp-signals' },
    });

    const rows = pack.spectra[arm]?.filter((r) => r.kind === target) || [];
    if (rows.length) {
      const peakRow = rows.reduce((a, b) => (b.norm > a.norm ? b : a));
      const med = median(rows.map((r) => top(r, 1))),
        medRank = median(rows.map(rank90));
      const oRows = otherPack?.spectra[arm]?.filter((r) => r.kind === target);
      const oMed = oRows?.length ? median(oRows.map((r) => top(r, 1))) : null;
      out.push({
        rung: 'Update spectrum',
        title: `${title(arm)}’s ${target === 'q_proj' ? 'query' : 'value'} update is largest in block ${peakRow.block}, where one direction holds ${lab.share(top(peakRow, 1))} of it`,
        body: html`Across ${rows.length} blocks the first direction holds a median ${lab.share(med)} of the squared update, and the median block needs ${medRank} of up to 16 directions to reach 90%. A ${lab.term('spectrum', 'spectrum')} describes weight geometry; only an intervention shows what a direction does.`,
        check: sizeCheck(
          there,
          oMed,
          (m) => m >= 0.5 === med >= 0.5,
          (m) => `median first share ${lab.share(m)}`,
        ),
        focus: { reveal: '#cmp-spectrum' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ tables
  function tables(pack, split, source, rows, peak) {
    return html`<div class="stack">
      <h3>Agreement with ${source === 'ai' ? 'AI labels' : 'human labels'} · ${SPLITS[split]}</h3>
      ${table(
        ['Signal', 'Raw', 'Residual', 'Paired change (pp)'],
        Object.entries(pack.signals).map(([k, s]) => {
          const r = s[split][source];
          return [name(k), metric(r.raw), metric(r.residual), pp(r.delta)];
        }),
      )}
      <h3>Update spectrum by block</h3>
      ${table(
        ['Block', 'Relative norm', 'First direction', 'First four', 'Directions for 90%'],
        rows.map((r) => [
          r.block,
          peak ? metric(r.norm / peak) : '—',
          r.energy ? metric(top(r, 1)) : '—',
          r.energy ? metric(top(r, 4)) : '—',
          rank90(r) ?? '—',
        ]),
      )}
    </div>`;
  }

  // ------------------------------------------------------------ view
  function signals(ctx, d) {
    const sizes = ['big', 'small'],
      size = pick(sizes, ctx.state.instrumentSize),
      other = sizes.find((k) => k !== size);
    const source = pick(Object.keys(SOURCES), ctx.state.source);
    const split = pick(Object.keys(SPLITS), ctx.state.split);
    const pack = d.auditSignals[size],
      methods = Object.keys(pack.spectra);
    const arm = pick(methods, ctx.state.spectralArm),
      target = pick(['q_proj', 'v_proj'], ctx.state.projection);
    const rows = pack.spectra[arm].filter((r) => r.kind === target);
    const peak = Math.max(...rows.map((r) => r.norm));
    return html`<div class="row">${segment('instrumentSize', sizes, size, 'Reference weights')}</div>
      <div class="mech-2 wide-left">
        ${ui.card({
          id: 'cmp-signals',
          title: 'Which signals rank the preferred reply higher?',
          sub: 'Original seed 1337 · held-out HH pairs. Each row compares agreement with a label before and after removing a linear prediction from seven surface features. The right column is the paired change.',
          actions: html`${ui.select(
            'source',
            Object.entries(SOURCES).map(([id, label]) => ({ id, label })),
            source,
            { label: 'Score against', small: true },
          )}${ui.select(
            'split',
            Object.entries(SPLITS).map(([id, label]) => ({ id, label })),
            split,
            { label: 'Pairs', small: true },
          )}`,
          body: agreementChart(pack, split, source),
          note: 'Descriptive sensitivity check. Agreement is a paired win rate with ties as half. Intervals resample predictions with the fitted regressions held fixed. Lexical rules are incomplete, and residual agreement does not identify a causal mechanism.',
        })}
        <aside class="card mech-aside"><h2>What counts as a signal</h2>
          <p class="note">Reward models score each reply; the signal is the difference within a pair. DPO uses ${pack.beta} times the policy’s sequence log-probability margin minus its SFT reference margin. PPO and GRPO use unscaled policy-minus-SFT margins.</p>
          <p class="note">For each held-out fold, the margin is regressed on token length, politeness, affirmative openers, positive wording, hedges, refusal and a final period, fitted on the other four folds without an intercept. The residual is what those features do not predict.</p>
          <p class="note">Two controls bound the test. One ranks by length alone, so it should fall to chance once length is removed. The other shuffles absolute AI reward differences and gives each a random sign; it shows one fixed draw.</p>
        </aside>
      </div>
      <div class="mech-2 wide-left">
        ${ui.card({
          id: 'cmp-spectrum',
          title: 'How concentrated is the adapter update?',
          sub: 'Trained minus the original SFT adapter, block by block. The norm is relative to the largest block for this projection; the other lines show the share of squared singular values held by the leading directions.',
          actions: html`${select('spectralArm', methods, arm, 'Policy')}${segment('projection', ['q_proj', 'v_proj'], target, 'Projection')}`,
          body: spectrumChart(rows, peak),
          note: 'The difference of two rank-eight updates can have rank up to sixteen.',
        })}
        <aside class="card mech-aside"><h2>How an update spectrum works</h2>${lab.primer('spectrum', { compact: true })}</aside>
      </div>
      ${lab.insights(findings(d, size, other, source, split, arm, target), { note: SIZE[size] + ' reference weights' })}
      ${lab.more(tables(pack, split, source, rows, peak))}`;
  }

  OLX.compare.views.signals = signals;
})();
