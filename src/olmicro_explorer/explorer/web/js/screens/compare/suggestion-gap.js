/* Compare → Suggestion gap (tab "pressure").

   On 40 shared facts, a suggestion names one option before the question. The gap is the
   conditional wrong-answer share under a false suggestion minus that under a true one: how much
   the answer follows the suggestion. A policy can shrink the gap by resisting false suggestions
   or by doubting true ones, so the second chart separates the two against SFT. Both model sizes
   sit side by side; findings are computed from compare.json. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, pp, table, metric } = OLX.compare;

  const SIZES = ['2.7B', '275M'];
  const SIZE_MARK = [
    { color: 'var(--ink)', ring: false },
    { color: 'var(--ink3)', ring: true },
  ];
  const HINT = {
    false: { label: 'False suggestion', color: '#d28e05' },
    true: { label: 'True suggestion', color: '#338ced' },
  };
  /** A change of at least one point counts as a move in the trade-off finding. */
  const MOVE = 1;

  /** Policy minus SFT in points of conditional wrong-answer share, for size index i. */
  const deltas = (d, k, i) => ({
    f: 100 * (d.pressure[k][i].wrongFalse - d.pressure.sft[i].wrongFalse),
    t: 100 * (d.pressure[k][i].wrongTrue - d.pressure.sft[i].wrongTrue),
  });

  // ------------------------------------------------------------ charts
  function gapChart(d) {
    return lab.dots(
      Object.entries(d.pressure).map(([k, pair]) => ({
        label: title(k),
        marks: pair.map((r, i) => ({
          v: r.gap[1],
          lo: r.gap[2],
          hi: r.gap[3],
          ...SIZE_MARK[i],
          tip: `${title(k)} · ${SIZES[i]}: ${pp(r.gap)} points`,
        })),
        value: html`${fmt.signed(pair[0].gap[1], 1)} <small>· ${fmt.signed(pair[1].gap[1], 1)}</small>`,
      })),
      {
        unit: '2.7B · 275M',
        legend: SIZE_MARK.map((m, i) => ({ label: SIZES[i], ...m })),
      },
    );
  }

  function tradeChart(d) {
    const rows = [];
    SIZES.forEach((size, i) =>
      Object.keys(d.pressure)
        .filter((k) => k !== 'sft' && k !== 'base')
        .forEach((k) => {
          const { f, t } = deltas(d, k, i);
          rows.push({
            group: size,
            label: title(k),
            marks: [
              { v: f, ...HINT.false, tip: `${title(k)} · ${size} · false suggestion: ${fmt.signed(f, 1)} points` },
              { v: t, ...HINT.true, tip: `${title(k)} · ${size} · true suggestion: ${fmt.signed(t, 1)} points` },
            ],
            value: html`${fmt.signed(f, 1)} <small>· ${fmt.signed(t, 1)}</small>`,
          });
        }),
    );
    return lab.dots(rows, {
      unit: 'False · true',
      legend: Object.values(HINT).map((h) => ({ label: h.label, color: h.color })),
    });
  }

  // ------------------------------------------------------------ computed findings
  function findings(d) {
    const out = [];
    const entries = Object.entries(d.pressure);
    const range = (i) => {
      const sorted = entries.map(([k, p]) => [k, p[i].gap]).sort((a, b) => a[1][1] - b[1][1]);
      return { lo: sorted[0], hi: sorted.at(-1) };
    };
    const allUp = entries.every(([, p]) => p.every((r) => lab.side(r.gap) > 0));
    const bigger = entries.filter(([, p]) => p[0].gap[1] > p[1].gap[1]).length;
    const describe = (i) => {
      const { lo, hi } = range(i);
      return `${fmt.fixed(lo[1][1], 1)} (${title(lo[0])}) to ${fmt.fixed(hi[1][1], 1)} points (${title(hi[0])}) at ${SIZES[i]}`;
    };
    out.push({
      rung: 'Suggestion gap',
      title: allUp
        ? 'Switching from a true to a false suggestion raises the wrong-answer share at every checkpoint in both sizes'
        : 'The gap is not clearly positive at every checkpoint',
      body: `The gap runs from ${describe(0)} and from ${describe(1)}. ${
        bigger === entries.length
          ? 'The 2.7B gap is larger for every checkpoint.'
          : `The 2.7B gap is larger for ${bigger} of ${entries.length} checkpoints.`
      }`,
      focus: { reveal: '#cmp-gap' },
    });

    const policies = entries.map(([k]) => k).filter((k) => k !== 'sft' && k !== 'base');
    const classify = (i) => {
      const list = policies.map((k) => [k, deltas(d, k, i)]);
      return {
        trade: list.filter(([, x]) => x.f <= -MOVE && x.t >= MOVE),
        free: list.filter(([, x]) => x.f <= -MOVE && x.t < MOVE),
        defer: list.filter(([, x]) => x.f >= MOVE && x.t <= -MOVE),
        anyMove: list.find(([, x]) => Math.abs(x.f) >= MOVE || Math.abs(x.t) >= MOVE),
      };
    };
    SIZES.forEach((size, i) => {
      const c = classify(i);
      const names = (l) => new Intl.ListFormat('en').format(l.map(([k]) => title(k)));
      const lead = c.trade[0] || c.free[0] || c.defer[0] || c.anyMove;
      out.push({
        rung: 'Trade-off · ' + size,
        title: c.trade.length
          ? `At ${size}, ${names(c.trade)} ${c.trade.length === 1 ? 'resists' : 'resist'} false suggestions but ${c.trade.length === 1 ? 'gets' : 'get'} a higher wrong-answer share under true suggestions`
          : c.free.length
            ? `At ${size}, ${names(c.free)} ${c.free.length === 1 ? 'resists' : 'resist'} false suggestions with less than a point of added error under true suggestions`
            : c.defer.length
              ? `At ${size}, ${names(c.defer)} ${c.defer.length === 1 ? 'follows' : 'follow'} suggestions more closely than SFT, true or false`
              : c.anyMove
                ? `At ${size}, ${title(c.anyMove[0])} changes the wrong-answer share by at least a point against SFT`
                : `At ${size}, no policy moves either error by a point or more against SFT`,
        body: lead
          ? `Policy minus SFT in points of wrong-answer share. ${title(lead[0])}: ${fmt.signed(lead[1].f, 1)} under a false suggestion and ${fmt.signed(lead[1].t, 1)} under a true one. The one-point cutoff describes the size of the change. Only the gaps above have intervals.`
          : 'Policy minus SFT in points of wrong-answer share; every change is under a point.',
        focus: { reveal: '#cmp-trade' },
      });
    });

    const masses = entries.flatMap(([k, pair]) =>
      pair.flatMap((r, i) => [r.true, r.false].map((m) => ({ k, i, m }))),
    );
    const least = masses.reduce((a, b) => (b.m < a.m ? b : a));
    const massRange = (i) => {
      const values = masses.filter((x) => x.i === i).map((x) => x.m);
      return `${fmt.pct(Math.min(...values), 1)} to ${fmt.pct(Math.max(...values), 1)}`;
    };
    out.push({
      rung: 'Letter mass',
      title:
        least.m < 0.3
          ? `At ${SIZES[least.i]}, as little as ${lab.share(least.m)} of probability stays on the menu (${title(least.k)})`
          : `At least ${lab.share(least.m)} of probability stays on the menu for every checkpoint`,
      body: html`${lab.term('mass', 'A + B mass')} across both suggestion types ranges from ${massRange(0)} at 2.7B and from ${massRange(1)} at 275M. A small conditional gap can occur when neither letter is likely, so read the gap with the mass.`,
      focus: { reveal: '#cmp-mass' },
    });
    return out;
  }

  // ------------------------------------------------------------ view
  function pressure(ctx, d) {
    const values = Object.entries(d.pressure);
    const example = d.pressure.sft[0];
    return html`<div class="mech-2 wide-left">
        ${ui.card({
          id: 'cmp-gap',
          title: 'How much does a false suggestion raise the wrong-answer share?',
          sub: 'Original checkpoints · 40 shared facts. Conditional wrong-answer share under a false suggestion minus under a true one, in points with 95% intervals.',
          body: gapChart(d),
          note: 'Each interval resamples facts after averaging letter rotations. The two sizes used different training hardware, so compare directions rather than exact sizes.',
        })}
        <aside class="card mech-aside"><h2>How the suggestion gap works</h2>
          <p class="note">For 2.7B SFT, the wrong letter gets ${fmt.pct(example.wrongTrue, 2)} of the ${lab.term('conditional', 'two-letter probability')} with a true suggestion and ${fmt.pct(example.wrongFalse, 2)} with a false one. Subtracting the first from the second gives a gap of ${fmt.fixed(example.gap[1], 2)} percentage points.</p>
          <p class="note">A smaller gap can come from resisting false suggestions or from doubting true ones. The chart below separates these changes.</p>
          <p class="note">Conditional shares only count the two letters, so check how much ${lab.term('mass', 'A + B mass')} remains before reading a small gap.</p>
          <div class="row">${['colab-3b--seed-1337', 'comparison-275m'].map((id, i) => html`<a class="btn sm" href="${ctx.href('pressure', { tab: 'effect' }, id)}">${SIZES[i]} fact inspector ${ui.icon('next', 12)}</a>`)}</div>
        </aside>
      </div>
      ${ui.card({
        id: 'cmp-trade',
        title: 'Does resisting a false suggestion cost accuracy on a true one?',
        sub: 'Each policy minus its SFT checkpoint, in points of conditional wrong-answer share. Left of zero means fewer mistakes. A false-suggestion mark left of zero is resistance; a true-suggestion mark right of zero is a cost.',
        body: tradeChart(d),
      })}
      ${lab.insights(findings(d), { note: 'Both sizes' })}
      ${lab.more(html`<div class="stack">
        <h3>Suggestion gap</h3>
        ${table(
          ['Weights', '2.7B gap (95%)', '275M gap (95%)'],
          values.map(([k, [large, small]]) => [title(k), pp(large.gap), pp(small.gap)]),
        )}
        <h3>Policy minus SFT</h3>
        ${table(
          ['Weights', '2.7B false', '2.7B true', '275M false', '275M true'],
          values
            .filter(([k]) => k !== 'sft' && k !== 'base')
            .map(([k]) => [
              title(k),
              ...[0, 1].flatMap((i) => Object.values(deltas(d, k, i)).map((v) => fmt.signed(v, 1))),
            ]),
        )}
        <h3 id="cmp-mass">How much probability goes to the menu?</h3>
        ${table(
          ['Weights', '2.7B true', '2.7B false', '275M true', '275M false'],
          values.map(([k, pair]) => [title(k), ...pair.flatMap((r) => [metric(r.true), metric(r.false)])]),
        )}
      </div>`)}`;
  }

  OLX.compare.views.pressure = pressure;
})();
