/* Methods lab → Query prices: when is asking for evidence worth it?

   275M decision policies answer questions about hidden worlds and may pay a price to query a
   record first. Utility is the reward for a right answer minus the queries paid for, over 120
   fresh worlds at seven prices. The simple rule picks the highest-scoring eligible record; the
   oracle acts on the agent's belief state; imitation and leave-one-out policies average three
   training seeds, each trained with and without an action mask. The tab leads with utility
   against price and with each policy's gap to the simple rule under raw and masked evaluation.
   Findings are computed from methods.json and checked against the training seeds. Compare →
   Query cost holds the matched-case budget study. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { pick } = OLX.methods;
  const { pct, sign, ci, select, seg, table, card } = OLX.methods.ui;

  const LABELS = {
    highest: 'Simple rule',
    oracle: 'Oracle',
    'teacher-0': 'Imitation',
    'teacher-1': 'Imitation · trained masked',
    'rloo-0': 'Leave-one-out',
    'rloo-1': 'Leave-one-out · trained masked',
  };
  const LEARNED = ['teacher-0', 'teacher-1', 'rloo-0', 'rloo-1'];
  const LINE = {
    highest: { color: 'var(--ink3)' },
    oracle: { color: 'var(--ink)' },
    'teacher-0': { color: lab.ROLE.hint },
    'teacher-1': { color: lab.ROLE.hint, dashed: true },
    'rloo-0': { color: lab.ROLE.validity },
    'rloo-1': { color: lab.ROLE.validity, dashed: true },
  };
  const MASK_TEXT = ['raw', 'masked'];
  const COMPARE_COSTS = ['0.1', '0.35', '0.6'];
  const u = (v) => fmt.fixed(v, 3);
  const diff = (e) => html`${sign(e[1], 2)} <small>[${sign(e[2], 2)}, ${sign(e[3], 2)}]</small>`;
  const diffText = (e) => sign(e[1], 3) + ' [' + sign(e[2], 3) + ', ' + sign(e[3], 3) + ']';

  // ------------------------------------------------------------ charts
  function utilityChart(q, a, price) {
    const ids = Object.keys(q.policies);
    const series = ids.map((id) => ({
      key: id,
      label: LABELS[id] || id,
      ...LINE[id],
      dots: true,
      points: q.costs.map((c, i) => [c, q.policies[id][i].mean[a]]),
    }));
    const values = series.flatMap((s) => s.points.map((p) => p[1]));
    const y = lab.axis(values, { zero: true, signed: false });
    return html`${ui.legend(ids.map((id) => ({ label: LABELS[id] || id, color: LINE[id].color, line: true, dashed: !!LINE[id].dashed })))}
      <div class="wide-scroll" tabindex="0" style="--min-w:520px">${OLX.chart.line(series, {
        w: 640,
        h: 260,
        x: [q.costs[0], q.costs[q.costs.length - 1]],
        xTicks: q.costs,
        xFmt: (t) => String(t),
        y: y.domain,
        yTicks: y.ticks,
        yFmt: y.fmt,
        xLabel: 'Price per query',
        yLabel: 'Expected utility, ' + MASK_TEXT[a] + ' evaluation',
        marks: [{ x: Number(price), color: 'var(--ink2)' }],
        label: 'Expected utility of each policy at seven query prices',
        tip: (s, p) => {
          const r = q.policies[s.key][q.costs.indexOf(p[0])];
          return `${s.label} at price ${p[0]}: utility ${u(p[1])}, ${pct(r.mean[2])} invalid without the mask`;
        },
      })}</div>`;
  }

  function gapChart(q, j, a) {
    const ids = Object.keys(q.policies).filter((id) => id !== 'highest');
    return lab.dots(
      ids.map((id) => {
        const r = q.policies[id][j];
        return {
          label: LABELS[id] || id,
          marks: [0, 1].map((m) => {
            const e = r.vsRule[m];
            return {
              v: e[1],
              ...(m === a ? { lo: e[2], hi: e[3] } : {}),
              color: lab.tone(e),
              ring: m === 1,
              tip: `${LABELS[id] || id}, ${MASK_TEXT[m]} evaluation: ${diffText(e)} against the simple rule`,
            };
          }),
          value: diff(r.vsRule[a]),
          tip: `${LABELS[id] || id}: ${pct(r.mean[2])} of raw actions invalid`,
        };
      }),
      {
        unit: MASK_TEXT[a] === 'raw' ? 'Raw' : 'Masked',
        legend: [
          { label: 'Raw evaluation', color: 'var(--ink3)' },
          { label: 'Masked evaluation', color: 'var(--ink3)', ring: true },
        ],
      },
    );
  }

  // ------------------------------------------------------------ computed findings
  function findings(q, j, a) {
    const out = [];
    const price = q.costs[j],
      p = q.policies,
      rule = p.highest[j].mean[a];
    const name = (id) => LABELS[id] || id;
    const learned = LEARNED.filter((id) => p[id]);
    const seedsOf = (id) => p[id][j].seeds.map((s) => s[a]);

    // Learned policies against the simple rule at this price.
    const below = learned.filter((id) => lab.side(p[id][j].vsRule[a]) < 0);
    const best = [...learned].sort((x, y) => p[y][j].vsRule[a][1] - p[x][j].vsRule[a][1])[0];
    if (best) {
      const runs = below.flatMap(seedsOf),
        under = runs.filter((v) => v < rule).length;
      out.push({
        rung: 'Learned policies',
        title:
          below.length === learned.length
            ? `At price ${price}, every learned policy falls below the simple rule`
            : below.length
              ? `At price ${price}, ${below.length} of ${learned.length} learned policies fall below the simple rule`
              : `At price ${price}, no learned policy falls clearly below the simple rule`,
        body: `Under ${MASK_TEXT[a]} evaluation the simple rule earns ${u(rule)}. The best learned policy is ${name(best)} at ${u(p[best][j].mean[a])}, a difference of ${diffText(p[best][j].vsRule[a])}; its interval ${lab.zeroText(p[best][j].vsRule[a])} zero. Intervals resample worlds after averaging three training seeds.`,
        check: below.length
          ? {
              state: under === runs.length ? 'agree' : 'differ',
              text: `${under} of ${runs.length} training runs of ${below.length === 1 ? 'that policy' : 'those policies'} earn less than the rule`,
            }
          : { state: 'none', text: 'No policy falls clearly below the rule, so there is no seed claim to check' },
        focus: { reveal: '#qp-gap' },
      });
    }

    // What asking can add: the oracle.
    if (p.oracle) {
      const e = p.oracle[j].vsRule[a],
        s = lab.strength(e, 0.01);
      out.push({
        rung: 'Oracle',
        title:
          s === 'none'
            ? `Even the oracle does not clearly beat the simple rule at price ${price}`
            : `The oracle ${e[1] > 0 ? 'beats' : 'trails'} the simple rule by ${fmt.fixed(Math.abs(e[1]), 3)} at price ${price}`,
        body: `Oracle minus simple rule: ${diffText(e)} in utility; its interval ${lab.zeroText(e)} zero. The oracle acts on the belief state available to the agent, so its margin is a guide to how much asking can add at this price.`,
        check: { state: 'none', text: 'The oracle is not trained, so it has no seeds to check' },
        focus: { reveal: '#qp-gap' },
      });
    }

    // The evaluation mask: the largest gain from removing forbidden actions.
    const gain = (id) => p[id][j].mean[1] - p[id][j].mean[0];
    const top = [...learned].sort((x, y) => gain(y) - gain(x))[0];
    if (top) {
      const g = gain(top),
        seeds = p[top][j].seeds,
        up = seeds.filter((s) => s[1] > s[0]).length;
      out.push({
        rung: 'Action mask',
        title:
          g >= 0.01
            ? `Masking forbidden actions lifts ${name(top)} from ${u(p[top][j].mean[0])} to ${u(p[top][j].mean[1])}`
            : `At price ${price} the evaluation mask changes no policy’s utility by 0.01`,
        body: html`${name(top)} makes an invalid choice on ${pct(p[top][j].mean[2])} of worlds without the ${lab.term('actionMask', 'action mask')}. It has the largest gain from masking at this price, chosen after comparing the four learned policies. These are means; no interval for the gain is stored.`,
        check:
          g >= 0.01
            ? {
                state: up === seeds.length ? 'agree' : 'differ',
                text: `Masked utility is higher in ${up} of ${seeds.length} training seeds`,
              }
            : { state: 'none', text: 'No gain to check across seeds' },
        focus: { mask: 'masked', reveal: '#qp-utility' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ tables
  function tables(q, j, a) {
    const p = q.policies;
    return html`${card(
      'Policies at price ' + q.costs[j],
      '120 fresh worlds · each learned policy averages the same three training seeds. The selected price changes the estimates below.',
      table(
        ['Policy', 'Utility', 'Vs simple rule', 'Raw invalid', 'Training seed utilities'],
        Object.keys(p).map((id) => {
          const v = p[id][j];
          return [
            LABELS[id] || id,
            fmt.fixed(v.mean[a], 3),
            ci(v.vsRule[a], (z) => sign(z, 3)),
            pct(v.mean[2]),
            v.seeds.map((x) => fmt.fixed(x[a], 2)).join(' · '),
          ];
        }),
      ),
      'The evaluation mask prevents attempts to ask after the query budget runs out. Utility includes query costs. Intervals resample worlds after averaging fixed seeds. The oracle uses the belief state available to the agent.',
    )}
      ${card(
        'Utility at every price',
        'Expected utility under ' + MASK_TEXT[a] + ' evaluation, as drawn in the first chart.',
        table(
          ['Policy', ...q.costs.map(String)],
          Object.keys(p).map((id) => [LABELS[id] || id, ...p[id].map((r) => fmt.fixed(r.mean[a], 3))]),
        ),
      )}`;
  }

  // ------------------------------------------------------------ view
  function prices({ s, d, ctx }) {
    const q = d.prices;
    if (!q) return ui.empty('Pending price panel');
    lab.takeReveal(s);
    const keys = q.costs.map(String),
      k = pick(keys, s.price),
      j = keys.indexOf(k);
    const mask = pick(['raw', 'masked'], s.mask),
      a = Number(mask === 'masked');
    const n = q.policies.highest?.[j]?.vsRule[a][0] || 120;
    return html`<div class="row">${select('price', keys, k, 'Query cost', (v) => v)}
        ${seg('mask', ['raw', 'masked'], mask, 'Evaluation action mask')}
        ${lab.screenLink(ctx, 'compare', { tab: 'costs', ...(COMPARE_COSTS.includes(k) ? { cost: k } : {}) }, 'Query cost in Compare')}</div>
      <div class="mech-2 wide-left">
        ${ui.card({
          id: 'qp-utility',
          title: 'At what price is a query worthwhile?',
          sub: html`${lab.term('utility', 'Expected utility')} of six policies at seven query prices, over ${n} fresh worlds, under ${MASK_TEXT[a]} evaluation. Learned policies average the same three training seeds; dashed lines were trained with the ${lab.term('actionMask', 'action mask')}. The vertical line marks the selected price.`,
          body: utilityChart(q, a, k),
          note: 'Prices are drawn to scale. Utility includes the price of every query, so a policy that keeps asking loses ground as the price rises.',
        })}
        <aside class="card mech-aside"><h2>How the price test works</h2>${lab.primer('queryPrice')}</aside>
      </div>
      ${ui.card({
        id: 'qp-gap',
        title: 'How far is each policy from the simple rule at price ' + k + '?',
        sub: `Utility minus the simple rule’s on the same ${n} worlds, with raw evaluation (filled) and masked evaluation (open). Teal and coral marks have intervals that exclude zero; slate ones include it. The ${MASK_TEXT[a]} estimate shows its 95% interval.`,
        body: gapChart(q, j, a),
        note: 'The gap between a filled and an open mark is what forbidden actions cost that policy. Intervals resample worlds after averaging the training seeds, so they do not cover variation between seeds.',
      })}
      ${lab.insights(findings(q, j, a), { note: '275M decision policies · price ' + k })}
      ${lab.more(tables(q, j, a))}`;
  }

  OLX.methods.views.prices = prices;
})();
