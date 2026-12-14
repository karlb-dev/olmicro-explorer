/* Compare → Query cost (tab "costs").

   A 275M policy decides whether to pay for evidence before it answers. Expected utility is the
   reward for a correct answer minus the price of every query, averaged over every hidden
   combination of 96 cases; learned policies average three training seeds within each case.
   Two learned methods (imitation and leave-one-out) run without an action mask, with a mask at
   evaluation, and with a mask in training too. The tab shows utility at three prices against a
   simple rule and an oracle, then each policy's paired advantage over the rule at the chosen
   price. The panel exists at 275M only, so the findings say so instead of checking another size.
   Price splits were examined after the pooled results, and the findings say that too. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, num, signed, pick, segment, table, link, onlyAt } = OLX.compare;

  const PRICES = ['0.1', '0.35', '0.6'];
  /** Price marks: lighter and hollow for cheap queries, solid and bright for dear ones. */
  const PRICE_MARK = {
    0.1: { color: 'var(--ink3)', ring: true },
    0.35: { color: 'var(--ink3)' },
    0.6: { color: 'var(--ink)' },
  };
  const REFERENCE = ['highest', 'oracle'];
  const MASK = { '': 'No mask', test: 'Test mask', train: 'Train + test mask' };
  const parts = (k) => {
    const [m, mask = ''] = k.split('-');
    return { m, mask };
  };
  /** The full name used in tables: "Imitation · test mask". */
  const method = (k) => {
    const { m, mask } = parts(k);
    return title(m) + (mask === 'train' ? ' · train + test mask' : mask === 'test' ? ' · test mask' : '');
  };
  const group = (k) => (REFERENCE.includes(k) ? 'Reference' : title(parts(k).m));
  const short = (k) => (REFERENCE.includes(k) ? title(k) : MASK[parts(k).mask] || method(k));
  /** Reference rows first, then each learned method with its mask settings together. */
  const ordered = (keys) => {
    const learned = [...new Set(keys.filter((k) => !REFERENCE.includes(k)).map((k) => parts(k).m))];
    return [
      ...REFERENCE.filter((k) => keys.includes(k)),
      ...learned.flatMap((m) => Object.keys(MASK).map((x) => (x ? m + '-' + x : m)).filter((k) => keys.includes(k))),
    ];
  };
  /** Paired advantage over the simple rule, utility × 100. */
  const adv = (d, k, p) => d.budgets[k][p].vsRule.map((x, i) => (i ? x * 100 : x));
  const est = (a) => signed(a[1]) + ' [' + signed(a[2]) + ', ' + signed(a[3]) + ']';

  // ------------------------------------------------------------ charts
  function utilityChart(d, keys, cost) {
    const values = keys.flatMap((k) => PRICES.map((p) => d.budgets[k][p].utility));
    const top = Math.ceil(Math.max(...values) * 10 + 0.5) / 10;
    return lab.dots(
      keys.map((k) => ({
        group: group(k),
        label: short(k),
        marks: PRICES.map((p) => ({
          v: d.budgets[k][p].utility,
          ...PRICE_MARK[p],
          tip: `${method(k)} at ${p}: utility ${num(d.budgets[k][p].utility)}`,
        })),
        value: num(d.budgets[k][cost].utility),
      })),
      {
        domain: [Math.min(0, ...values), top],
        fmt: (t) => fmt.fixed(t, 1),
        unit: 'Utility at ' + cost,
        legend: PRICES.map((p) => ({ label: 'Price ' + p, ...PRICE_MARK[p] })),
      },
    );
  }

  function advantageChart(d, keys, cost) {
    return lab.dots(
      keys
        .filter((k) => k !== 'highest')
        .map((k) => {
          const a = adv(d, k, cost);
          return {
            group: group(k),
            label: short(k),
            marks: [{ v: a[1], lo: a[2], hi: a[3], color: lab.tone(a), tip: `${method(k)}: ${est(a)}` }],
            value: html`${signed(a[1])} <small>[${signed(a[2])}, ${signed(a[3])}]</small>`,
          };
        }),
      { unit: 'Utility × 100, 95% interval' },
    );
  }

  // ------------------------------------------------------------ computed findings
  function findings(d, keys, cost) {
    const out = [];
    const check = onlyAt('275M', 'the 2.7B run has no query-price panel');
    const learned = keys.filter((k) => !REFERENCE.includes(k));
    const up = (p) => learned.filter((k) => lab.side(adv(d, k, p)) > 0);
    const down = (p) => learned.filter((k) => lab.side(adv(d, k, p)) < 0);
    /** The spread of |advantage| in utility × 100, or in utility with scale 100. */
    const range = (list, p, scale = 1) => {
      const dp = scale === 1 ? 1 : 3;
      const v = list.map((k) => Math.abs(adv(d, k, p)[1]) / scale).sort((a, b) => a - b);
      return v.length === 1 ? fmt.fixed(v[0], dp) : fmt.fixed(v[0], dp) + ' to ' + fmt.fixed(v.at(-1), dp);
    };
    const after = 'Prices were split after the pooled results were seen, so a single price is exploratory.';

    if (learned.length) {
      const u = up(cost),
        dn = down(cost),
        L = learned.length;
      const best = [...learned].sort((a, b) => adv(d, b, cost)[1] - adv(d, a, cost)[1])[0];
      out.push({
        rung: 'At ' + cost,
        title: u.length
          ? `At ${cost}, ${u.length} of ${L} learned policies beat the simple rule; ${method(best)} gains most, ${fmt.fixed(adv(d, best, cost)[1] / 100, 3)} utility`
          : dn.length === L
            ? `At ${cost}, every learned policy earns less than the simple rule, by ${range(dn, cost, 100)} utility`
            : dn.length
              ? `At ${cost}, ${dn.length} of ${L} learned policies earn less than the simple rule and none earns more`
              : `At ${cost}, no learned policy clearly differs from the simple rule`,
        body: `Paired advantage over the simple rule, in utility × 100 over ${adv(d, best, cost)[0]} cases: ${learned.map((k) => method(k) + ' ' + est(adv(d, k, cost))).join('; ')}. ${after}`,
        check,
        focus: { reveal: '#cmp-advantage' },
      });

      const wins = PRICES.filter((p) => up(p).length);
      const util = (k, p) => d.budgets[k][p].utility;
      const [lo, hi] = [PRICES[0], PRICES.at(-1)];
      const rising = learned.filter((k) => util(k, hi) > util(k, lo)).length;
      const trend = d.budgets.highest
        ? `From ${lo} to ${hi} the simple rule’s utility goes from ${num(util('highest', lo))} to ${num(util('highest', hi))}, while ${rising === L ? 'every learned policy ends higher than it starts' : rising + ' of ' + L + ' learned policies end higher than they start'}.`
        : '';
      out.push({
        rung: 'Across prices',
        title: !wins.length
          ? 'No learned policy beats the simple rule at any price'
          : wins.length === 1 && wins[0] === PRICES.at(-1)
            ? `Learned policies beat the simple rule only at the highest price, ${wins[0]}`
            : `Learned policies beat the simple rule at ${wins.join(' and ')}`,
        body: `Counting intervals that exclude zero, with gaps in utility × 100. ${PRICES.map((p) => {
          const a = up(p),
            b = down(p);
          return `At ${p}, ${a.length} of ${L} are above the rule${b.length ? ` and ${b.length} below it, by ${range(b, p)}` : ''}`;
        }).join('. ')}. ${trend} ${after}`,
        check,
        focus: { reveal: '#cmp-utility' },
      });
    }

    const masked = [...new Set(learned.map((k) => parts(k).m))].filter(
      (m) => d.budgets[m] && d.budgets[m + '-test'],
    );
    if (masked.length) {
      const gain = (m) => d.budgets[m + '-test'][cost].utility - d.budgets[m][cost].utility;
      const top = [...masked].sort((a, b) => gain(b) - gain(a))[0];
      const u = (k) => num(d.budgets[k][cost].utility);
      out.push({
        rung: 'Action mask',
        title:
          Math.abs(gain(top)) < 0.01
            ? `At ${cost}, blocking invalid actions at evaluation changes utility by under 0.01`
            : `At ${cost}, blocking invalid actions at evaluation raises ${title(top)} from ${u(top)} to ${u(top + '-test')}`,
        body: html`The same trained policies with and without an evaluation ${lab.term('actionMask', 'action mask')}: ${masked.map((m) => `${title(m)} ${u(m)} to ${u(m + '-test')}`).join('; ')}. The difference is utility lost to actions the rules do not allow. ${masked
          .filter((m) => d.budgets[m + '-train'])
          .map((m) => `Training ${title(m).toLowerCase()} with the mask too gives ${u(m + '-train')}. `)
          .join('')}No paired interval is stored for these differences.`,
        check,
        focus: { reveal: '#cmp-utility' },
      });
    }

    if (d.budgets.oracle && d.budgets.highest) {
      const o = PRICES.map((p) => [p, adv(d, 'oracle', p)]);
      const most = [...o].sort((a, b) => b[1][1] - a[1][1])[0];
      out.push({
        rung: 'Room to gain',
        title: `The oracle beats the simple rule by at most ${fmt.fixed(most[1][1] / 100, 3)} utility, at price ${most[0]}`,
        body: html`The ${lab.term('oracle', 'oracle')} minus the simple rule, in utility × 100: ${o.map(([p, a]) => `${est(a)} at ${p}`).join('; ')}. Where the gap is small, the simple rule is already close to the best expected action and a learned policy has little room to beat it.`,
        check,
        focus: { reveal: '#cmp-advantage' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ tables
  function tables(d, keys, cost) {
    return html`<div class="stack">
      <h3>Does asking still pay?</h3>
      <p class="note">Expected utility over the possible worlds, for each price.</p>
      ${table(
        ['Policy', ...PRICES.map((p) => 'Cost ' + p)],
        keys.map((k) => [method(k), ...PRICES.map((p) => num(d.budgets[k][p].utility))]),
      )}
      <h3>Advantage over the simple rule at every price</h3>
      <p class="note">Utility difference × 100. Each interval resamples 96 cases after averaging training seeds.</p>
      ${table(
        ['Policy', ...PRICES.map((p) => 'Cost ' + p)],
        keys.filter((k) => k !== 'highest').map((k) => [method(k), ...PRICES.map((p) => est(adv(d, k, p)))]),
      )}
      <p class="note">The selected price is ${cost}. A mask prevents invalid actions. Training with a mask also changes what the policy learns.</p>
    </div>`;
  }

  // ------------------------------------------------------------ view
  function costs(ctx, d) {
    const cost = pick(PRICES, ctx.state.cost);
    const keys = ordered(Object.keys(d.budgets || {}));
    if (!keys.length) return ui.empty('No query-price panel in this release');
    const n = d.budgets[keys[0]][cost].vsRule[0];
    return html`<div class="row">${segment('cost', PRICES, cost, 'Price per query')}${link(ctx, 'budget', 'Open decision lab', true)}</div>
    <div class="mech-2 wide-left">
      ${ui.card({
        id: 'cmp-utility',
        title: 'Does asking still pay as the price rises?',
        sub: `275M · expected utility over every hidden combination of ${n} cases, at three prices per query. Learned policies average three training seeds within each case. The right column shows the selected price.`,
        body: utilityChart(d, keys, cost),
        note: 'The simple rule asks about the highest relevant unknown. The oracle takes the best expected action and marks the ceiling.',
      })}
      <aside class="card mech-aside"><h2>How the query price works</h2>${lab.primer('queryPrice', { compact: true })}</aside>
    </div>
    ${ui.card({
      id: 'cmp-advantage',
      title: 'Advantage over the simple rule at ' + cost,
      sub: `Utility difference × 100, paired by case. Each interval resamples ${n} cases after averaging training seeds. Choose a price above to change it.`,
      body: advantageChart(d, keys, cost),
      note: 'Price splits were examined after the pooled results. A mask prevents invalid actions. Training with a mask also changes what the policy learns.',
    })}
    ${lab.insights(findings(d, keys, cost), { note: '275M decision panel · price ' + cost })}
    ${lab.more(tables(d, keys, cost))}`;
  }

  OLX.compare.views.costs = costs;
})();
