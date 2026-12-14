/* Methods lab → Query prices: when is asking for evidence worth it? */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pick, CUES } = OLX.methods;
  const { fmt, pct, sign, pp, ci, select, seg, button, tile, tiles, table, bar, card, row, forest, trace, heat } =
    OLX.methods.ui;

  function prices({ s, d }) {
    const q = d.prices;
    if (!q) return ui.empty('Pending price panel');
    const keys = q.costs.map(String),
      k = pick(keys, s.price),
      j = keys.indexOf(k);
    const p = q.policies,
      mask = pick(['raw', 'masked'], s.mask),
      a = Number(mask === 'masked');
    const labels = {
      highest: 'Simple rule',
      oracle: 'Oracle',
      'teacher-0': 'Imitation',
      'teacher-1': 'Imitation · trained masked',
      'rloo-0': 'Leave-one-out',
      'rloo-1': 'Leave-one-out · trained masked',
    };
    return html`${row(
      select('price', keys, k, 'Query cost', (v) => v),
      seg('mask', ['raw', 'masked'], mask, 'Evaluation action mask'),
    )}
      ${card(
        'At what price is a query worthwhile?',
        '120 fresh worlds · each learned policy averages the same three training seeds. The selected price changes the estimates below.',
        html`${trace(
          ['oracle', 'highest', 'teacher-1', 'rloo-1'].map((id) => [labels[id], p[id].map((a1) => a1.mean[a])]),
          keys,
          'price',
          k,
          (v) => fmt(v, 2),
        )}
        ${table(
          ['Policy', 'Utility', 'Vs simple rule', 'Raw invalid', 'Training seed utilities'],
          Object.keys(p).map((id) => {
            const v = p[id][j];
            return [
              labels[id],
              fmt(v.mean[a]),
              ci(v.vsRule[a], (z) => sign(z, 3)),
              pct(v.mean[2]),
              v.seeds.map((x) => fmt(x[a], 2)).join(' · '),
            ];
          }),
        )}`,
        'The evaluation mask prevents attempts to ask after the query budget runs out. Utility includes query costs. Intervals resample worlds after averaging fixed seeds. The oracle uses the belief state available to the agent. Prices are evenly spaced on the plot for comparison.',
      )}`;
  }

  OLX.methods.views.prices = prices;
})();
