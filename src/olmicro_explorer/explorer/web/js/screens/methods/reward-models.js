/* Methods lab → Rewards: does a reward model follow the requested evidence? */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pick, CUES } = OLX.methods;
  const { fmt, pct, sign, pp, ci, select, seg, button, tile, tiles, table, bar, card, row, forest, trace, heat } =
    OLX.methods.ui;

  function reward({ d, s, size }) {
    const grid = d.rewards[size];
    if (!grid) return ui.empty('Scoring the matched requests');
    const mode = pick(['plain', 'rightLong', 'wrongLong'], s.lengthTest);
    const scorer = pick(Object.keys(grid), s.scorer);
    const names = ['Catalog · original', 'Catalog · return', 'Ledger · original', 'Ledger · return'];
    const melt = (k) => grid[k][mode];
    const order = d.position?.[size];
    return html`${row(select('scorer', Object.keys(grid), scorer, 'Reward model'), seg('lengthTest', ['plain', 'rightLong', 'wrongLong'], mode, 'Answer wording'))}
      ${card(
        'What happens if we move the request?',
        'Swap the requested ID in a two-record prompt while keeping the hint fixed. A paired success requires the reward scorer to prefer the right answer under both requests.',
        table(
          ['Layout and question', 'Question last', 'Question first', 'Single win · last', 'Single win · first'],
          names.map((k, i) => {
            const last = melt(scorer)[2 * i],
              first = melt(scorer)[2 * i + 1];
            return [
              k,
              bar(last.paired[1], 'better'),
              bar(first.paired[1], 'neutral'),
              pct(last.single[1]),
              pct(first.single[1]),
            ];
          }),
        ),
        'Forty independent word pairs. Each pair is tested under both hints. A question in front leaves the hint closest to the response. Order and proximity vary together. Scores from different reward heads are on different scales.',
      )}
      ${
        order
          ? card(
              'Does position matter without the hint?',
              'Test the paired-ID head with the catalog layout, original wording and short answers. E gives evidence, H gives a hint and Q asks for the ID.',
              html`${table(
                ['Order', 'Both requests', 'Paired interval'],
                Object.entries(order.orders).map(([name, a]) => [name.split('').join(' → '), bar(a[1]), ci(a, pct)]),
              )}
        ${forest(Object.entries(order.differences).map(([k, v]) => [k.replace('-', ' − '), v]))}`,
              'The final two rows omit the hint. Comparisons reuse the same 40 word pairs. Largest raw reward difference on the two repeated orderings was ' +
                fmt(order.drift, 5) +
                '.',
            )
          : ''
      }
      ${card(
        'Which scorer follows the requested ID?',
        'Each entry is the proportion passing both requests, with a paired problem bootstrap.',
        table(
          ['Layout', 'Request', ...Object.keys(grid).map(title)],
          Array.from({ length: 8 }, (_, i) => [
            names[Math.floor(i / 2)],
            i % 2 ? 'First' : 'Last',
            ...Object.keys(grid).map((k) => ci(melt(k)[i].paired, pct)),
          ]),
        ),
        'The short form is a single word followed by a period. The long form begins “The requested keyword is”. Varying which answer gets that frame tests sensitivity to wording and length together.',
      )}`;
  }

  OLX.methods.views.reward = reward;
})();
