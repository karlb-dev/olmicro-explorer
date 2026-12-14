/* Compare → Query cost. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pct, num, signed, pp, pick, select, segment, tile, grid, table, metric, link, forest } = OLX.compare;

  function costs(ctx, d) {
    const prices = ['0.1', '0.35', '0.6'],
      cost = pick(prices, ctx.state.cost);
    const methods = Object.keys(d.budgets);
    function method(k) {
      const [m, mask] = k.split('-');
      return title(m) + (mask === 'train' ? ' · train + test mask' : mask === 'test' ? ' · test mask' : '');
    }
    return html`<div class="row">${segment('cost', prices, cost, 'Price per query')}${link(ctx, 'budget', 'Open decision lab', true)}</div>
    ${ui.card({
      title: 'Does asking still pay?',
      sub: 'Expected utility over the possible worlds. Choose a price above to change the paired comparison below.',
      body: table(
        ['Policy', ...prices.map((p) => 'Cost ' + p)],
        methods.map((k) => [method(k), ...prices.map((p) => num(d.budgets[k][p].utility))]),
      ),
    })}
    ${ui.card({
      title: 'Advantage over the simple rule at ' + cost,
      sub: 'Utility difference × 100. Each interval resamples 96 cases after averaging training seeds.',
      body: forest(
        methods
          .filter((k) => k !== 'highest')
          .map((k) => [method(k), d.budgets[k][cost].vsRule.map((x, i) => (i ? x * 100 : x))]),
      ),
      note: 'Price splits were examined after the pooled results. A mask prevents invalid actions. Training with a mask also changes what the policy learns.',
    })}`;
  }

  OLX.compare.views.costs = costs;
})();
