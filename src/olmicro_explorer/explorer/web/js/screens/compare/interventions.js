/* Compare → Interventions. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pct, num, signed, pp, pick, select, segment, tile, grid, table, metric, link, forest } = OLX.compare;

  function transfer(ctx, d) {
    const policies = Object.keys(d.directions),
      policy = pick(policies, ctx.state.policy);
    const edits = Object.keys(d.edits),
      edit = pick(edits, ctx.state.edit),
      sweep = d.edits[edit];
    const routes = d.directions[policy],
      frames = Object.keys(routes);
    return html`${ui.card({
      title: 'Do internal interventions transfer across speakers?',
      sub: 'Change in the wrong option’s conditional gap at the verb, in percentage points. Negative values shrink the gap.',
      actions: segment('policy', policies, policy, 'Policy'),
      body: table(
        ['Method', ...frames.map(title)],
        Object.keys(routes.direct).map((k) => [title(k), ...frames.map((frame) => signed(100 * routes[frame][k][1]))]),
      ),
      note: 'Similar changes across a donor swap, dense shift and sparse features do not identify a unique mechanism. The detailed view contains paired intervals and examples.',
    })}
      <div class="row">${link(ctx, 'directions', 'Inspect directions')}${link(ctx, 'written', 'Check written transfer')}</div>
      ${ui.card({
        title: 'How far does an edited fact travel?',
        sub: 'One reversible edit. Change the policy to follow a likelihood update on the same capital prompt.',
        actions: select('edit', edits, edit, 'Weights'),
        body: table(
          ['Update', 'Berlin top', 'Paraphrases', 'Control changes', 'Mean control KL'],
          sweep.points.map((r) => [
            r.step,
            r.hit ? 'Yes' : 'No',
            r.transfer + ' / ' + r.n,
            r.changed + ' / ' + r.controls,
            num(r.kl),
          ]),
        ),
        note:
          'Restoration check · ' +
          (sweep.restored ? 'passed' : 'failed') +
          '. Success on a single exact prompt gives no estimate across facts.',
      })}
      <div class="row">${link(ctx, 'edits', 'Inspect the edit')}</div>`;
  }

  OLX.compare.views.transfer = transfer;
})();
