/* The Compare experiments screen: tabs and URL state. Each comparison lives in
   screens/compare/<topic>.js and registers itself in OLX.compare.views; see
   screens/compare/shared.js for the list. Data is shared by both runs in a research release. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { pick, views } = OLX.compare;

  const questions = {
    replication:
      'Does the preference-training effect repeat across training seeds, model sizes and reviewers? Each policy is paired with its own supervised baseline.',
    styles:
      'If the requested ID changes, does the reward model switch answers? Try the same test under different wording.',
    signals:
      'Compare reward signals with simple writing cues, then inspect which adapter updates concentrate in a few directions.',
    controls:
      'A record supplies the right answer. Change the hint and compare letter probabilities with unconstrained replies.',
    pressure: 'Separate the cost of ignoring correct hints from the benefit of resisting misleading ones.',
    selection:
      'Hold the candidates fixed. Which scorer finds a better answer, and what changes when a reply continues?',
    dynamics: 'Check how much the answer depends on the training seed, the update budget and the form of the reply.',
    costs:
      'Compare policies as the cost of asking for evidence changes. Check invalid actions alongside expected utility.',
    transfer:
      'Compare edited and unedited answers. Watch for losses on related facts and changes that fail to transfer.',
  };
  const defaults = {
    tab: 'replication',
    repArm: 'dpo_ai',
    repSize: 'big',
    tour: '',
    source: 'ai',
    split: 'all',
    instrumentSize: 'big',
    spectralArm: 'dpo_ai',
    projection: 'q_proj',
    transition: '',
    seed: '',
    judge: '',
    size: '',
    scorer: 'expanded-ai',
    poolHead: 'paired',
    poolPolicy: 'dpo_ai',
    cost: '0.6',
    trainingSeed: '',
    bank: 'fresh',
    run: '',
    metric: '',
    controlJudge: '',
    policy: 'dpo_ai',
    edit: 'dpo_ai',
  };

  OLX.screen({
    topics: questions,
    topicTitle: (key, catalog) => catalog.comparisons[key],
    id: 'compare',
    title: 'Compare experiments',
    group: 'Labs',
    optional: true,
    defaults,
    query: Object.keys(defaults),
    render(ctx) {
      const d = ctx.data.compare;
      const tabs = ctx.catalog.comparisons;
      const options = Object.keys(tabs).filter((k) => k !== 'controls' || Object.keys(d.control).length);
      const tab = pick(options, ctx.state.tab);
      const report = OLX.data.site?.researchReport
        ? [html`<a href="research.html#replications">Replication results</a>`]
        : [];
      return html`${ui.head({ title: 'Compare experiments', crumbs: [...report, '2.7B and 275M'], lead: questions[tab] })}
        ${ui.tabs(
          'tab',
          options.map((id) => ({ id, label: tabs[id] })),
          tab,
          { label: 'Study comparison' },
        )}
        ${OLX.lab.tour(ctx, { screen: 'compare', tab })}
        ${ctx.catalog.modules.some((m) => m.id === 'methods') ? html`<p class="note"><a href="${ctx.href('methods', {})}">Explore measurement methods ${ui.icon('next', 12)}</a></p>` : ''}
        <div class="lab-study cmp" data-compare="${tab}">${views[tab](ctx, d)}</div>`;
    },
    actions: {
      ...Object.fromEntries(
        Object.keys(defaults).map((k) => [k, (v, ctx) => ctx.update({ [k]: String(v) }, { replace: k !== 'tab' })]),
      ),
      repArm: (arm, ctx) => ctx.update({ repArm: arm, transition: '' }, { replace: true }),
      seed: (seed, ctx) => ctx.update({ seed, transition: '' }, { replace: true }),
      // Rows, scorecard cells and findings carry their selection as a data-arg object. A finding
      // may name the chart that holds its evidence in `reveal`; replication rows reveal the flow.
      focus: (v, ctx) => {
        if (!v || typeof v !== 'object') return;
        const { reveal, ...state } = v;
        const row = document.activeElement?.classList.contains('rep-row');
        if (Object.keys(state).length) ctx.update({ transition: '', ...state }, { replace: true });
        if (reveal) OLX.lab.reveal(reveal);
        else if (!row || window.matchMedia('(max-width: 1180px)').matches) OLX.lab.reveal('.rep-flow');
      },
    },
  });
})();
