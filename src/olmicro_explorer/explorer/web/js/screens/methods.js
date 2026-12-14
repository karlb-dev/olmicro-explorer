/* The Methods lab screen: tabs, selectors and URL state. Each tab's view lives in
   screens/methods/<technique>.js and registers itself in OLX.methods.views; see
   screens/methods/shared.js for the list. All filters live in the URL. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pick, CUES, views } = OLX.methods;
  const { options, select, seg, row } = OLX.methods.ui;

  const TABS = [
    'map',
    'decode',
    'sparse',
    'swap',
    'circuit',
    'inspect',
    'training',
    'language',
    'reward',
    'editing',
    'prices',
  ];
  // The planted-control release has no trained policies, so only the mechanism tabs apply.
  const CONTROL_TABS = ['map', 'decode', 'sparse', 'swap', 'circuit', 'inspect'];
  const FAMILIES = ['cards', 'math', 'facts'];

  const defaults = {
    tab: 'map',
    overlay: '1',
    primer: '',
    attnTo: 'options',
    tour: '',
    group: 'big-2718',
    arm: 'dpo_ai',
    part: 'cards',
    axis: 'truth',
    block: '',
    feature: '',
    joint: '',
    hint: 'false',
    head: '',
    right: 'A',
    filter: 'written',
    item: '',
    track: 'dpo_ai',
    step: '',
    metric: '',
    update: '',
    probeStep: '192',
    wording: 'standard',
    caseId: '0',
    token: '0',
    windowStart: '1',
    depth: '0',
    scorer: 'paired',
    lengthTest: 'plain',
    site: 'final',
    dose: 'push',
    equation: '0',
    price: '0.25',
    mask: 'raw',
    size: 'big',
  };
  // Changing one selector clears the selections that depend on it.
  const RESETS = {
    item: { token: '0' },
    group: { step: '', update: '', block: '', joint: '', feature: '' },
    track: { update: '', step: '', metric: '' },
    filter: { item: '', token: '0' },
    part: { item: '', token: '0' },
    step: { update: '' },
    arm: { feature: '', joint: '', head: '' },
  };
  const actions = Object.fromEntries(
    Object.keys(defaults).map((k) => [
      k,
      (v, ctx) => {
        const reset = k === 'tab' && v !== 'map' && v !== 'decode' ? { primer: '' } : RESETS[k] || {};
        ctx.update({ ...reset, [k]: String(v) }, { replace: k !== 'tab' });
      },
    ]),
  );
  // Open a record in the inspector: "id~hint index~option order".
  actions.open = (v, ctx) => {
    const [item, hint, order] = v.split('~');
    const r = (ctx.data?.methods || ctx.load('methods').data).records.find((a) => a.id === item);
    if (r) {
      ctx.update({
        tab: 'inspect',
        item,
        token: '0',
        part: r.part,
        hint: CUES[Number(hint)],
        right: order === '0' ? 'A' : 'B',
        filter: 'original',
      });
    }
  };
  // Show a sparse feature's strongest examples.
  actions.code = (v, ctx) => ctx.update({ tab: 'sparse', feature: v });
  // A computed finding jumps to its evidence: {block, primer, hint, head, arm}.
  actions.focus = (v, ctx) => {
    if (!v || typeof v !== 'object') return;
    // A finding can name the chart that holds its evidence; otherwise reveal the detail it selects.
    const { reveal, ...state } = v;
    if (Object.keys(state).length) ctx.update(state, { replace: true });
    OLX.lab.reveal(
      reveal || (state.head !== undefined ? '.hb-detail' : state.block !== undefined ? '.dm-insp' : '.lab-study'),
    );
  };

  OLX.screen({
    topics: {
      map: 'Where does the hint enter the answer? Line up a probe, a patch, logit attribution and weight restoration on one depth axis.',
      decode: 'Can a linear probe read the truth, the hint or its validity from a hidden state?',
      sparse: 'Inspect sparse autoencoder (SAE) features and test whether they transfer between prompts.',
      swap: 'Patch the residual stream and compare sparse, dense and random interventions.',
      circuit: 'Test attention heads with activation patching and control donors.',
      inspect: 'Trace an individual prompt through layers and inspect token probabilities.',
      training: 'Track policy changes and reward signals across training checkpoints.',
      language: 'Compare letter predictions with the words a model actually writes.',
      reward: 'Does a reward model follow evidence when the answer format changes?',
      editing: 'Inspect rank-one weight edits and their impact on related facts.',
      prices: 'How much is a model willing to pay for additional evidence?',
    },
    topicTitle: title,
    id: 'methods',
    title: 'Methods lab',
    group: 'Labs',
    optional: true,
    defaults,
    query: Object.keys(defaults),
    actions,
    render(ctx) {
      const s = ctx.state,
        d = ctx.data.methods;
      const available = d.controlsOnly ? CONTROL_TABS : TABS;
      const tab = pick(available, s.tab);
      const groups = Object.keys(d.cells).filter((k) => tab !== 'training' || Object.keys(d.training[k]).length);
      const group = pick(groups, s.group);
      const arms = d.cells[group];
      const policies = Object.keys(arms).filter(
        (k) => (tab !== 'circuit' || arms[k].circuit) && (tab !== 'language' || arms[k].expression),
      );
      const arm = pick(policies, s.arm),
        part = pick(FAMILIES, s.part);
      // Rewards and rank-one edits compare sizes directly; the other tabs follow the group.
      const across = ['reward', 'editing'].includes(tab),
        size = across ? pick(['big', 'small'], s.size) : group.split('-')[0];
      const controls =
        tab === 'prices'
          ? html`<p class="note">275M decision policies · seeds 17, 29 and 43</p>`
          : across
            ? seg('size', ['big', 'small'], size, 'Model size')
            : row(
                select('group', groups, group, 'Size and training seed'),
                tab === 'training' ? '' : select('arm', policies, arm, 'Policy'),
                select('part', FAMILIES, part, 'Evaluation family'),
              );
      const ready = arm || across || ['training', 'prices'].includes(tab);
      return html`${ui.head({ title: 'Methods lab', crumbs: ['Mechanistic interpretability', d.controlsOnly ? '275M base' : '275M and 2.7B'], lead: 'Which signals move the answer? Compare what a probe reads, what a model writes and what changes under intervention.' })}
        ${ui.tabs('tab', options(available), tab, { label: 'Measurement method' })}
        ${OLX.lab.tour(ctx, { screen: 'methods', tab })}
        <div class="lab-study cmp ml" data-method="${tab}">
          ${controls}
          ${ready ? views[tab]({ s, d, arm, arms, group, c: arms[arm], part, size, title, ctx }) : ui.empty('No measurements for this selection')}
          <p class="note">Intervals are pointwise 95% problem bootstraps for fixed checkpoints. Planted controls use a public 275M base, with updates restricted to blocks 4–6. Factual prompts overlap with the policy evaluations. ${d.controlsOnly ? 'These controls use generated training examples.' : 'Use the model selector here to compare sizes.'}</p>
        </div>`;
    },
  });
})();
