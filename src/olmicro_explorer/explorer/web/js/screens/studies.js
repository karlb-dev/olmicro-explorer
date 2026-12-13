/* Full-size, self-contained study pages. The catalog lists only views for this run. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const related = {
    behavior: ['sycophancy', 'qualities'],
    pressure: ['mechanics', 'speakers', 'transfer'],
    tokens: ['inspector', 'mechanics'],
    weights: ['geometry', 'transfer', 'restoration'],
    training: ['rewards', 'training', 'credit'],
    context: ['speakers', 'conflict', 'qualities', 'answerability-audit/explorer', 'transfer', 'evidence'],
  };

  OLX.studyLinks = function (ctx) {
    const names = related[ctx.screen.id] || [];
    const pages = (ctx.catalog.studies || []).filter((s) => names.some((n) => s.path === n + '.html'));
    const lab = ctx.has('research') && ['training','pressure','context','examples','weights','tokens'].includes(ctx.screen.id);
    const linked = {training:'fits', pressure:'paths', context:'challenge', examples:'answers', weights:'development', tokens:'reward'}[ctx.screen.id];
    if (!pages.length && !lab) return '';
    return html`<nav class="row study-links" aria-label="Related studies">
      <a href="${ctx.href('studies')}">Study library</a>
      ${lab ? html`<a class="btn sm" href="${ctx.href('research',{tab:linked})}">Experiment lab ${ui.icon('next', 12)}</a>` : ''}
      ${pages.map((s) => html`<a class="btn sm" href="${ctx.classic(s.path)}">${s.title} ${ui.icon('next', 12)}</a>`)}
    </nav>`;
  };

  OLX.screen({
    id: 'studies', title: 'Study library', group: 'Run', module: null,
    defaults: { q: '', group: '' }, query: ['group', 'q'],
    render(ctx) {
      const all = ctx.catalog.studies || [];
      const { q, group } = ctx.state;
      const groups = [...new Set(all.map((s) => s.group))];
      const selected = groups.includes(group) ? group : '';
      const shown = all.filter((s) => (!selected || selected === s.group)
        && [s.title, s.group, s.description].join(' ').toLowerCase().includes(q.trim().toLowerCase()));
      const head = ui.head({
        title: 'Study library',
        crumbs: [html`<a href="${ctx.href('overview')}">${ctx.runLabel}</a>`],
        lead: 'Open a full interactive report for this run. Each study keeps its own charts, filters and downloads.',
      });
      if (!all.length && !ctx.has('research')) return html`${head}${ui.empty('No study pages in this run', 'The explorer can still show measurements saved during training. Study pages appear when reports are generated.')}`;
      const tabs = ['', ...groups].map((id) => ({
        id, label: id || 'All', count: id ? all.filter((s) => s.group === id).length : all.length,
      }));
      return html`${head}
        ${ctx.has('research') && !selected && 'experiment lab rewards controls counterfactuals speaker paths'.includes(q.trim().toLowerCase()) ? html`<a class="panel link-panel lab-link" href="${ctx.href('research')}">
          <span class="row">${ui.chip('Interactive')} ${ui.icon('next', 16)}</span>
          <h2>Experiment lab</h2><span>Inspect paired trials, counterfactuals and controls for this run.</span></a>` : ''}
        <div class="row" style="justify-content:space-between">
          ${ui.tabs('group', tabs, selected, { label: 'Study group' })}
          ${ui.search('q', q, 'Search studies', { id: 'studies-q' })}
        </div>
        ${shown.length ? html`<div class="study-grid">
          ${shown.map((s) => html`<a data-key="${s.path}" class="panel link-panel" href="${ctx.classic(s.path)}">
            <span class="row" style="justify-content:space-between">${ui.chip(s.group)} ${ui.icon('next', 16)}</span>
            <h2>${s.title}</h2><span>${s.description}</span>
          </a>`)}
        </div>` : ctx.has('research') && !selected && !q ? '' : ui.empty('No matching studies', ui.button('clear', 'Clear filters'))}`;
    },
    actions: {
      group(group, ctx) { ctx.update({ group }, { replace: false }); },
      q(q, ctx) { ctx.update({ q }); },
      clear(_, ctx) { ctx.update({ group: '', q: '' }); },
    },
  });
})();
