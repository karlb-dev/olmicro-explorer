/* Runs: every run in the set (or the workspace) with its phase, stage progress and jobs, the
   way a training dashboard lists experiments. In the live app the table updates as run
   folders change, and a selection can be saved as a run set. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, fmt, ui } = OLX;

  const PHASE_TEXT = {
    complete: 'All stages trained and studies written.',
    evaluating: 'Training finished; studies are still being written.',
    training: 'A training stage is writing metrics.',
    starting: 'A job is running but no stage has written metrics yet.',
    stalled: 'No file has changed for a while and no job is running.',
    interrupted: 'Some stages finished, then the run stopped.',
    failed: 'A job exited with an error.',
    empty: 'The folder has a manifest and nothing else yet.',
    error: 'The run folder could not be read.',
  };

  function stagesBar(r) {
    const st = r.stages || [];
    if (!st.length) return html`<span class="faint">—</span>`;
    return html`<span class="stages" aria-label="${r.stagesDone || 0} of ${st.length} stages done">${st.map((s) => html`<i class="${s.state}" data-tip="${s.label}: ${s.state}${s.total ? ` (${fmt.int(s.steps)} of ${fmt.int(s.total)} updates)` : s.steps ? ` (${fmt.int(s.steps)} updates)` : ''}"></i>`)}</span>`;
  }
  function current(r) {
    const st = r.stages || [];
    const run = st.find((s) => s.state === 'running');
    if (run) {
      const p = run.total ? run.steps / run.total : null;
      return html`<div class="stack" style="gap:3px;min-width:140px"><span>${run.label} <span class="faint">${fmt.int(run.steps)}${run.total ? ' / ' + fmt.int(run.total) : ''}</span></span>${p !== null ? html`<span class="progress"><i style="width:${(p * 100).toFixed(1)}%"></i></span>` : ''}</div>`;
    }
    if (!st.length) return html`<span class="faint">—</span>`;
    return html`<span class="muted">${r.stagesDone || 0} of ${st.length} stages</span>`;
  }
  function jobsCell(r) {
    const jobs = r.jobs || [];
    if (!jobs.length) return html`<span class="faint">—</span>`;
    const running = jobs.filter((j) => j.state === 'running').length;
    const failed = jobs.filter((j) => j.state === 'failed').length;
    return html`<span class="row" style="gap:6px">${running ? ui.chip(running + ' running', 'running') : ''}${failed ? ui.chip(failed + ' failed', 'failed') : ''}${!running && !failed ? html`<span class="faint">${jobs.length}</span>` : ''}</span>`;
  }

  function detail(ctx, r) {
    const stages = r.stages || [];
    const jobs = r.jobs || [];
    return html`<div class="grid2">
      ${ui.card({
        title: 'Stages',
        sub: PHASE_TEXT[r.phase] || '',
        body: stages.length ? ui.table(
          [
            { key: 'label', label: 'Stage' },
            { key: 'state', label: 'State', fmt: (v) => ui.chip(v, v) },
            { key: 'steps', label: 'Updates', num: true, fmt: (v, s) => (s.total ? fmt.int(v) + ' / ' + fmt.int(s.total) : fmt.int(v)) },
            { key: 'p', label: 'Progress', value: (s) => (s.total ? s.steps / s.total : s.state === 'done' ? 1 : 0), fmt: (v) => html`<span class="progress" style="display:block;min-width:90px"><i style="width:${(Math.min(1, v || 0) * 100).toFixed(1)}%"></i></span>` },
            { key: 'seconds', label: 'Time', num: true, fmt: (v) => fmt.duration(v) },
            { key: 'updated', label: 'Last write', num: true, fmt: (v) => (v ? html`<span data-tip="${fmt.date(v)}">${fmt.ago(v)}</span>` : '—') },
          ],
          stages,
          { id: 'run-stages', csv: (r.id || 'run') + '-stages.csv' },
        ) : ui.empty('No stages yet', 'The manifest lists no training stages.'),
        actions: stages.length ? ui.csvButton('run-stages') : '',
      })}
      <div class="stack" style="gap:20px">
        ${ui.card({
          title: 'Jobs',
          sub: 'Background jobs that write into this run, read from their .log, .pid and .exit files.',
          body: jobs.length ? ui.table(
            [
              { key: 'name', label: 'Job', fmt: (v) => html`<span class="mono">${v}</span>` },
              { key: 'state', label: 'State', fmt: (v) => ui.chip(v, v === 'idle' ? 'pending' : v) },
              { key: 'exit', label: 'Exit', num: true, fmt: (v) => (v === null || v === undefined ? '—' : String(v)) },
              { key: 'updated', label: 'Updated', num: true, fmt: (v) => (v ? fmt.ago(v) : '—') },
              { key: 'last', label: 'Last line', sort: false, fmt: (v) => (v ? html`<span class="mono faint" style="display:block;max-width:360px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" data-tip="${v}">${v}</span>` : '') },
            ],
            jobs,
            { rowKey: (j) => j.name },
          ) : ui.empty('No jobs', 'No job logs sit next to this run.'),
        })}
        ${ui.card({
          title: 'Studies and files',
          body: html`<div class="row" style="gap:6px">${(r.studies || []).length ? r.studies.map((s) => ui.chip(s, 'done')) : html`<span class="faint">No study folders yet.</span>`}</div>
            ${r.files ? html`<div class="row" style="gap:6px">${Object.keys(r.files).filter((f) => r.files[f]).map((f) => ui.chip(f, 'done'))}${Object.keys(r.files).some((f) => !r.files[f]) ? html`<span class="faint" style="font-size:12px">Not written yet: ${Object.keys(r.files).filter((f) => !r.files[f]).join(', ')}</span>` : ''}</div>` : ''}
            ${r.config ? html`<details><summary class="faint" style="cursor:pointer">Configuration</summary><pre class="said small">${JSON.stringify(r.config, null, 2)}</pre></details>` : ''}`,
        })}
      </div>
    </div>`;
  }

  function editor(ctx, ids) {
    const st = ctx.state;
    const set = ctx.setInfo;
    const chosen = Object.keys(st.picked).filter((k) => st.picked[k]);
    return ui.card({
      title: 'Save runs as a set',
      sub: 'A run set is a campaign: its runs, a title and the findings written about them. Export a set with olexp export to publish it.',
      body: html`<div class="grid3" style="align-items:end">
          <label class="stack" style="gap:4px"><span class="faint">Set id (file name)</span><input class="text" type="text" value="${st.newId}" data-input="field:newId" placeholder="e.g. size-sweep" spellcheck="false"></label>
          <label class="stack" style="gap:4px"><span class="faint">Title</span><input class="text" type="text" value="${st.newTitle}" data-input="field:newTitle" placeholder="Preference training across sizes"></label>
          <label class="stack" style="gap:4px"><span class="faint">Description</span><input class="text" type="text" value="${st.newDesc}" data-input="field:newDesc" placeholder="What the runs have in common"></label>
        </div>
        <div class="row between">
          <span class="muted">${chosen.length ? fmt.plural(chosen.length, 'run') + ' picked: ' + chosen.map(ctx.runLabelOf).join(', ') : 'Tick runs in the table to put them in the set.'}</span>
          <span class="row">${set && set.saved ? ui.button('loadSet', 'Edit ' + set.title, { small: true, ghost: true, tip: 'Fill the form with the open set' }) : ''}${ui.button('saveSet', 'Save set', { primary: true, icon: 'save', disabled: !chosen.length || !st.newId })}</span>
        </div>
        ${set && set.saved && st.newId === set.id ? ui.note('Saving keeps the findings already written in this set.') : ''}`,
    });
  }

  OLX.screen({
    id: 'runs',
    title: 'Runs',
    group: 'Workspace',
    scope: 'workspace',
    module: null,
    defaults: { scope: 'set', q: '', sel: '', sort: 'updated', dir: -1, picked: {}, newId: '', newTitle: '', newDesc: '' },
    query: ['scope', 'sel'],
    render(ctx) {
      if (OLX.data.site?.provenance) {
        const models = OLX.data.site.runs;
        return html`${ui.head({title:'Models',lead:'Choose a model to explore its training, behavior and internal representations. The labs also compare both sizes on shared tasks.'})}
          <div class="grid2">${models.map(model => html`<section class="card stack">
            <span class="faint">${model.model} · seed ${model.seed}</span>
            <h2>${model.label}</h2>
            <p>${model.size === '275M' ? 'Study how changing the training reward affects the words a model writes.' : 'Compare feedback sources and trace a prediction through the transformer.'}</p>
            <div class="row">
              <a class="btn primary" href="${ctx.href('overview',null,model.id)}">Explore ${model.size} ${ui.icon('next',12)}</a>
              <a class="btn" href="${ctx.href('studies',null,model.id)}">Study library</a>
              <a class="btn" href="${ctx.href('findings',null,model.id)}">Findings</a>
            </div>
          </section>`)}</div>`;
      }
      const st = ctx.state;
      const set = ctx.setInfo;
      const all = ctx.runs || [];
      const inSet = set ? all.filter((r) => set.runs.includes(r.id)) : all;
      const scoped = st.scope === 'all' || !set ? all : inSet;
      const q = st.q.toLowerCase();
      const rows = scoped.filter((r) => !q || [ctx.runLabelOf(r.id), r.rel, r.model, r.phase, r.size].join(' ').toLowerCase().includes(q));
      const active = scoped.filter((r) => r.active).length;
      const done = scoped.filter((r) => r.phase === 'complete').length;
      const sel = rows.find((r) => r.id === st.sel) || null;
      const live = ctx.mode === 'live';
      const missing = set && set.missing && set.missing.length ? set.missing : [];

      const cols = [];
      if (live) {
        cols.push({ key: 'pick', label: '', sort: false, csv: false, width: '28px', value: (r) => !!st.picked[r.id], fmt: (v, r) => html`<input type="checkbox" aria-label="Pick ${ctx.runLabelOf(r.id)}" data-change="pick:${r.id}" data-click="noop" ${v ? OLX.raw('checked') : ''}>` });
      }
      cols.push(
        { key: 'label', label: 'Run', value: (r) => ctx.runLabelOf(r.id), fmt: (v, r) => html`<div class="stack" style="gap:0"><span class="row" style="gap:7px">${OLX.phaseDot(r.phase, r.active)}<b style="font-weight:500">${v}</b>${r.snapshot ? ui.chip('saved', 'pending', { outline: true, tip: 'Read from an exported site, not a run folder' }) : ''}</span>${r.rel && r.rel !== v ? html`<span class="faint mono" style="font-size:11.5px">${r.rel}</span>` : ''}</div>` },
        { key: 'size', label: 'Model', value: (r) => r.size || r.model, fmt: (v, r) => html`<span data-tip="${r.model || ''}">${v || '—'}</span>` },
        { key: 'seed', label: 'Seed', num: true },
        { key: 'phase', label: 'Phase', fmt: (v) => (v ? ui.chip(v, v, { tip: PHASE_TEXT[v] }) : '—') },
        { key: 'stages', label: 'Stages', sort: false, csv: (v, r) => (r.stagesDone || 0) + '/' + (v || []).length, fmt: (v, r) => stagesBar(r) },
        { key: 'progress', label: 'Now', value: (r) => r.progress, csv: (v) => (fmt.isNum(v) ? v.toFixed(3) : ''), fmt: (v, r) => current(r) },
        { key: 'studies', label: 'Studies', num: true, value: (r) => r.studyCount, fmt: (v) => (v ? String(v) : '—') },
        { key: 'jobs', label: 'Jobs', sort: false, csv: (v) => (v || []).length, fmt: (v, r) => jobsCell(r) },
        { key: 'updated', label: 'Updated', num: true, csv: (v) => (v ? new Date(v * 1000).toISOString() : ''), fmt: (v) => (v ? html`<span data-tip="${fmt.date(v)}">${fmt.ago(v)}</span>` : '—') },
        { key: 'open', label: '', sort: false, csv: false, fmt: (v, r) => html`<a class="btn sm ghost" href="${ctx.href('overview', null, r.id)}" data-click="noop">Open ${OLX.ui.icon('next', 12)}</a>` },
      );

      return html`
        ${ui.head({
          title: 'Runs',
          lead: set && st.scope !== 'all'
            ? html`${set.title}. ${set.description || ''} ${live ? 'Run folders are watched; the table updates as jobs write to them.' : ''}`
            : live ? 'Every run folder in the workspace. The table updates as jobs write to them.' : 'Every run in this exported site.',
          facts: [
            { label: 'Runs', value: fmt.int(scoped.length) },
            { label: 'Active', value: fmt.int(active) },
            { label: 'Complete', value: fmt.int(done) },
            ...(set && set.findings ? [{ label: 'Findings', value: fmt.int(set.findings) }] : []),
          ],
        })}
        ${missing.length ? ui.warn(html`This set names ${fmt.plural(missing.length, 'run')} that cannot be found: <span class="mono">${missing.join(', ')}</span>. Check the paths in runsets/${set.id}.json or add a --root.`) : ''}
        ${ui.card({
          title: st.scope === 'all' || !set ? 'All runs' : 'Runs in this set',
          actions: html`${live && set && set.id !== 'local' ? ui.seg('scope', [{ id: 'set', label: 'This set' }, { id: 'all', label: 'Whole workspace' }], st.scope, { small: true, label: 'Which runs' }) : ''}
            ${ui.search('q', st.q, 'Filter runs', { id: 'runs-q' })}
            ${ui.csvButton('runs')}
            ${live ? ui.button('reload', 'Rescan', { small: true, icon: 'refresh', tip: 'Look for new run folders now' }) : ''}`,
          body: ui.table(cols, rows, {
            id: 'runs',
            csv: 'runs.csv',
            onRow: 'sel',
            selected: st.sel,
            sort: { key: st.sort, dir: st.dir },
            sortAction: 'sort',
            empty: live ? 'No runs match. Runs appear when a folder with a manifest.json is created under a --root.' : 'No runs match.',
          }),
          note: 'Click a row for its stages and jobs; Open goes to the run. The stage strip shows one block per planned stage: teal done, amber running, grey pending.',
        })}
        ${sel ? html`<div class="row between"><h2 style="font-size:18px">${ctx.runLabelOf(sel.id)}</h2>${ui.button('open', 'Open run', { primary: true, arg: sel.id, icon: 'next' })}</div>${detail(ctx, sel)}` : ''}
        ${live ? editor(ctx) : ''}`;
    },
    actions: {
      noop() {},
      sel(id, ctx) { ctx.update({ sel: ctx.state.sel === id ? '' : id }); },
      open(id, ctx) { ctx.go('overview', null, id); },
      sort(key, ctx) { ctx.update(ctx.state.sort === key ? { dir: -ctx.state.dir } : { sort: key, dir: key === 'updated' ? -1 : 1 }); },
      scope(v, ctx) { ctx.update({ scope: v }); },
      q(v, ctx) { ctx.update({ q: v }); },
      pick(id, ctx, ev, el) { ctx.state.picked = { ...ctx.state.picked, [id]: el.checked }; ctx.render(); },
      field(name, ctx, ev, el) { ctx.state[name] = el.value; ctx.render(); },
      reload(_, ctx) { ctx.reloadLists().then(() => ctx.toast('Rescanned the run folders.')); },
      loadSet(_, ctx) {
        const s = ctx.setInfo;
        if (!s) return;
        const picked = {};
        s.runs.forEach((id) => { picked[id] = true; });
        ctx.update({ newId: s.id, newTitle: s.title, newDesc: s.description || '', picked });
      },
      saveSet(_, ctx) {
        const st = ctx.state;
        const runs = (ctx.runs || []).map((r) => r.id).filter((id) => st.picked[id]);
        ctx.saveSet(st.newId.trim(), { title: st.newTitle.trim(), description: st.newDesc.trim(), runs }).then(
          (s) => ctx.toast('Saved run set ' + s.title + '.', { label: 'Open', action: () => { location.hash = '#/set/' + encodeURIComponent(s.id); } }),
          (e) => ctx.toast('Could not save: ' + e.message),
        );
      },
    },
  });
})();
