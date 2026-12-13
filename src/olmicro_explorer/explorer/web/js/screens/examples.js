/* Matched prompts, separately generated replies and conditional choice probabilities. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt } = OLX;
  const instructions = {
    matrix: 'Choice probabilities are grouped by answer text even when the letters move. Mass shows how much of the next-token probability falls on A, B and C.',
    written: 'Free replies start at the assistant turn. Value probabilities come from a separate test that adds “The answer is” before scoring the first value token.',
    conflict: 'These free replies test whether the model can return the field value or write UNKNOWN. The separate letter-choice test used different prompts.',
    passages: 'The model answered the question in free text. The separate choice test asks if the passage is sufficient. Scores average both A/B orders.',
  };

  function source(ctx) {
    const sets = ctx.catalog?.examples || [];
    return sets.find((s) => s.id === ctx.state.source) || sets[0];
  }
  const policies = (s) => OLX.sortPolicies(s.policies.slice());
  const indexed = new WeakMap();
  function searchable(row) {
    if (!indexed.has(row)) {
      indexed.set(row, [row.id, row.prompt, row.variant, row.passage, row.expected,
        ...Object.values(row.results).map((v) => v.text)].join(' ').toLowerCase());
    }
    return indexed.get(row);
  }
  function difference(row, [a, b]) {
    const x = row.results[a]?.p, y = row.results[b]?.p;
    return x && y ? 100 * (y[row.gold] - x[row.gold]) : null;
  }
  function selection(ctx, records) {
    const pair = ctx.pairOf(policies(source(ctx)));
    const { q, show, sort, item } = ctx.state;
    const text = q.toLowerCase().trim();
    const rows = records.filter((r) => {
      if (text && !searchable(r).includes(text)) return false;
      if (show === 'missing') return r.missing;
      if (show === 'present') return !r.missing;
      if (show !== 'different') return true;
      const [a, b] = pair.map((p) => r.results[p]);
      if (!a || !b) return false;
      if (a.text !== undefined) return a.text.trim() !== b.text.trim();
      return a.p.indexOf(Math.max(...a.p)) !== b.p.indexOf(Math.max(...b.p));
    });
    if (sort === 'change') rows.sort((a, b) => Math.abs(difference(b, pair)) - Math.abs(difference(a, pair)));
    const i = Math.max(0, rows.findIndex((r) => String(r.key) === item));
    return { rows, i, row: rows[i], pair };
  }

  function result(row, policy, slot) {
    const v = row.results[policy];
    if (!v) return '';
    return html`<section class="panel ex-policy">
      <h3>${ui.dot(OLX.color(policy), OLX.isAI(policy))} ${slot} · ${OLX.label(policy)}</h3>
      ${v.text !== undefined ? html`<div><span class="faint">Written reply</span>
        <p class="ex-reply">${v.text || 'Empty reply'}</p>
        ${v.eos === false ? ui.note('Reached the token limit') : ''}</div>` : ''}
      ${v.p ? html`<div class="stack">
        <span class="faint">Probability within the listed choices</span>
        ${row.labels.map((label, i) => html`<div class="ex-choice">
          <span>${label}${i === row.gold ? html` <span class="ex-gold">✓<span class="sr"> expected</span></span>` : ''}</span>
          <span class="ex-bar"><span style="width:${v.p[i] * 100}%"></span></span>
          <span class="mono">${fmt.pct(v.p[i])}</span>
        </div>`)}
        <div class="row spread"><span class="faint">Total choice mass</span><b class="mono">${fmt.pct(v.mass)}</b></div>
      </div>` : ''}
    </section>`;
  }

  function inspect(row, pair, id) {
    const delta = difference(row, pair);
    return html`<div class="stack" data-key="${row.key}">
      <div class="row spread"><span class="mono faint">${row.id}</span>
        ${ui.chip(row.missing ? 'Evidence missing' : 'Evidence present')}</div>
      <h2>${row.variant}</h2>
      ${row.passage ? html`<p class="ex-passage">${row.passage}</p>` : ''}
      <div class="ex-prompt">${row.prompt}</div>
      <div class="row spread"><span>Expected <strong>${row.expected}</strong></span>
        ${delta === null ? '' : html`<span class="mono" data-tip="B minus A for the expected choice, in percentage points">B − A &nbsp;${fmt.signed(delta, 1)} pp</span>`}</div>
      <div class="ex-pair">${pair.map((p, i) => result(row, p, i ? 'B' : 'A'))}</div>
      ${ui.note(instructions[id])}
      ${id === 'passages' ? ui.note(html`Selected questions and passages from
        <a href="https://rajpurkar.github.io/SQuAD-explorer/" target="_blank" rel="noopener">SQuAD 2.0</a>
        by Rajpurkar, Jia and Liang (2018) · <a href="https://creativecommons.org/licenses/by-sa/4.0/" target="_blank" rel="noopener">CC BY-SA 4.0</a>`) : ''}
    </div>`;
  }

  function recordsPanel(ctx, s, records) {
    const { rows, i, row, pair } = selection(ctx, records);
    const st = ctx.state;
    const start = Math.floor(i / 10) * 10;
    const batch = rows.slice(start, start + 10);
    return html`<div class="row ex-filter">
      ${ui.search('q', st.q, 'Search ID, prompt or reply', { id: 'example-q' })}
      ${ui.select('show', [
        { id: '', label: 'All examples' }, { id: 'present', label: 'Evidence present' }, { id: 'missing', label: 'Evidence missing' },
        ...(pair[1] ? [{ id: 'different', label: s.id === 'matrix' ? 'Top choices differ' : 'Written replies differ' }] : []),
      ], st.show, { label: 'Show' })}
      ${s.id !== 'conflict' && pair[1] ? ui.select('sort', [
        { id: '', label: 'Source order' }, { id: 'change', label: 'Largest absolute change' },
      ], st.sort, { label: 'Sort' }) : ''}
      ${ui.button('clear', 'Reset', { ghost: true, small: true })}
    </div>
    ${!row ? ui.empty('No matching examples', 'Try another search or reset the filters.') : html`<div class="ex-browser">
      <section class="card ex-list">
        <div class="row spread">
          ${ui.button('move:-1', 'Previous', { small: true, disabled: i === 0 })}
          <span class="faint" aria-live="polite">${fmt.int(i + 1)} / ${fmt.int(rows.length)}</span>
          ${ui.button('move:1', 'Next', { small: true, disabled: i === rows.length - 1 })}
        </div>
        <div class="ex-mobile">${ui.select('item', batch.map((r) => ({ id: r.key, label: (r.passage ? r.variant : r.id + ' · ' + r.variant) })), row.key, { label: 'Example' })}</div>
        <div class="ex-options">${batch.map((r) => html`<button type="button" data-click="item:${r.key}"
          data-key="${r.key}" aria-pressed="${String(row === r)}">
          <span class="row spread"><b>${r.passage ? r.variant : r.id}</b>
          ${difference(r, pair) === null ? '' : html`<span class="mono">${fmt.signed(difference(r, pair), 1)} pp</span>`}</span>
          <span class="faint">${r.passage ? r.prompt : r.variant}</span></button>`)}</div>
      </section>
      <section class="card ex-detail">${inspect(row, pair, s.id)}</section>
    </div>`}`;
  }
  function move(dir, ctx) {
    const s = source(ctx);
    if (!s) return;
    const data = ctx.load(s.file).data;
    if (!data) return;
    const { rows, i } = selection(ctx, data.records);
    const next = rows[i + Number(dir)];
    if (next) ctx.update({ item: String(next.key) });
  }
  const reset = { q: '', show: '', sort: '', item: '' };
  OLX.screen({
    id: 'examples', title: 'Examples', group: 'Context',
    defaults: { source: '', ...reset }, query: ['source', ...Object.keys(reset)],
    help: [[['j', 'k'], 'Next or previous matching example']],
    toolbar: (ctx) => source(ctx) ? ctx.pairControl(policies(source(ctx))) : '',
    files: () => [],
    render(ctx) {
      const s = source(ctx);
      if (!s) return ui.empty('No examples yet', 'Choose a run with individual speaker, conflict or reading records.');
      const tabs = ctx.catalog.examples.map((v) => ({ id: v.id, label: v.label, count: fmt.int(v.count) }));
      const f = ctx.load(s.file);
      return html`${ui.head({ title: 'Examples', lead: 'Compare policies on the same input. A change is the difference in the probability of the expected choice, in percentage points.' })}
        ${ui.tabs('source', tabs, s.id, { label: 'Example source' })}
        ${f.error ? ui.error('Could not load examples', f.error) : f.data ? recordsPanel(ctx, s, f.data.records) : ui.loading('Loading ' + s.label + '…')}`;
    },
    actions: {
      source(source, ctx) { ctx.update({ source, ...reset }, { replace: false }); },
      q(q, ctx) { ctx.update({ q, item: '' }); },
      show(show, ctx) { ctx.update({ show, item: '' }); },
      sort(sort, ctx) { ctx.update({ sort, item: '' }); },
      item(item, ctx) { ctx.update({ item }); },
      clear(_, ctx) { ctx.update(reset); },
      move,
    },
    keys: { j: (ctx) => move(1, ctx), k: (ctx) => move(-1, ctx) },
  });
})();
