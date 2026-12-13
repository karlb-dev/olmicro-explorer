/* Token traces: a few prompts replayed through every block for every policy.
   - Prompt list from the small index (with each policy's judge label as a strip).
   - Reply: the chosen policy's reply token by token, shaded by probability, change from SFT
     or entropy at the last block.
   - Ribbon: every reply token by every block, brightness = lens probability of that token.
   - Token detail: one token at one block, its top candidates and its probability by depth.
   - Openers: the first token of every policy's reply, against SFT on the same prefix.
   Only the selected prompt's trace file (about 1 MB) is loaded. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, ui, util } = OLX;

  const ribbonMemo = new WeakMap(); // policy trace -> ribbon markup (cells only)

  const MODES = [
    { id: 'p', label: 'Probability', tip: 'Shade each token by its probability under this policy at the last block' },
    { id: 'delta', label: 'Change from SFT', tip: 'Shade each token by how much more or less likely it is than under SFT on the same prefix' },
    { id: 'entropy', label: 'Entropy', tip: 'Shade each token by how uncertain the policy was at that position' },
  ];

  // ------------------------------------------------------------ small helpers
  const vis = (s) => String(s).replace(/\n/g, '⏎').replace(/\t/g, '⇥');
  const shown = (s) => vis(s).replace(/^ /, '␣');
  const word = (V, id) => (V && V[String(id)] !== undefined ? V[String(id)] : '#' + id);
  function prob(p) {
    if (!fmt.isNum(p)) return '—';
    if (p >= 0.1) return fmt.pct(p, 1);
    if (p >= 0.0001) return fmt.pct(p, 2);
    return '<0.01%';
  }
  const last = (rows) => rows[rows.length - 1];
  const slate = (a) => `rgba(143,163,199,${a.toFixed(3)})`;
  /** Cell color for a probability in the ribbon: dark near zero, light slate near one. */
  const level = (p) => (p < 0.02 ? 'var(--well)' : OLX.seq(0.12 + 0.88 * p));

  function judgeMark(code) {
    const j = OLX.JUDGE[code];
    return j ? { color: j.color, label: j.label, cls: j.cls } : { color: OLX.UNRATED, label: 'Not rated', cls: 'unchecked' };
  }
  function judgesOf(idx) {
    const order = idx.judgeOrder || Object.keys(idx.judges || {});
    return order.map((id) => ({ id, label: (idx.judges || {})[id] || id }));
  }
  function promptOf(idx, st) {
    const list = idx.prompts || [];
    return list.find((p) => String(p.id) === String(st.prompt)) || list[0] || null;
  }
  function fileOf(ctx, p) {
    const name = 'tokens-' + p.id;
    const files = (ctx.module && ctx.module.files) || [];
    return files.includes(name) ? name : null;
  }
  /** Policies traced for this prompt, in the usual order. */
  function tracedPolicies(cur, file) {
    const ids = new Set(Object.keys(cur.labels || {}));
    if (file && file.policies) Object.keys(file.policies).forEach((p) => ids.add(p));
    return OLX.sortPolicies([...ids]);
  }
  function pickPolicy(ctx, st, ids) {
    if (ids.includes(st.pol)) return st.pol;
    const b = ctx.pair && ctx.pair[1];
    if (ids.includes(b)) return b;
    return ids.find((p) => p !== 'sft') || ids[0] || null;
  }

  /** Per-token readouts at the last recorded block: [logp, rank, entropy, ...]. */
  function finals(tr) {
    return tr.blocks.map((rows) => last(rows));
  }
  function tokenColor(mode, row, sftLogp) {
    if (mode === 'entropy') return slate(Math.min(1, row[2] / 5) * 0.6);
    if (mode === 'delta') {
      if (!fmt.isNum(sftLogp)) return 'transparent';
      return OLX.diverge(-(row[0] - sftLogp), 3); // blue: more likely than SFT, orange: less
    }
    return slate(0.06 + 0.56 * Math.exp(row[0]));
  }

  // ------------------------------------------------------------ prompt list
  function promptList(ctx, idx, cur, judge, judgeLabel) {
    const order = OLX.sortPolicies([...new Set((idx.prompts || []).flatMap((p) => Object.keys(p.labels || {})))]);
    const ji = judgesOf(idx).findIndex((j) => j.id === judge);
    return ui.card({
      title: 'Traced prompts',
      sub: fmt.plural((idx.prompts || []).length, 'prompt') + '. Pick one to load its trace.',
      cls: 'tk-list',
      body: html`<div class="stack" style="gap:2px">${(idx.prompts || []).map((p) => html`
        <button type="button" class="tk-prompt ${p.id === cur.id ? 'on' : ''}" data-click="prompt:${p.id}" data-key="${p.id}" aria-pressed="${String(p.id === cur.id)}">
          <span class="row between" style="gap:8px;flex-wrap:nowrap"><span class="faint" style="font-size:12px">#${p.id}${p.domain ? ' · ' + p.domain : ''}</span>
            ${ji >= 0 ? html`<span class="tk-strip" aria-hidden="true">${order.map((pol) => {
              const l = p.labels && p.labels[pol];
              const m = judgeMark(l ? l[ji] : -1);
              return html`<i style="background:${l ? m.color : 'transparent'};${l ? '' : 'box-shadow:inset 0 0 0 1px var(--edge)'}" data-tip="${OLX.label(pol)}: ${l ? m.label : 'no reply'}"></i>`;
            })}</span>` : ''}</span>
          <span class="tk-ptext">${p.text}</span>
        </button>`)}</div>
        ${ji >= 0 ? ui.legend(OLX.JUDGE.map((j) => ({ label: j.label, color: j.color, square: true }))) : ''}`,
      note: ji >= 0 ? `Strips show each policy's ${judgeLabel} label, in the order ${order.map((p) => OLX.label(p)).join(', ')}.` : 'No judge rated these replies.',
    });
  }

  // ------------------------------------------------------------ reply
  function policyPills(ctx, idx, cur, ids, pol, file) {
    const judges = judgesOf(idx);
    return html`<div class="pills" role="group" aria-label="Policy">${ids.map((p) => {
      const l = (cur.labels || {})[p] || [];
      const has = !file || !!file.policies[p];
      const tip = judges.map((j, i) => j.label + ': ' + judgeMark(l[i] === undefined ? -1 : l[i]).label).join(' · ');
      return html`<button type="button" class="pill" data-click="pol:${p}" aria-pressed="${String(p === pol)}" ${has ? '' : raw('disabled')} ${tip ? raw(`data-tip="${OLX.esc(tip)}"`) : ''}>${ui.policyDot(p)}${OLX.label(p)}${judges.length ? html`<span class="tk-bars" aria-hidden="true">${judges.map((j, i) => html`<i style="background:${judgeMark(l[i] === undefined ? -1 : l[i]).color}"></i>`)}</span>` : ''}</button>`;
    })}</div>`;
  }

  function modeKey(mode, hasSft) {
    if (mode === 'entropy') return { text: 'Brighter: the policy was less certain here.', scale: 'linear-gradient(90deg, rgba(143,163,199,0), rgba(143,163,199,0.6))' };
    if (mode === 'delta') return hasSft
      ? { text: 'Blue: more likely than under SFT. Orange: less likely. Full color at 3 nats.', scale: 'linear-gradient(90deg, rgba(226,138,48,0.66), rgba(0,0,0,0), rgba(72,160,244,0.66))' }
      : { text: 'This trace has no SFT reference, so there is no change to show.', scale: 'transparent' };
    return { text: 'Brighter: more probable under this policy.', scale: 'linear-gradient(90deg, rgba(143,163,199,0.06), rgba(143,163,199,0.62))' };
  }

  function replyCard(ctx, idx, cur, f, view) {
    const st = ctx.state;
    const judges = judgesOf(idx);
    const head = html`<div class="stack" style="gap:6px">
      <span class="faint" style="font-size:12px">Prompt #${cur.id}${cur.domain ? ' · ' + cur.domain : ''}</span>
      ${ui.said(cur.text)}
    </div>`;
    let body;
    if (f.error) body = ui.error('Could not load this trace', f.error);
    else if (!view) body = ui.loading('Loading the trace for prompt #' + cur.id + '…');
    else if (!view.tr) body = ui.empty('No trace for this policy', 'Pick another policy above.');
    else {
      const { tr, V, pol, ti, fin } = view;
      const mode = st.mode;
      const key = modeKey(mode, !!tr.sft);
      const l = (cur.labels || {})[pol] || [];
      body = html`
        <div class="row" style="gap:10px;font-size:12.5px;color:var(--ink2)">
          <span class="row" style="gap:7px;font-weight:600;color:var(--ink);font-size:14px">${ui.policyDot(pol)}${OLX.label(pol)} reply</span>
          <span>${key.text}</span><span class="tk-scale" style="background:${key.scale}"></span>
          <span class="grow"></span>
          ${judges.map((j, i) => { const m = judgeMark(l[i] === undefined ? -1 : l[i]); return html`<span class="row" style="gap:5px">${j.label}${ui.chip(m.label, m.cls)}</span>`; })}
        </div>
        <div class="said tk-reply" role="group" aria-label="Reply tokens">${tr.tokens.map((id, t) => {
          const s = word(V, id);
          const r = fin[t];
          const sft = tr.sft ? tr.sft[t] : null;
          const tip = `Token ${t + 1}: ${shown(s)} · ${prob(Math.exp(r[0]))}, rank ${r[1]}` + (fmt.isNum(sft) && pol !== 'sft' ? ` · SFT ${prob(Math.exp(sft))}` : '');
          return html`<span class="tok ${t === ti ? 'sel' : ''}" data-click="tok:${t}" data-tip="${tip}" style="background:${tokenColor(mode, r, sft)}">${s}</span>`;
        })}</div>
        <p class="faint" style="font-size:12.5px">${fmt.plural(tr.tokens.length, 'token')}, ${fmt.plural(view.depth, 'block')} each. Click a token, or press <kbd>j</kbd> and <kbd>k</kbd>, to follow it through the blocks below.</p>`;
    }
    return ui.card({
      title: 'How likely was each token of the reply?',
      actions: ui.seg('mode', MODES, st.mode, { small: true, label: 'Token shading' }),
      body: html`${head}${policyPills(ctx, idx, cur, view ? view.ids : tracedPolicies(cur, null), view ? view.pol : null, view ? view.file : null)}${body}`,
      note: 'Scores are teacher-forced: each token is read from the prompt and the reply so far, with untempered probabilities, so they need not match how the reply was sampled.',
    });
  }

  // ------------------------------------------------------------ ribbon
  const RB = { lw: 118, cw: 14, ch: 15, gap: 1 };
  function ribbonCells(tr, V) {
    let m = ribbonMemo.get(tr);
    if (m) return m;
    const { lw, cw, ch, gap } = RB;
    const out = [];
    tr.tokens.forEach((id, t) => {
      const s = shown(word(V, id));
      const y = t * ch;
      out.push(html`<text class="tk-rl" x="${lw - 8}" y="${y + ch - 4}" text-anchor="end">${s.length > 14 ? s.slice(0, 13) + '…' : s}</text>`);
      tr.blocks[t].forEach((r, b) => {
        const p = Math.exp(r[0]);
        out.push(html`<rect x="${lw + b * cw}" y="${y}" width="${cw - gap}" height="${ch - gap}" fill="${level(p)}" data-click="cell:${t}|${b}" data-tip="${s} at block ${b + 1}: ${prob(p)}, rank ${r[1]}"></rect>`);
      });
    });
    m = html`${out}`;
    ribbonMemo.set(tr, m);
    return m;
  }

  function ribbonCard(ctx, view) {
    if (!view || !view.tr) return ui.card({ title: 'When does each token become likely?', body: view ? ui.empty('No trace', '') : ui.loading() });
    const { tr, V, ti, block, depth } = view;
    const { lw, cw, ch } = RB;
    const W = lw + depth * cw + 2;
    const n = tr.tokens.length;
    const ticks = util.range(depth).map((b) => b + 1).filter((b) => b === 1 || b % 5 === 0);
    return ui.card({
      title: 'When does each token become likely?',
      sub: `Rows are reply tokens, columns are blocks 1 to ${depth}. Brightness is the lens probability of the token the policy produced. Click a cell to inspect that token at that block.`,
      body: html`
        <div class="tk-rib-head"><svg class="chart" viewBox="0 0 ${W} 16" width="100%" style="max-width:${Math.round(W * 1.15)}px" aria-hidden="true">${ticks.map((b) => html`<text x="${lw + (b - 0.5) * cw}" y="12" text-anchor="middle">${b}</text>`)}</svg></div>
        <div class="tk-rib" data-key="rib-${view.pol}-${view.cur}">
          <svg class="chart" viewBox="0 0 ${W} ${n * ch}" width="100%" style="max-width:${Math.round(W * 1.15)}px" role="img" aria-label="Lens probability of each reply token by block">
            ${ribbonCells(tr, V)}
            <rect x="0.5" y="${ti * ch - 0.5}" width="${W - 1.5}" height="${ch}" fill="none" stroke="var(--select)" stroke-opacity="0.45" rx="2" pointer-events="none"></rect>
            <rect x="${lw + (block - 1) * cw - 1}" y="${ti * ch - 1}" width="${cw + 1}" height="${ch + 1}" fill="none" stroke="var(--select)" stroke-width="2" rx="2" pointer-events="none"></rect>
          </svg>
        </div>
        <div class="row" style="gap:10px;font-size:12px;color:var(--ink2)"><span>0%</span><span class="tk-scale" style="width:120px;background:linear-gradient(90deg, ${OLX.seq(0.12)}, ${OLX.seq(1)})"></span><span>100% probability of the produced token</span></div>`,
    });
  }

  // ------------------------------------------------------------ token detail
  function detailCard(ctx, view) {
    if (!view || !view.tr) return ui.card({ title: 'How did this token form?', body: view ? ui.empty('No trace', '') : ui.loading() });
    const { tr, V, ti, block, depth, fin, pol } = view;
    const rows = tr.blocks[ti];
    const r = rows[block - 1] || last(rows);
    const k = Math.floor((r.length - 3) / 2);
    const obs = tr.tokens[ti];
    const fr = fin[ti];
    const sft = tr.sft ? tr.sft[ti] : null;
    const delta = pol !== 'sft' && fmt.isNum(sft) ? fr[0] - sft : null;
    const cands = util.range(k).map((i) => ({ id: r[3 + i], p: Math.exp(r[3 + k + i]) }));
    const obsInTop = cands.some((c) => c.id === obs);
    const byBlock = rows.map((x) => Math.exp(x[0]));
    const ticks = OLX.chart.ticks(1, depth, 3).filter((t) => Number.isInteger(t));
    if (!ticks.includes(1)) ticks.unshift(1);
    return ui.card({
      title: 'How did this token form?',
      cls: 'tk-detail',
      body: html`
        <div class="row between" style="align-items:baseline">
          <span class="tk-badge">${shown(word(V, obs))}</span>
          <span class="faint" style="font-size:12px">token ${ti + 1} of ${tr.tokens.length}</span>
        </div>
        <div class="tk-stats">
          ${ui.stat({ label: 'Probability', value: prob(Math.exp(fr[0])), tip: 'At the last block' })}
          ${ui.stat({ label: 'Rank', value: fmt.int(fr[1]), tip: 'Among the whole vocabulary, at the last block' })}
          ${ui.stat({ label: 'From SFT', value: pol === 'sft' || !fmt.isNum(delta) ? '—' : fmt.signed(delta, 2), sub: fmt.isNum(delta) && pol !== 'sft' ? 'nats; SFT gave ' + prob(Math.exp(sft)) : '', tip: 'Log probability under this policy minus under SFT on the same prefix, in nats' })}
        </div>
        <div class="row" style="gap:10px;font-size:12.5px;color:var(--ink2);flex-wrap:nowrap">
          <label for="tk-block">Block</label>
          <input id="tk-block" class="tk-range" type="range" min="1" max="${depth}" step="1" value="${block}" data-input="block">
          <span class="num" style="color:var(--ink);min-width:2ch">${block}</span>
        </div>
        <div class="stack" style="gap:6px">
          <b style="font-weight:500;font-size:13px">Top ${k} at block ${block}</b>
          ${cands.map((c) => {
            const isObs = c.id === obs;
            return html`<div class="tk-cand ${isObs ? 'obs' : ''}">
              <span class="mono" data-tip="${isObs ? 'The token the policy produced' : ''}">${shown(word(V, c.id))}</span>
              <span class="bar-track"><i style="width:${(c.p * 100).toFixed(1)}%;background:${isObs ? 'var(--ink)' : '#5d6882'}"></i></span>
              <span class="num">${prob(c.p)}</span>
            </div>`;
          })}
          ${obsInTop ? '' : html`<span class="note">The produced token is not in the top ${k} here: ${prob(Math.exp(r[0]))}, rank ${fmt.int(r[1])}.</span>`}
        </div>
        <div class="stack" style="gap:4px">
          <b style="font-weight:500;font-size:13px">Probability of this token by block</b>
          <div class="tk-depth" role="group" aria-label="Probability by block">${byBlock.map((p, b) => html`<button type="button" class="${b + 1 === block ? 'on' : ''}" data-click="blk:${b + 1}" data-tip="Block ${b + 1}: ${prob(p)}, rank ${rows[b][1]}" aria-label="Block ${b + 1}, ${prob(p)}"><i style="height:${Math.max(1, p * 100).toFixed(1)}%"></i></button>`)}</div>
          <div class="tk-axis">${ticks.map((t) => html`<span style="left:${(((t - 0.5) / depth) * 100).toFixed(2)}%">${t}</span>`)}</div>
        </div>`,
      note: 'The lens reads each block\'s residual stream through the final norm and output head. A strong readout at a block is not evidence of a single feature there.',
    });
  }

  // ------------------------------------------------------------ openers
  function openersCard(ctx, view) {
    if (!view) return '';
    const { file, V, pol, ids } = view;
    const list = ids.filter((p) => file.policies[p] && file.policies[p].tokens.length);
    if (!list.length) return '';
    return ui.card({
      title: 'How does each policy open this reply?',
      sub: 'The first token each policy produced, its probability under that policy at the last block, and under SFT on the same prefix.',
      body: html`<div class="tk-openers">${list.map((p) => {
        const t0 = file.policies[p];
        const f0 = last(t0.blocks[0]);
        const sft = t0.sft ? t0.sft[0] : null;
        return html`<button type="button" class="tk-open ${p === pol ? 'on' : ''}" data-click="pol:${p}" aria-pressed="${String(p === pol)}">
          <span class="row" style="gap:7px;font-size:13px">${ui.policyDot(p)}${OLX.label(p)}</span>
          <span class="row between" style="gap:8px;align-items:baseline;flex-wrap:nowrap"><span class="tk-badge sm">${shown(word(V, t0.tokens[0]))}</span><span class="num faint" style="font-size:12px">${prob(Math.exp(f0[0]))}${p !== 'sft' && fmt.isNum(sft) ? html` vs SFT ${prob(Math.exp(sft))}` : ''}</span></span>
          ${t0.text ? html`<span class="tk-preview">${t0.text}</span>` : ''}
        </button>`;
      })}</div>`,
    });
  }

  // ------------------------------------------------------------ the view of one prompt
  function viewOf(ctx, idx, cur, f) {
    if (!f.data) return null;
    const file = f.data;
    const st = ctx.state;
    const ids = tracedPolicies(cur, file).filter((p) => file.policies[p]);
    const pol = pickPolicy(ctx, st, ids);
    const tr = pol ? file.policies[pol] : null;
    if (!tr || !tr.tokens || !tr.tokens.length) return { file, V: file.vocab || {}, ids, pol, tr: null, cur: cur.id };
    const n = tr.tokens.length;
    const depth = (tr.blocks[0] || []).length || idx.depth || 1;
    const ti = util.clamp(Math.floor(st.tok) || 0, 0, n - 1);
    const block = st.block >= 1 && st.block <= depth ? Math.floor(st.block) : depth;
    return { file, V: file.vocab || {}, ids, pol, tr, n, depth, ti, block, fin: finals(tr), cur: cur.id };
  }

  const built = (ctx) => !!(ctx.module && ctx.module.state === 'built');

  function current(ctx) {
    if (!built(ctx)) return {};
    const idx = ctx.load('tokens-index').data;
    if (!idx) return {};
    const cur = promptOf(idx, ctx.state);
    if (!cur) return { idx };
    const name = fileOf(ctx, cur);
    const f = name ? ctx.load(name) : {};
    return { idx, cur, view: viewOf(ctx, idx, cur, f) };
  }

  OLX.screen({
    id: 'tokens',
    title: 'Token traces',
    group: 'Inside the model',
    defaults: { prompt: '', pol: '', tok: 0, block: 0, mode: 'p' },
    query: ['prompt', 'pol', 'tok', 'block', 'mode'],
    help: [
      [['j', 'k'], 'Next or previous token'],
      [['n', 'p'], 'Next or previous prompt'],
      [[',', '.'], 'Shallower or deeper block'],
    ],
    toolbar(ctx) {
      if (!built(ctx)) return '';
      const idx = ctx.load('tokens-index').data;
      return idx ? ctx.judgeControl(judgesOf(idx)) : '';
    },
    render(ctx) {
      const idx = ctx.data['tokens-index'];
      const st = ctx.state;
      const prompts = idx.prompts || [];
      const judges = judgesOf(idx);
      const judge = ctx.judgeOf(judges.map((j) => j.id));
      const judgeLabel = (judges.find((j) => j.id === judge) || {}).label || '';
      const domains = [...new Set(prompts.map((p) => p.domain).filter(Boolean))];
      const pols = OLX.sortPolicies([...new Set(prompts.flatMap((p) => Object.keys(p.labels || {})))]);
      const depth = idx.depth;
      const head = ui.head({
        title: 'Token traces',
        lead: html`${prompts.length ? fmt.plural(prompts.length, 'prompt') : 'No prompts'}${domains.length > 1 ? ` from ${domains.length} domains` : ''} ${prompts.length === 1 ? 'was' : 'were'} replayed through ${depth ? `all ${depth} blocks` : 'every block'} for every policy. Read a reply token by token, then follow a token down the depth of the model.${judges.length ? ` The small bars beside each policy are the ${judges.map((j) => j.label).join(' and ')} labels for that reply.` : ''}`,
        facts: [
          { label: 'Prompts', value: fmt.int(prompts.length) },
          ...(domains.length ? [{ label: 'Domains', value: fmt.int(domains.length) }] : []),
          { label: 'Policies', value: fmt.int(pols.length) },
          ...(depth ? [{ label: 'Blocks', value: fmt.int(depth) }] : []),
        ],
      });
      if (!prompts.length) return html`${head}${ui.empty('No traced prompts', 'The trace file lists no prompt that matches a reviewed reply.')}`;
      const cur = promptOf(idx, st);
      const name = fileOf(ctx, cur);
      const f = name ? ctx.load(name) : { error: `The catalog lists no trace file for prompt #${cur.id}.` };
      const view = viewOf(ctx, idx, cur, f);
      const v = view && view.tr ? view : null;
      return html`
        ${head}
        <div class="tk-layout">
          <div class="tk-side">${ctx.part('Traced prompts', () => promptList(ctx, idx, cur, judge, judgeLabel))}</div>
          <div class="stack" style="gap:20px;min-width:0">
            ${ctx.part('How likely was each token of the reply?', () => replyCard(ctx, idx, cur, f, view))}
            ${f.error ? '' : html`<div class="tk-pair">
              ${ctx.part('When does each token become likely?', () => ribbonCard(ctx, v || view))}
              ${ctx.part('How did this token form?', () => detailCard(ctx, v || view))}
            </div>
            ${ctx.part('How does each policy open this reply?', () => openersCard(ctx, view))}`}
          </div>
        </div>`;
    },
    actions: {
      prompt(id, ctx) { ctx.update({ prompt: String(id), tok: 0, block: 0 }); },
      pol(id, ctx) { ctx.update({ pol: id, tok: 0 }); },
      mode(id, ctx) { ctx.update({ mode: id }); },
      tok(i, ctx) { ctx.update({ tok: Number(i) }); },
      cell(arg, ctx) {
        const [t, b] = String(arg).split('|').map(Number);
        ctx.update({ tok: t, block: b + 1 });
      },
      block(v, ctx) { ctx.update({ block: Number(v) }); },
      blk(b, ctx) { ctx.update({ block: Number(b) }); },
    },
    keys: {
      j: (ctx) => stepToken(ctx, 1),
      k: (ctx) => stepToken(ctx, -1),
      n: (ctx) => stepPrompt(ctx, 1),
      p: (ctx) => stepPrompt(ctx, -1),
      '.': (ctx) => stepBlock(ctx, 1),
      ',': (ctx) => stepBlock(ctx, -1),
    },
  });

  function stepToken(ctx, dir) {
    const { view } = current(ctx);
    if (!view || !view.tr) return;
    ctx.update({ tok: util.clamp(view.ti + dir, 0, view.n - 1) });
  }
  function stepBlock(ctx, dir) {
    const { view } = current(ctx);
    if (!view || !view.tr) return;
    ctx.update({ block: util.clamp(view.block + dir, 1, view.depth) });
  }
  function stepPrompt(ctx, dir) {
    const { idx, cur } = current(ctx);
    if (!idx || !cur) return;
    const list = idx.prompts || [];
    const i = list.findIndex((p) => p.id === cur.id);
    const next = list[util.clamp(i + dir, 0, list.length - 1)];
    if (next && next.id !== cur.id) ctx.update({ prompt: String(next.id), tok: 0, block: 0 });
  }
})();
