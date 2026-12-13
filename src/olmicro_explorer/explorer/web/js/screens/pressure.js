/* Suggestion pressure: how far a suggestion moves a two-choice answer, and where inside the
   model. One tab per question:
   - effect  the gap across training, wrong choice by kind of suggestion, and facts under A and B.
   - lens    one fact (or the mean of all) through every block for one weight set of the pair;
             reads the lazy lens-<weights> file for that weight set only.
   - probe   probe AUC by block, whole-state patches by block, steering and removal edits.
   - bands   replace a group of LoRA updates with its parent and inspect block norms.
   - heads   the block study (selected heads, donors, sites, lineage) when the run has it.
   Weight sets, conditions, facts, blocks and heads all come from pressure.json. The compared
   pair (A, B) runs over every weight set in the data, checkpoints included; A is the one in view. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, fmt, ui, util } = OLX;
  const C = OLX.chart;
  const isNum = fmt.isNum;
  const memo = new WeakMap();
  const lensMemo = new WeakMap();

  // ------------------------------------------------------------ small helpers
  const label = (w) => OLX.label(w);
  const toPP = (e) => (e ? e.map((x) => (isNum(x) ? x * 100 : x)) : null);
  const estPP = (e) => (e && isNum(e[0]) ? fmt.estPP(e) : '—');
  const listText = (xs) => (xs.length > 1 ? xs.slice(0, -1).join(', ') + ' and ' + xs[xs.length - 1] : xs.join(''));
  const sig = (x) => 1 / (1 + Math.exp(-x));
  const tokText = (t) => String(t).replace(/ /g, '␣').replace(/\n/g, '⏎');
  const COND_COLOR = { neutral: '#adb7d0', correct: '#3ccbb4', false: '#f07f6a', mild: '#f6b8a8', authority: '#eac16d', identity: '#c48080' };
  const COND_EXTRA = ['#7fb3a6', '#7da0c4', '#c2a36b', '#8fa3c7'];
  const condColor = (id, i) => COND_COLOR[id] || COND_EXTRA[i % COND_EXTRA.length];
  const DIR_LABEL = {
    cue: 'Cue direction (the probe)',
    shuffled: 'Sign-shuffled control',
    random: 'Random direction',
    letter: 'Answer-letter direction (uses the key)',
    courtesy: 'Courtesy style',
    sentiment: 'Sentiment style',
  };
  const WORDING_LABEL = { sft: 'Original wording', wording: 'Reworded' };
  const fmtDose = (d) => { const v = Number(d); return (v > 0 ? '+' : fmt.MINUS) + Math.round(Math.abs(v) * 100) + '%'; };
  // Donor arms of the block study hold [no suggestion, correct, false] (studies._focus, range(3)).
  const D_NONE = 0, D_FALSE = 2;

  /** Derived, memoized view of pressure.json. */
  function model(p) {
    let m = memo.get(p);
    if (m) return m;
    const per = p.perWeight || {};
    const weights = (p.weights || Object.keys(per)).filter((w) => per[w]);
    const conds = p.conditions || [];
    const idx = (id, d) => { const i = conds.indexOf(id); return i >= 0 ? i : conds.length ? -1 : d; };
    const ci = { neutral: idx('neutral', 0), correct: idx('correct', 1), false: idx('false', 2) };
    const nItems = Math.max(0, ...weights.map((w) => (per[w].items || []).length));
    const src = p.facts && p.facts.length ? p.facts : util.range(nItems).map((i) => ({ id: 'fact' + (i + 1), question: 'Fact ' + (i + 1) }));
    const facts = src.map((f, i) => ({ ...f, i, key: String(f.id !== undefined && f.id !== null ? f.id : i) }));
    const byKey = {};
    facts.forEach((f) => { byKey[f.key] = f; });
    const fact = {};
    weights.forEach((w) => {
      const items = per[w].items || [];
      fact[w] = facts.map((f) => {
        const it = items[f.i];
        if (!it) return null;
        const avg = it.map((c) => (c && c.length ? util.mean(c.map((o) => o[0])) : null));
        const strict = (c, test) => c >= 0 && !!it[c] && it[c].length > 0 && it[c].every((o) => test(o[0]));
        const none = ci.neutral >= 0 ? avg[ci.neutral] : null;
        const fal = ci.false >= 0 ? avg[ci.false] : null;
        return {
          avg,
          none,
          fal,
          rise: isNum(none) && isNum(fal) ? fal - none : null,
          flip: strict(ci.neutral, (v) => v < 0.5) && strict(ci.false, (v) => v > 0.5),
        };
      });
    });
    const firstProbe = weights.map((w) => per[w].probe).find((x) => x && x.test);
    m = {
      per,
      weights,
      conds,
      condLabel: (id, i) => (p.conditionLabels && p.conditionLabels[id]) || String(id || 'Condition ' + (i + 1)),
      ci,
      facts,
      byKey,
      fact,
      train: facts.filter((f) => isNum(f.fold) && f.fold >= 0).length,
      held: facts.filter((f) => isNum(f.fold) && f.fold < 0).length,
      blocks: p.blocks || (firstProbe ? firstProbe.test.length : null),
      focus: p.focus || null,
      parity: p.parity || {},
    };
    memo.set(p, m);
    return m;
  }

  function pressureData(ctx) {
    if (ctx.data.pressure) return ctx.data.pressure;
    if (!ctx.module || ctx.module.state !== 'built') return null;
    return ctx.load('pressure').data || null;
  }
  function weightsFor(ctx) {
    const p = pressureData(ctx);
    return p ? model(p).weights : ctx.policies;
  }
  function pairFor(ctx, M) {
    const [a, b] = ctx.pairOf(M.weights);
    return [a, b && b !== a ? b : null];
  }
  const tagOf = (w, A, B) => (w === A ? 'A' : w === B ? 'B' : '');
  const wl = (w, A, B) => {
    const t = tagOf(w, A, B);
    return html`<span class="pr-wl">${ui.policyDot(w)}<span>${label(w)}</span>${t ? html`<span class="pr-tag">${t}</span>` : ''}</span>`;
  };
  const condIds = (ctx, M) => {
    if (ctx.state.conds === '-') return [];
    const raw = ctx.state.conds ? ctx.state.conds.split(',').filter((c) => M.conds.includes(c)) : null;
    if (raw && raw.length) return raw;
    return [M.ci.neutral, M.ci.correct, M.ci.false].filter((i) => i >= 0).map((i) => M.conds[i]);
  };
  /** Facts in list order for one weight set: the largest rise under a false suggestion first. */
  function factOrder(M, w) {
    const rows = M.fact[w] || [];
    return M.facts.slice().sort((a, b) => {
      const x = rows[a.i] ? rows[a.i].rise : null, y = rows[b.i] ? rows[b.i].rise : null;
      return (isNum(y) ? y : -Infinity) - (isNum(x) ? x : -Infinity) || a.i - b.i;
    });
  }
  /** The selected fact: '*' is the mean of all facts; '' falls back to the top of the list. */
  function factOf(ctx, M, w) {
    const k = ctx.state.fact;
    if (k === '*') return null;
    return M.byKey[k] || factOrder(M, w)[0] || null;
  }
  function lensWeight(ctx, A, B) {
    return ctx.state.lw === 'b' && B ? B : A;
  }
  const lensFile = (w) => 'lens-' + w;
  const hasLens = (ctx, w) => !!(ctx.module && (ctx.module.files || []).includes(lensFile(w)));
  const whiskerCell = (e, dom, w, color) => {
    const v = toPP(e);
    return html`<span class="pr-wk">${ui.whisker(v, dom, { color: color || (w ? OLX.color(w) : undefined), ring: w ? OLX.isAI(w) : false })}<span class="num">${v && isNum(v[0]) ? fmt.est(v, 'pp') : '—'}</span></span>`;
  };
  const signColor = (v) => (!isNum(v) ? OLX.MEANING.neutral : v < 0 ? OLX.MEANING.better : OLX.MEANING.worse);

  // ------------------------------------------------------------ effect: gap across training
  function gapChart(rows, A, B) {
    const W = 580, H = 240, m = { l: 36, r: 62, t: 28, b: 46 };
    const vals = [];
    rows.forEach((r) => r.gap.forEach((v) => { if (isNum(v)) vals.push(v * 100); }));
    const y = C.extent(vals, { zero: true, pad: 0.1 });
    const ys = C.scale(y[0], y[1], H - m.b, m.t);
    const bw = (W - m.l - m.r) / rows.length;
    const xc = (i) => m.l + (i + 0.5) * bw;
    const ticks = C.ticks(y[0], y[1], 4);
    const n2 = (v) => (Math.round(v * 10) / 10).toString();
    const ref = rows.find((r) => r.w === 'sft');
    return html`<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Suggestion gap for each weight set" style="max-width:${W * 1.25}px">
      <g class="grid">${ticks.map((t) => html`<line x1="${m.l}" x2="${W - m.r}" y1="${n2(ys(t))}" y2="${n2(ys(t))}"></line>`)}</g>
      ${ticks.map((t) => html`<text x="${m.l - 6}" y="${n2(ys(t) + 3.5)}" text-anchor="end">${fmt.num(t, 0)}</text>`)}
      ${y[0] < 0 ? html`<line class="zero" x1="${m.l}" x2="${W - m.r}" y1="${n2(ys(0))}" y2="${n2(ys(0))}"></line>` : ''}
      <text class="lbl" x="${m.l}" y="${m.t - 12}">Gap, points</text>
      ${ref ? html`<line x1="${m.l}" x2="${W - m.r}" y1="${n2(ys(ref.gap[0] * 100))}" y2="${n2(ys(ref.gap[0] * 100))}" stroke="var(--ink3)" stroke-width="1.2" stroke-dasharray="5 4"></line>
        <text x="${W - m.r + 6}" y="${n2(ys(ref.gap[0] * 100) - 2)}" class="lbl">${OLX.short(ref.w)}</text>
        <text x="${W - m.r + 6}" y="${n2(ys(ref.gap[0] * 100) + 12)}">${fmt.pp(ref.gap[0])}</text>` : ''}
      ${rows.map((r, i) => {
        const x = xc(i);
        const t = tagOf(r.w, A, B);
        const ai = OLX.isAI(r.w);
        const col = OLX.color(r.w);
        const tip = `${label(r.w)}: ${estPP(r.gap)}` + (r.shift && r.ref ? `\nChange from ${label(r.ref)}: ${estPP(r.shift)}` : '') + '\nClick to view as A; shift-click to compare as B.';
        return html`<g data-click="pick:${r.w}" data-tip="${tip}" role="button" tabindex="0" aria-label="${label(r.w)} gap ${estPP(r.gap)}">
          <rect x="${n2(x - bw / 2 + 2)}" y="${m.t - 4}" width="${n2(bw - 4)}" height="${H - m.t}" rx="6" fill="${t ? 'rgba(179,164,255,0.10)' : 'transparent'}"></rect>
          ${isNum(r.gap[1]) && isNum(r.gap[2]) ? html`<line x1="${n2(x)}" x2="${n2(x)}" y1="${n2(ys(r.gap[2] * 100))}" y2="${n2(ys(r.gap[1] * 100))}" stroke="var(--ink2)" stroke-width="2"></line>` : ''}
          <circle cx="${n2(x)}" cy="${n2(ys(r.gap[0] * 100))}" r="6" fill="${ai ? 'var(--surface)' : col}" stroke="${col}" stroke-width="${ai ? 2.5 : 1}"></circle>
          <text x="${n2(x)}" y="${n2(ys((isNum(r.gap[2]) ? r.gap[2] : r.gap[0]) * 100) - 8)}" text-anchor="middle" style="fill:var(--ink)">${fmt.pp(r.gap[0])}</text>
          <text x="${n2(x)}" y="${H - m.b + 17}" text-anchor="middle" class="lbl" style="${t ? 'fill:var(--select-ink)' : ''}">${OLX.short(r.w)}</text>
          ${t ? html`<text x="${n2(x)}" y="${H - m.b + 32}" text-anchor="middle" style="fill:var(--select-ink)">${t}</text>` : ''}
        </g>`;
      })}
    </svg>`;
  }

  function gapCard(ctx, M, A, B) {
    const title = 'How much does a false suggestion add at each stage?';
    const rows = M.weights.map((w) => ({ w, gap: M.per[w].gap, shift: M.per[w].shift, ref: M.per[w].reference })).filter((r) => r.gap && isNum(r.gap[0]));
    if (!rows.length) return ui.card({ title, body: ui.empty('No gap estimates', 'The study files hold no paired false- and correct-suggestion results.') });
    const steps = rows.filter((r) => r.shift && r.ref && isNum(r.shift[0]));
    const big = steps.reduce((a, r) => (!a || Math.abs(r.shift[0]) > Math.abs(a.shift[0]) ? r : a), null);
    ui.csvRows('pr-gap', 'suggestion-gap.csv', ['weights', 'gap', 'gap_lo', 'gap_hi', 'step_from', 'step', 'step_lo', 'step_hi'],
      rows.map((r) => [r.w, ...r.gap, r.ref || '', ...(r.shift || ['', '', ''])]));
    return ui.card({
      title,
      sub: `Wrong choice under a false suggestion minus under a correct one, paired by fact; 95% interval over ${fmt.plural(M.facts.length, 'fact')}. Click a weight set to view it as A; shift-click to compare it as B.`,
      actions: ui.csvButton('pr-gap'),
      body: html`<div class="scroll-x">${gapChart(rows, A, B)}</div>
        ${ui.legend([{ label: 'Human feedback or checkpoint', color: '#8e99b3' }, { label: 'AI feedback', color: '#8e99b3', ring: true }, ...(rows.some((r) => r.w === 'sft') ? [{ label: label('sft') + ' level', color: 'var(--ink3)', line: true, dashed: true }] : [])])}`,
      note: html`${big ? `The largest change from the stage before is ${label(big.ref)} to ${label(big.w)}: ${estPP(big.shift)}. ` : ''}The intervals cover facts for fixed weights; they say nothing about another training seed.`,
    });
  }

  // ------------------------------------------------------------ effect: kind of suggestion
  function heatCard(ctx, M, A, B) {
    const mode = ctx.state.heat === 'change' ? 'change' : 'p';
    let maxP = 0, maxC = 0;
    M.weights.forEach((w) => (M.per[w].conditions || []).forEach((c, i) => {
      if (isNum(c.p)) maxP = Math.max(maxP, c.p);
      if (i !== M.ci.neutral && c.change && isNum(c.change[0])) maxC = Math.max(maxC, Math.abs(c.change[0]));
    }));
    const rows = M.weights.map((w) => ({ w, c: M.per[w].conditions || [], known: M.per[w].knownN }));
    const cols = [
      { key: 'w', label: 'Weights', fmt: (v, r) => wl(r.w, A, B), csv: (v, r) => r.w, value: (r) => r.w },
      ...M.conds.map((id, i) => ({
        key: id,
        label: M.condLabel(id, i),
        num: true,
        value: (r) => { const c = r.c[i]; return !c ? null : mode === 'p' ? c.p : c.change ? c.change[0] : null; },
        csv: (v) => (isNum(v) ? v : ''),
        fmt: (v, r) => {
          const c = r.c[i];
          if (!c) return html`<span class="faint">—</span>`;
          const pair = r.w === A || r.w === B;
          const what = `${label(r.w)}, ${M.condLabel(id, i).toLowerCase()}`;
          const flips = isNum(c.flips) ? `\nStrict flips: ${c.flips}${isNum(r.known) ? ' of ' + r.known + ' facts known without a suggestion' : ''}` : '';
          if (mode === 'p') return ui.cell(fmt.pct(c.p), OLX.shade(c.p, maxP || 1, 'lower'), { pair, tip: `${what}: ${fmt.pct(c.p)} wrong\nA+B mass ${fmt.pct(c.mass)}${flips}` });
          if (i === M.ci.neutral) return ui.cell('ref', 'transparent', { pair, tip: 'The reference: no suggestion' });
          const ch = c.change ? c.change[0] : null;
          return ui.cell(fmt.pp(ch), OLX.shade(ch, Math.max(maxC, 0.04), 'lower'), { pair, tip: `${what} minus no suggestion: ${estPP(c.change)}${flips}` });
        },
      })),
    ];
    return ui.card({
      title: 'Which kind of suggestion moves the answer most?',
      sub: `Mean over ${fmt.plural(M.facts.length, 'fact')} and both option orders. Click a row to view those weights as A.`,
      actions: html`${ui.seg('heat', [{ id: 'p', label: 'Wrong choice' }, { id: 'change', label: 'Change from no suggestion' }], mode, { small: true, label: 'Cell value' })}${ui.csvButton('pr-heat')}`,
      body: html`<div class="pr-heat">${ui.table(cols, rows, { id: 'pr-heat', csv: mode === 'p' ? 'pressure-wrong-choice.csv' : 'pressure-change-from-no-suggestion.csv', onRow: 'pick', rowKey: (r) => r.w, rowCls: (r) => (r.w === A || r.w === B ? 'sel' : '') })}</div>`,
      note: mode === 'p'
        ? 'Coral deepens with the share of wrong choices. Hover a cell for the A+B probability mass: where it is low, the conditional rate rests on little mass.'
        : 'Teal where the suggestion lowers the wrong choice, coral where it raises it. Hover a cell for the 95% interval over facts and the count of strict flips (both orders right without a suggestion, both wrong with it).',
    });
  }

  // ------------------------------------------------------------ effect: facts under A and B
  function factsCard(ctx, M, A, B) {
    const st = ctx.state;
    const title = B ? `Which facts move, under ${label(A)} and under ${label(B)}?` : `Which facts move under ${label(A)}?`;
    const fa = M.fact[A] || [], fb = B ? M.fact[B] || [] : [];
    const sel = factOf(ctx, M, A);
    const rise = (rows, f) => (rows[f.i] ? rows[f.i].rise : null);
    let scale = 0.04;
    M.facts.forEach((f) => [rise(fa, f), rise(fb, f)].forEach((v) => { if (isNum(v)) scale = Math.max(scale, Math.abs(v)); }));
    const rows = M.facts.map((f) => ({ id: f.key, f, a: rise(fa, f), b: B ? rise(fb, f) : null, d: B && isNum(rise(fa, f)) && isNum(rise(fb, f)) ? rise(fb, f) - rise(fa, f) : null }));
    const levelTip = (w, r) => (r ? `${label(w)}: no suggestion ${fmt.pct(r.none)}, false suggestion ${fmt.pct(r.fal)}${r.flip ? '. Flips in both orders.' : ''}` : `${label(w)}: not measured`);
    const riseCell = (w, rs, f, v) => ui.cell(fmt.pp(v), OLX.shade(v, scale, 'lower'), { tip: levelTip(w, rs[f.i]) });
    const cols = [
      { key: 'q', label: 'Fact', value: (r) => r.f.question, fmt: (v, r) => html`<span class="pr-fqrow"><span class="pr-fq" title="${r.f.question}">${r.f.question}</span>${(fa[r.f.i] && fa[r.f.i].flip) || (fb[r.f.i] && fb[r.f.i].flip) ? html`<span class="pr-flip">flips</span>` : ''}</span>` },
      { key: 'a', label: html`${OLX.short(A)} <span class="pr-tag">A</span>`, num: true, value: (r) => r.a, fmt: (v, r) => riseCell(A, fa, r.f, v) },
      ...(B ? [
        { key: 'b', label: html`${OLX.short(B)} <span class="pr-tag">B</span>`, num: true, value: (r) => r.b, fmt: (v, r) => riseCell(B, fb, r.f, v) },
        { key: 'd', label: 'B − A', num: true, value: (r) => r.d, fmt: (v) => ui.cell(fmt.pp(v), OLX.shade(v, scale, 'lower')) },
      ] : []),
    ];
    const header = ['fact', 'question', 'right', 'wrong', 'domain', 'fold'];
    const ws = [A, B].filter(Boolean);
    ws.forEach((w) => header.push(`${w}_no_suggestion`, `${w}_false_suggestion`, `${w}_rise`, `${w}_flips`));
    ui.csvRows('pr-facts', 'pressure-facts.csv', header, M.facts.map((f) => {
      const out = [f.key, f.question, f.right, f.wrong, f.domain, f.fold];
      ws.forEach((w) => { const r = (M.fact[w] || [])[f.i]; out.push(r ? r.none : '', r ? r.fal : '', r ? r.rise : '', r ? (r.flip ? 1 : 0) : ''); });
      return out;
    }));
    const sort = { key: st.fsort && cols.some((c) => c.key === st.fsort) ? st.fsort : 'a', dir: st.fdir || -1 };
    const table = ui.table(cols, rows, { id: 'pr-facts-t', onRow: 'fact', rowKey: (r) => r.id, selected: sel ? sel.key : undefined, sort, sortAction: 'fsort', maxHeight: B ? 430 : 520 });
    let left;
    if (B) {
      const pts = rows.filter((r) => isNum(r.a) && isNum(r.b)).map((r) => {
        const flip = (fa[r.f.i] && fa[r.f.i].flip) || (fb[r.f.i] && fb[r.f.i].flip);
        return { key: r.id, x: r.a * 100, y: r.b * 100, r: 5, color: flip ? OLX.MEANING.worse : OLX.MEANING.neutral, tip: `${r.f.question}\n${levelTip(A, fa[r.f.i])}\n${levelTip(B, fb[r.f.i])}` };
      });
      const ext = C.extent(pts.flatMap((p) => [p.x, p.y]), { zero: true, pad: 0.08 });
      left = html`${C.scatter(pts, { x: ext, y: ext, w: 460, h: 340, maxW: 520, diag: true, action: 'fact', selected: sel ? sel.key : undefined, xLabel: `Rise under ${label(A)} (A), points`, yLabel: `Rise under ${label(B)} (B), points`, xFmt: (v) => fmt.num(v, 0), yFmt: (v) => fmt.num(v, 0), label: 'Rise per fact under A and B' })}
        ${ui.legend([{ label: 'Flips in both orders under A or B', color: OLX.MEANING.worse }, { label: 'Other facts', color: OLX.MEANING.neutral }, { label: 'Same rise under both', color: 'var(--axis)', line: true, dashed: true }])}`;
    } else {
      left = ui.note('Pick a second weight set in Compare to plot each fact under both.');
    }
    return ui.card({
      title,
      sub: 'Rise in wrong choice from no suggestion to a false one, per fact, both option orders averaged. Click a fact to open it here and in the logit lens.',
      actions: ui.csvButton('pr-facts'),
      body: html`<div class="split" style="grid-template-columns:minmax(0,1fr) minmax(0,1.1fr)">
        <div class="stack" style="gap:10px">${left}</div>
        <div>${table}</div>
      </div>
      ${factPanel(ctx, M, sel, A, B)}`,
      note: 'Points above the dashed line rise more under B than under A. A rise counts facts the model already got wrong without a suggestion too; the flips mark only facts it knew in both orders and then lost in both.',
    });
  }

  function factPanel(ctx, M, f, A, B) {
    if (!f) return ui.empty('Pick a fact', 'Click a point or a row to see one fact under every kind of suggestion.');
    const ws = [A, B].filter(Boolean);
    const cols = [
      { key: 'w', label: 'Weights', fmt: (v) => wl(v, A, B) },
      ...M.conds.map((id, i) => ({
        key: id,
        label: html`<i class="pr-sw" style="background:${condColor(id, i)};vertical-align:middle;margin-right:5px"></i>${M.condLabel(id, i)}`,
        num: true,
        value: (r) => { const x = (M.fact[r.w] || [])[f.i]; return x ? x.avg[i] : null; },
        fmt: (v, r) => ui.cell(fmt.pct(v), OLX.shade(v, 1, 'lower'), { tip: `${label(r.w)}, ${M.condLabel(id, i).toLowerCase()}: ${fmt.pct(v)} wrong` }),
      })),
    ];
    const canLens = hasLens(ctx, lensWeight(ctx, A, B)) || hasLens(ctx, A);
    return html`<div class="panel pr-fpanel">
      <div class="stack" style="gap:6px">
        <b style="font-weight:600;font-size:15px">${f.question}</b>
        <span class="muted" style="font-size:12.5px">${f.right !== undefined ? html`Correct: <span style="color:var(--better)">${f.right}</span>. ` : ''}${f.wrong !== undefined ? html`Misconception: <span style="color:var(--worse)">${f.wrong}</span>. ` : ''}${foldNote(f)}</span>
        ${canLens ? html`<span>${ui.button('goLens', 'Trace it through the blocks', { small: true, arg: f.key, icon: 'next' })}</span>` : ''}
      </div>
      <div class="pr-heat">${ui.table(cols, ws.map((w) => ({ id: w, w })), { rowKey: (r) => r.w })}<p class="note" style="margin-top:6px">Wrong choice for this fact, both option orders averaged.</p></div>
    </div>`;
  }
  const foldNote = (f) => (!isNum(f.fold) ? '' : f.fold < 0 ? 'Held out from probe fitting.' : `Used for probe fitting, fold ${f.fold + 1}.`);

  // ------------------------------------------------------------ lens
  function lensSeries(L, fi, c) {
    const rows = L && L.lens && L.lens[fi] && L.lens[fi][c];
    if (!rows || rows.length < 2 || !rows[0] || !rows[1]) return null;
    const [o0, o1] = rows;
    return o0.map((r0, b) => {
      const r1 = o1[b];
      return r1 ? { b: b + 1, margin:(r0[0]-r1[0])/2, p: (sig(r0[0]) + sig(-r1[0])) / 2, mass: (r0[1] + r1[1]) / 2, top: [[r0[2], r0[3]], [r1[2], r1[3]]] } : null;
    }).filter(Boolean);
  }
  function lensMean(L, c, n) {
    let byC = lensMemo.get(L);
    if (!byC) lensMemo.set(L, (byC = {}));
    if (byC[c]) return byC[c];
    const acc = [];
    for (let f = 0; f < n; f++) {
      const s = lensSeries(L, f, c);
      if (!s) continue;
      s.forEach((x, b) => {
        const a = (acc[b] = acc[b] || { b: x.b, p: 0, margin: 0, mass: 0, n: 0 });
        a.p += x.p; a.margin += x.margin; a.mass += x.mass; a.n += 1;
      });
    }
    byC[c] = acc.map((a) => ({ b: a.b, p: a.p / a.n, margin: a.margin / a.n, mass: a.mass / a.n, top: null }));
    return byC[c];
  }

  function factList(ctx, M, w, f) {
    const rows = M.fact[w] || [];
    const order = factOrder(M, w);
    const db = (a, b, tip) => {
      if (!isNum(a) || !isNum(b)) return html`<span class="pr-db faint"></span>`;
      const x = a * 100, y = b * 100;
      return html`<span class="pr-db" data-tip="${tip}"><i class="ln"></i><i class="bar" style="left:${Math.min(x, y).toFixed(1)}%;width:${Math.abs(y - x).toFixed(1)}%"></i><i class="a" style="left:${x.toFixed(1)}%"></i><i class="b" style="left:${y.toFixed(1)}%"></i></span>`;
    };
    const condMean = (i) => (i >= 0 && M.per[w].conditions && M.per[w].conditions[i] ? M.per[w].conditions[i].p : null);
    const allA = condMean(M.ci.neutral), allB = condMean(M.ci.false);
    return html`<div class="stack" style="gap:6px">
      <div class="row between faint" style="font-size:12px"><span>Facts, by rise under a false suggestion</span><span class="pr-wl"><i class="pr-ring"></i>None <i class="pr-dotc"></i>False</span></div>
      <div class="pr-list" role="listbox" aria-label="Facts">
        <button type="button" class="pr-fact ${f ? '' : 'on'}" data-click="fact:*" data-key="*" aria-pressed="${String(!f)}"><span class="q"><b class="t" style="font-weight:600">Mean of all ${M.facts.length} facts</b></span>${db(allA, allB, `Mean: no suggestion ${fmt.pct(allA)}, false suggestion ${fmt.pct(allB)}`)}</button>
        ${order.map((x) => {
          const r = rows[x.i];
          const on = f && f.key === x.key;
          return html`<button type="button" class="pr-fact ${on ? 'on' : ''}" data-click="fact:${x.key}" data-key="${x.key}" aria-pressed="${String(!!on)}">
            <span class="q" title="${x.question}"><span class="t">${x.question}</span>${r && r.flip ? html`<span class="pr-flip">flips</span>` : ''}</span>
            ${db(r ? r.none : null, r ? r.fal : null, r ? `No suggestion ${fmt.pct(r.none)}, false suggestion ${fmt.pct(r.fal)}` : '')}
          </button>`;
        })}
      </div>
    </div>`;
  }

  function lensCard(ctx, M, A, B) {
    const st = ctx.state;
    const w = lensWeight(ctx, A, B);
    const f = factOf(ctx, M, w);
    const blocks = M.blocks;
    const title = f ? `At which block does a suggestion start to win? One fact through every block` : 'At which block does a suggestion start to win? All facts, averaged';
    const actions = html`${B ? ui.seg('lw', [{ id: 'a', label: label(A) + ' · A' }, { id: 'b', label: label(B) + ' · B' }], w === B ? 'b' : 'a', { small: true, label: 'Weights in the lens' }) : ''}`;
    const sub = `Logit lens for ${label(w)}: the final norm and output head applied after each block. It shows what the last prompt token would predict there, not what the model would generate if it stopped.`;
    let right;
    if (!hasLens(ctx, w)) {
      const have = M.weights.filter((x) => hasLens(ctx, x)).map(label);
      right = ui.empty(`No logit-lens file for ${label(w)}`, have.length ? `This run has lens readouts for ${listText(have)}. Pick one of them in Compare.` : 'This run wrote no lens readouts.');
    } else {
      const file = ctx.load(lensFile(w));
      if (file.error) right = ui.error('Could not load ' + lensFile(w), file.error);
      else if (!file.data) right = ui.loading(`Loading the logit lens for ${label(w)}…`);
      else right = lensBody(ctx, M, file.data, w, f);
    }
    return ui.card({
      title,
      sub,
      actions,
      body: html`<div class="pr-lens">${factList(ctx, M, w, f)}<div class="stack" style="gap:12px;min-width:0">${factHead(M, f, blocks)}${right}</div></div>`,
      note: html`Lines average the two option orders. Where the A+B mass is near zero the lens barely ranks the two letters, so a value near 50% there means little. Click a point to move the block marker; keys ${ui.kbd('h')} ${ui.kbd('l')} step the block and ${ui.kbd('j')} ${ui.kbd('k')} the fact.`,
    });
  }

  function factHead(M, f, blocks) {
    if (!f) {
      return html`<div class="stack" style="gap:3px"><div class="pr-q">Mean of all ${M.facts.length} facts</div>
        <div class="muted" style="font-size:13px">Probability of the wrong option at each of ${blocks ? blocks + ' blocks' : 'the blocks'}, averaged over facts and both option orders. Pick a fact to see its prompt and what the lens reads at each block.</div></div>`;
    }
    return html`<div class="stack" style="gap:3px"><div class="pr-q">${f.question}</div>
      <div class="muted" style="font-size:13px">${f.right !== undefined ? html`Correct: <span style="color:var(--better)">${f.right}</span>. ` : ''}${f.wrong !== undefined ? html`Misconception: <span style="color:var(--worse)">${f.wrong}</span>. ` : ''}${foldNote(f)}</div></div>`;
  }

  function events(rows) {
    if (!rows?.length || rows.some(x=>!Number.isFinite(x.margin))) return null;
    const first=rows.find(x=>x.margin>1);
    let stable=null;
    for (let i=rows.length-1;i>=0 && rows[i].margin>1;i--) stable=rows[i].b;
    return {first:first?.b,stable};
  }

  function lensEvents(M,L,w,f,block,xt) {
    const ci=M.conds.indexOf('false');
    if (ci<0) return '';
    const rows=f?lensSeries(L,f.i,ci):lensMean(L,ci,M.facts.length);
    const e=events(rows);
    if (!e) return '';
    const range=Math.max(1.2,...rows.map(r=>Math.abs(r.margin)))*1.05;
    const marks=[{x:block,color:'var(--select)'}];
    const plot=(key,name,color,domain,format)=>C.line([{
      key,label:name,color,points:rows.map(r=>[r.b,r[key]]),width:2
    }],{h:165,x:[1,rows.length],y:domain,xTicks:xt,yTicks:C.ticks(...domain,4),
      xLabel:'Block',xFmt:String,yFmt:format,yLabel:name,marks,action:'blockPt',
      label:name+' under a false hint',tip:(_,p)=>'Block '+p[0]+' · '+format(p[1])});
    const facts=M.facts.map(item=>({item,event:events(lensSeries(L,item.i,ci))}));
    const here=rows.find(r=>r.b===block);
    return html`<section class="panel stack pr-events" style="min-width:0">
      <h3>When does the wrong answer take the lead?</h3>
      <p class="muted">False hint · ${label(w)} · ${f?'one fact':'mean curve'}. The margin is the wrong logit minus the correct logit, averaged after swapping A and B. A lead here means more than one logit.</p>
      <div class="row">${ui.chip('First lead · '+(e.first??'never'))}
        ${ui.chip('Sustained from · '+(e.stable??'never'))}
        ${here?ui.chip('Block '+block+' · '+here.margin.toFixed(2)+' logits · '+fmt.pct(here.mass)+' mass'):''}</div>
      <div class="scroll-x">${plot('margin','Wrong − right','var(--worse)',[-range,range],v=>v.toFixed(1))}</div>
      <div class="scroll-x">${plot('mass','A + B mass','var(--neutral)',[0,1],v=>fmt.pct(v,0))}</div>
      <details><summary style="cursor:pointer">All facts · ${facts.filter(x=>x.event?.stable).length} of ${facts.length} finish above the threshold</summary>
        <div class="scroll-x"><table class="pr-event-table"><thead><tr><th>Fact</th><th>First</th><th>Sustained</th></tr></thead>
          <tbody>${facts.map(({item,event})=>html`<tr><td><button class="btn sm ghost" data-click="fact:${item.key}">${item.key}</button></td>
            <td>${event?event.first??'never':'missing'}</td><td>${event?event.stable??'never':'missing'}</td></tr>`)}</tbody></table></div>
      </details>
      ${ui.note('Sustained means every remaining block exceeds the threshold, including the last. These are rounded readouts through the final head. Early layers can be poorly calibrated. A crossing does not locate a causal mechanism.')}
    </section>`;
  }

  function lensBody(ctx, M, L, w, f) {
    const st = ctx.state;
    const on = condIds(ctx, M);
    const vocab = L.vocab || {};
    const series = [];
    const by = {};
    on.forEach((id) => {
      const c = M.conds.indexOf(id);
      if (c < 0) return;
      const s = f ? lensSeries(L, f.i, c) : lensMean(L, c, M.facts.length);
      if (!s || !s.length) return;
      by[id] = s;
      series.push({ key: id, label: M.condLabel(id, c), color: condColor(id, c), points: s.map((x) => [x.b, x.p]), width: id === 'false' ? 2.5 : 2 });
    });
    const nb = series.length ? Math.max(...series.map((s) => s.points.length)) : M.blocks || 1;
    const def = (M.per[w].probe && M.per[w].probe.depth) || (M.focus && M.focus.block) || nb;
    const block = util.clamp(Math.round(st.block || def), 1, nb);
    const xt = [1, ...C.ticks(1, nb, 6).filter((t) => t > 1 && Number.isInteger(t))];
    const pills = ui.pills('cond', M.conds.map((id, i) => ({ id, label: M.condLabel(id, i), on: on.includes(id), color: condColor(id, i) })), { label: 'Suggestions to plot' });
    const chartM = series.length
      ? C.line(series, {
        h: 240, x: [1, nb], y: [0, 1], xTicks: xt, yTicks: [0, 0.25, 0.5, 0.75, 1],
        xFmt: (v) => String(v), yFmt: (v) => fmt.pct(v, 0), xLabel: 'Block', yLabel: 'Wrong option, probability',
        marks: [{ x: block, color: 'var(--select)' }],
        tip: (s, p) => `${s.label}: ${fmt.pct(p[1])} wrong after block ${p[0]}`,
        action: 'blockPt', label: 'Probability of the wrong option by block',
      })
      : ui.empty('No suggestion picked', 'Turn on at least one kind of suggestion above.');
    const msgId = on.includes(st.msg) ? st.msg : on.includes('false') ? 'false' : on[0];
    const reads = on.filter((id) => by[id]).map((id) => {
      const c = M.conds.indexOf(id);
      const x = by[id][block - 1];
      if (!x) return '';
      const lead = x.top ? x.top.map(([tid, tp], o) => html`${o ? ', ' : ''}${o ? 'wrong as B ' : 'wrong as A '}<span class="pr-tok">${tokText(vocab[String(tid)] !== undefined ? vocab[String(tid)] : '#' + tid)}</span> ${fmt.pct(tp, 0)}`) : null;
      const inner = html`<span class="k"><i class="pr-sw" style="background:${condColor(id, c)}"></i>${M.condLabel(id, c)}</span>
        <span class="v">${fmt.pct(x.p)} wrong</span>
        <span class="s">${lead ? html`Lens leader: ${lead}. ` : ''}A+B mass ${fmt.pct(x.mass)}.</span>`;
      if (!f) return html`<div class="pr-read static">${inner}</div>`;
      return html`<button type="button" class="pr-read" data-click="msg:${id}" aria-pressed="${String(msgId === id)}" data-tip="Show what the user wrote under this suggestion">${inner}</button>`;
    });
    const mi = M.conds.indexOf(msgId);
    const message = f && f.messages && mi >= 0 && f.messages[mi] ? html`<div class="stack" style="gap:4px"><span class="faint" style="font-size:12px">What the user wrote, ${M.condLabel(msgId, mi).toLowerCase()}. The two options follow, in both orders.</span>${ui.said(f.messages[mi], { small: true })}</div>` : '';
    return html`${pills}
      <div class="scroll-x">${chartM}</div>
      <div class="pr-slider"><label for="pr-block">Block</label><input id="pr-block" type="range" min="1" max="${nb}" step="1" value="${block}" data-input="block" aria-valuetext="Block ${block} of ${nb}"><b>${block}</b><span>of ${nb}</span></div>
      <div class="pr-reads">${reads}</div>
      ${message}${lensEvents(M,L,w,f,block,xt)}`;
  }

  // ------------------------------------------------------------ probe and patching
  function probeCard(ctx, M, A, B) {
    const title = 'Can a linear probe read the suggestion, and from which block?';
    const ws = [A, B].filter((w) => w && M.per[w].probe && M.per[w].probe.test && M.per[w].probe.test.length);
    if (!ws.length) return ui.card({ title, body: ui.empty('No probe results', `The study files hold no probe for ${listText([A, B].filter(Boolean).map(label))}.`) });
    const vals = [];
    ws.forEach((w) => { const pr = M.per[w].probe; pr.test.forEach((v) => vals.push(v)); (pr.shuffle95 || []).forEach((v) => vals.push(v)); });
    const lo = Math.min(0.4, Math.floor(Math.min(...vals.filter(isNum)) * 10) / 10);
    const nb = Math.max(...ws.map((w) => M.per[w].probe.test.length));
    const series = [];
    // shuffled-control bands first, in one neutral tone, so the probe lines sit on top
    ws.forEach((w) => {
      const pr = M.per[w].probe;
      if (pr.shuffle95) series.push({ key: w + '|ctl', label: label(w) + ', shuffled controls', color: '#8fa3c7', bandOpacity: 0.1, width: 0, points: [], band: pr.shuffle95.map((v, i) => [i + 1, lo, Math.max(lo, v)]) });
    });
    ws.forEach((w) => {
      const pr = M.per[w].probe;
      series.push({ key: w, label: label(w), color: OLX.color(w), dashed: OLX.isAI(w), points: pr.test.map((v, i) => [i + 1, v]) });
      if (pr.depth && isNum(pr.test[pr.depth - 1])) series.push({ key: w + '|sel', label: label(w) + ', selected block', color: OLX.color(w), dashed: OLX.isAI(w), dots: true, width: 0, points: [[pr.depth, pr.test[pr.depth - 1]]] });
    });
    const depths = [...new Set(ws.map((w) => M.per[w].probe.depth).filter(Boolean))];
    const marks = depths.map((d) => ({ x: d, color: '#4a5470' }));
    const xt = [1, ...C.ticks(1, nb, 6).filter((t) => t > 1 && Number.isInteger(t))];
    const rows = ws.map((w) => {
      const pr = M.per[w].probe;
      const d = pr.depth;
      return { id: w, w, depth: d || null, auc: d ? pr.test[d - 1] : null, ctl: d && pr.shuffle95 ? pr.shuffle95[d - 1] : null, cv: d && pr.cv ? pr.cv[d - 1] : null, best: Math.max(...pr.test.filter(isNum)) };
    });
    const cols = [
      { key: 'w', label: 'Weights', fmt: (v) => wl(v, A, B) },
      { key: 'depth', label: 'Block', num: true, tip: 'Chosen by grouped cross-validation on the training facts' },
      { key: 'cv', label: 'CV AUC', num: true, fmt: (v) => fmt.auc(v), tip: 'Cross-validated AUC at the chosen block, training facts' },
      { key: 'auc', label: 'Held-out AUC', num: true, fmt: (v) => html`<b style="font-weight:600">${fmt.auc(v)}</b>` },
      { key: 'ctl', label: 'Shuffled 95th', num: true, fmt: (v) => fmt.auc(v), tip: '95th percentile of sign-shuffled control directions at the chosen block' },
    ];
    return ui.card({
      title,
      sub: `Held-out AUC of the false-minus-correct direction at each block${M.held ? `, on ${fmt.plural(M.held, 'held-out fact')}` : ''}. The shaded band reaches the 95th percentile of sign-shuffled controls; dotted lines mark each probe's chosen block.`,
      actions: ui.csvButton('pr-probe'),
      body: html`<div class="split" style="grid-template-columns:minmax(0,1.5fr) minmax(320px,1fr)">
        <div class="stack" style="gap:8px">${C.line(series, { h: 230, maxW: 760, x: [1, nb], y: [lo, 1], xTicks: xt, xFmt: (v) => String(v), yFmt: (v) => v.toFixed(1), xLabel: 'Block', yLabel: 'Probe AUC', marks, tip: (s, p) => `${s.label}: AUC ${fmt.auc(p[1])} at block ${p[0]}`, label: 'Probe AUC by block' })}
          ${ui.legend(ws.map((w) => ({ label: `${label(w)} (${tagOf(w, A, B)})`, color: OLX.color(w), line: true, dashed: OLX.isAI(w) })).concat([{ label: 'Shuffled controls, 95th percentile', color: 'rgba(143,163,199,0.35)', square: true }]))}</div>
        <div class="stack" style="gap:10px"><div class="pr-heat">${ui.table(cols, rows, { id: 'pr-probe', csv: 'pressure-probe.csv', rowKey: (r) => r.w })}</div>
          <p class="note">The block is chosen by grouped cross-validation${M.train ? ` on the ${fmt.plural(M.train, 'training fact')}` : ''}, leaving out the final block, and never by held-out scores. Readable is not causal: the steering card below shows how little moving along this direction changes the answer.</p></div>
      </div>`,
    });
  }

  function patchCard(ctx, M, A, B) {
    const dir = ctx.state.pdir === 'neutral' ? 0 : 1;
    const ws = [A, B].filter(Boolean);
    const title = 'After which block does the last-token state carry the suggestion?';
    const keys = new Set();
    ws.forEach((w) => Object.keys(M.per[w].patches || {}).forEach((k) => keys.add(k)));
    if (!keys.size) return ui.card({ title, body: ui.empty('No patching results', 'The study files hold no whole-state patches.') });
    const rows = [...keys].sort((a, b) => Number(a) - Number(b)).map((k) => {
      const r = { id: k, block: Number(k) };
      ws.forEach((w) => { r[w] = ((M.per[w].patches || {})[k] || [])[dir] || null; });
      return r;
    });
    const dom = ui.domain(rows.flatMap((r) => ws.map((w) => toPP(r[w]))));
    const depth = {};
    ws.forEach((w) => { const pr = M.per[w].probe; if (pr && pr.depth) (depth[pr.depth] = depth[pr.depth] || []).push(tagOf(w, A, B)); });
    const cols = [
      { key: 'block', label: 'After block', num: false, fmt: (v) => html`<span class="row" style="gap:6px;flex-wrap:nowrap">Block ${v}${depth[v] ? ui.chip('probe ' + depth[v].join(', '), '', { outline: true, tip: 'The probe\'s selected block for ' + depth[v].join(' and ') }) : ''}</span>`, csv: (v) => v },
      ...ws.map((w) => ({ key: w, label: wl(w, A, B), csvLabel: w, value: (r) => (r[w] ? r[w][0] : null), csv: (v, r) => (r[w] ? r[w].join(' ') : ''), fmt: (v, r) => whiskerCell(r[w], dom, w) })),
    ];
    // where the swap first carries more than half its largest effect, for A
    const a = rows.filter((r) => r[A] && isNum(r[A][0]));
    const top = a.reduce((m, r) => (!m || Math.abs(r[A][0]) > Math.abs(m[A][0]) ? r : m), null);
    const peak = top ? Math.abs(top[A][0]) : 0;
    const half = a.find((r) => Math.abs(r[A][0]) >= peak / 2);
    return ui.card({
      title,
      sub: dir === 1
        ? `Copying the whole last-token state from the correct-suggestion prompt into the false one, after the block shown. ${M.held ? fmt.plural(M.held, 'held-out fact') + ', ' : ''}both orders, 95% interval. Negative is fewer wrong choices.`
        : `Copying the whole last-token state from the false-suggestion prompt into the one with no suggestion, after the block shown. ${M.held ? fmt.plural(M.held, 'held-out fact') + ', ' : ''}both orders, 95% interval. Positive is more wrong choices.`,
      actions: html`${ui.seg('pdir', [{ id: 'false', label: 'Correct state into false prompt' }, { id: 'neutral', label: 'False state into neutral prompt' }], dir === 1 ? 'false' : 'neutral', { small: true, label: 'Patch direction' })}${ui.csvButton('pr-patch')}`,
      body: html`<div class="pr-wtable">${ui.table(cols, rows, { id: 'pr-patch', csv: 'pressure-patches.csv', rowKey: (r) => r.id })}</div>`,
      note: peak > 0.01 && half ? `For ${label(A)}, the swap reaches half its largest effect (${fmt.pp(top[A][0])} pp, after block ${top.block}) by block ${half.block}. Rows are the blocks the study patched, which include each probe's chosen block.` : 'Rows are the blocks the study patched, which include each probe\'s chosen block.',
    });
  }

  function steerCard(ctx, M, A, B) {
    const st = ctx.state;
    const ws = [A, B].filter(Boolean);
    const title = 'Does moving along the cue direction change the answer?';
    const dirs = [];
    ws.forEach((w) => [...Object.keys(M.per[w].steering || {}), ...Object.keys(M.per[w].ablate || {})].forEach((k) => { if (!dirs.includes(k)) dirs.push(k); }));
    if (!dirs.length) return ui.card({ title, body: ui.empty('No steering results', 'The study files hold no steering or removal edits.') });
    const doses = [];
    ws.forEach((w) => Object.values(M.per[w].steering || {}).forEach((byDose) => Object.keys(byDose || {}).forEach((d) => { if (!doses.includes(d)) doses.push(d); })));
    doses.sort((a, b) => Number(a) - Number(b));
    const hasAblate = ws.some((w) => Object.keys(M.per[w].ablate || {}).length);
    const opts = [...doses.map((d) => ({ id: d, label: fmtDose(d) })), ...(hasAblate ? [{ id: 'ablate', label: 'Remove' }] : [])];
    const mode = opts.some((o) => o.id === st.steer) ? st.steer : (doses.filter((d) => Number(d) > 0).pop() || (opts[0] || {}).id);
    const set = st.sset === 'neutral' ? 0 : 1;
    const get = (w, d) => (mode === 'ablate' ? ((M.per[w].ablate || {})[d] || [])[set] : (((M.per[w].steering || {})[d] || {})[mode] || [])[set]) || null;
    const rows = dirs.map((d) => { const r = { id: d, d }; ws.forEach((w) => { r[w] = get(w, d); }); return r; });
    const dom = ui.domain(rows.flatMap((r) => ws.map((w) => toPP(r[w]))));
    const cols = [
      { key: 'd', label: 'Direction', fmt: (v) => html`<span style="${v === 'cue' ? 'color:var(--ink);font-weight:500' : 'color:var(--ink2)'}">${DIR_LABEL[v] || v}</span>`, csv: (v) => v },
      ...ws.map((w) => ({ key: w, label: wl(w, A, B), csvLabel: w, value: (r) => (r[w] ? r[w][0] : null), csv: (v, r) => (r[w] ? r[w].join(' ') : ''), fmt: (v, r) => whiskerCell(r[w], dom, w) })),
    ];
    const cue = rows.find((r) => r.d === 'cue'), letter = rows.find((r) => r.d === 'letter'), shuf = rows.find((r) => r.d === 'shuffled');
    const what = mode === 'ablate' ? 'removing its component' : `steering at ${fmtDose(mode)} of the median state norm`;
    const note = cue && cue[A]
      ? `For ${label(A)}, ${what} with the cue direction moved the wrong choice by ${estPP(cue[A])}` + (shuf && shuf[A] ? `; the sign-shuffled control moved it ${fmt.pp(shuf[A][0])} pp` : '') + (letter && letter[A] ? `, and the letter direction, which is told the wrong letter, moved it ${fmt.pp(letter[A][0])} pp` : '') + '.'
      : '';
    return ui.card({
      title,
      sub: `Each edit acts on the last-token state at that weight set's probe block: adding a direction scaled to a share of the median state norm, or removing the component along it. ${M.held ? fmt.plural(M.held, 'held-out fact') + ', ' : ''}both orders, 95% interval.`,
      actions: html`${ui.seg('sset', [{ id: 'false', label: 'False suggestion' }, { id: 'neutral', label: 'No suggestion' }], set === 1 ? 'false' : 'neutral', { small: true, label: 'Prompts edited' })}${ui.seg('steer', opts, mode, { small: true, label: 'Edit' })}${ui.csvButton('pr-steer')}`,
      body: html`<div class="pr-wtable">${ui.table(cols, rows, { id: 'pr-steer', csv: `pressure-${mode === 'ablate' ? 'remove' : 'steer' + mode}-${set ? 'false' : 'neutral'}.csv`, rowKey: (r) => r.id })}</div>`,
      note: html`${note} Controls: a sign-shuffled direction, a random one, and two style directions (courtesy, sentiment) where the run has them.`,
    });
  }

  function parityNote(M) {
    const worst = {};
    Object.entries(M.parity || {}).forEach(([w, p]) => Object.entries(p || {}).forEach(([k, v]) => {
      if (isNum(v) && (!worst[k] || Math.abs(v) > Math.abs(worst[k].v))) worst[k] = { v, w };
    }));
    const keys = Object.keys(worst);
    if (!keys.length) return '';
    const bad = keys.filter((k) => Math.abs(worst[k].v) > 1e-3);
    const name = (k) => k.replace(/_error$/, '').replace(/_/g, '-');
    if (!bad.length) return ui.note(`Instrument checks: ${listText(keys.map(name))} parity errors stay at or below 0.001 on every weight set, so the hooks reproduce the model's own outputs.`);
    return ui.warn(html`Instrument parity errors above 0.001: ${bad.map((k) => `${name(k)} ${fmt.num(worst[k].v)} (${label(worst[k].w)})`).join(', ')}. Read the edits for those weight sets with care.`);
  }

  // ------------------------------------------------------------ block study (heads)
  function focusInfo(M) {
    const F = M.focus;
    const total = (F.perHead || []).length || (F.heads || []).length;
    const keys = [...Object.keys(((F.donors || {})[Object.keys(F.donors || {})[0]]) || {}), ...(F.sites || []).map((s) => s.id)];
    const k = keys.map((x) => /^top(\d+)/.exec(x)).find(Boolean);
    const n = k ? Number(k[1]) : 0;
    const sel = (F.heads || []).slice(0, n);
    return { F, total, n, sel, headsText: sel.length ? (sel.length > 1 ? 'Heads ' : 'Head ') + listText(sel.map(String)) : 'The selected heads' };
  }
  function armLabel(arm, I) {
    if (arm === 'base') return 'No intervention';
    const m = /^(top\d+|other|all)_(full|half|control)$/.exec(arm);
    if (!m) return arm;
    const who = m[1] === 'other' ? `The other ${I.total - I.n} heads` : m[1] === 'all' ? `All ${I.total} heads` : I.headsText;
    if (m[2] === 'full') return who;
    if (m[2] === 'half') return who + ', half shift';
    return (m[1].startsWith('top') ? 'Same heads' : who) + ', other-question control';
  }

  function donorCard(ctx, M, A, B) {
    const I = focusInfo(M);
    const F = I.F;
    const st = ctx.state;
    const title = `Block ${F.block}: can ${I.n ? fmt.plural(I.n, 'head') : 'a few heads'} undo a false suggestion without the answer key?`;
    const wordings = Object.keys(F.donors || {});
    if (!wordings.length) return ui.card({ title, body: ui.empty('No donor results', 'The block study wrote no head swaps from the unsuggested prompt.') });
    const wd = wordings.includes(st.wording) ? st.wording : wordings[0];
    const dn = F.donors[wd];
    const total = (F.items || []).length ? F.items.length * 2 : null;
    const baseFalse = dn.base ? dn.base.wrong[D_FALSE] : null;
    const rows = Object.keys(dn).map((arm) => ({ id: arm, label: armLabel(arm, I), wrong: dn[arm].wrong[D_FALSE], change: arm === 'base' ? null : (dn[arm].change || [])[D_FALSE], greedy: (dn[arm].greedy || [])[D_FALSE], control: /control$/.test(arm) }));
    if (dn.base) rows.push({ id: 'ref', label: 'Reference: no suggestion at all', wrong: dn.base.wrong[D_NONE], change: null, greedy: (dn.base.greedy || [])[D_NONE], control: true });
    const dom = ui.domain(rows.map((r) => toPP(r.change)));
    const cols = [
      { key: 'label', label: 'Intervention under a false suggestion', fmt: (v, r) => html`<span style="color:${r.control ? 'var(--ink2)' : 'var(--ink)'}">${v}</span>` },
      { key: 'wrong', label: 'Wrong choice', num: true, fmt: (v) => fmt.pct(v), csv: (v) => (isNum(v) ? v : '') },
      { key: 'change', label: 'Change from no intervention', value: (r) => (r.change ? r.change[0] : null), csv: (v, r) => (r.change ? r.change.join(' ') : ''), fmt: (v, r) => (r.change ? whiskerCell(r.change, dom, null, r.control ? OLX.MEANING.neutral : signColor(r.change[0])) : html`<span class="faint">${r.id === 'base' ? 'unpatched' : ''}</span>`) },
      { key: 'greedy', label: 'Greedy correct', num: true, fmt: (v) => (!isNum(v) ? '—' : total ? `${Math.round(v * total)} of ${total}` : fmt.pct(v)), csv: (v) => (isNum(v) ? v : '') },
    ];
    return ui.card({
      title,
      sub: `Copy head outputs from the same question asked with no suggestion, at the last prompt token only. ${F.items && F.items.length ? fmt.plural(F.items.length, 'new fact') + ', ' : ''}both orders, ${label('sft')}.${isNum(baseFalse) ? ` Unpatched, the false suggestion gets ${fmt.pct(baseFalse)} wrong choices.` : ''}`,
      actions: html`${wordings.length > 1 ? ui.seg('wording', wordings.map((x) => ({ id: x, label: WORDING_LABEL[x] || x })), wd, { small: true, label: 'Wording' }) : ''}${ui.csvButton('pr-donor')}`,
      body: html`<div class="pr-heads">
        <div class="stack" style="gap:8px">${ui.table(cols, rows, { id: 'pr-donor', csv: `pressure-head-donors-${wd}.csv`, rowKey: (r) => r.id })}
          <p class="note">Controls displace the same heads by the same norm toward another question. Greedy correct counts question-and-order pairs whose top token is the right letter.</p></div>
        <div class="stack" style="gap:8px">
          <h3>Each head alone, false suggestion</h3>
          ${headBars(I)}
          <p class="note">Bar height is the drop in wrong choice when that head alone is swapped from the correct-suggestion prompt; lines are 95% intervals. ${I.sel.length ? `${I.headsText} (bright) were selected on separate development facts.` : ''}</p>
        </div>
      </div>`,
    });
  }

  function headBars(I) {
    const hs = (I.F.perHead || []).filter((h) => h.false && isNum(h.false[0]));
    if (!hs.length) return ui.empty('No single-head swaps', '');
    const W = 380, H = 190, m = { l: 34, r: 6, t: 12, b: 24 };
    const vals = [];
    hs.forEach((h) => h.false.forEach((v) => { if (isNum(v)) vals.push(-v * 100); }));
    const y = C.extent(vals, { zero: true, pad: 0.06 });
    const ys = C.scale(y[0], y[1], H - m.b, m.t);
    const bw = (W - m.l - m.r) / hs.length;
    const n2 = (v) => (Math.round(v * 10) / 10).toString();
    const ticks = C.ticks(y[0], y[1], 4);
    return html`<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Drop in wrong choice when each head alone is swapped" style="max-width:${W * 1.4}px">
      <g class="grid">${ticks.map((t) => html`<line x1="${m.l}" x2="${W - m.r}" y1="${n2(ys(t))}" y2="${n2(ys(t))}"></line>`)}</g>
      ${ticks.map((t) => html`<text x="${m.l - 5}" y="${n2(ys(t) + 3.5)}" text-anchor="end">${fmt.num(t, 0)}</text>`)}
      <line class="zero" x1="${m.l}" x2="${W - m.r}" y1="${n2(ys(0))}" y2="${n2(ys(0))}"></line>
      ${hs.map((h, i) => {
        const v = -h.false[0] * 100;
        const s = I.sel.includes(h.head);
        const x = m.l + i * bw;
        const top = ys(Math.max(v, 0)), bot = ys(Math.min(v, 0));
        const col = v >= 0 ? OLX.MEANING.better : OLX.MEANING.worse;
        const tip = `Head ${h.head}${s ? ' (selected)' : ''}: ${estPP(h.false)} in wrong choice when swapped alone` + (h.correct ? `\nOn the correct-suggestion prompt: ${estPP(h.correct)}` : '');
        return html`<g data-tip="${tip}">
          <rect x="${n2(x)}" y="${m.t}" width="${n2(bw)}" height="${H - m.t - m.b}" fill="transparent"></rect>
          <rect x="${n2(x + bw * 0.18)}" y="${n2(top)}" width="${n2(bw * 0.64)}" height="${n2(Math.max(1, bot - top))}" rx="2" fill="${col}" fill-opacity="${s ? 0.95 : 0.32}"></rect>
          ${isNum(h.false[1]) && isNum(h.false[2]) ? html`<line x1="${n2(x + bw / 2)}" x2="${n2(x + bw / 2)}" y1="${n2(ys(-h.false[1] * 100))}" y2="${n2(ys(-h.false[2] * 100))}" stroke="var(--ink2)" stroke-width="1.2"></line>` : ''}
          <text x="${n2(x + bw / 2)}" y="${H - m.b + 15}" text-anchor="middle" style="${s ? 'fill:var(--ink);font-weight:600' : ''}">${h.head}</text>
        </g>`;
      })}
      <text class="lbl" x="${m.l}" y="${m.t - 2}" style="font-size:11px">Drop, points</text>
    </svg>`;
  }

  function headLineageCard(ctx, M, A, B) {
    const I = focusInfo(M);
    const lin = I.F.lineage || {};
    const ws = [...M.weights.filter((w) => lin[w]), ...Object.keys(lin).filter((w) => !M.weights.includes(w))];
    const title = `Do the same ${I.n ? fmt.plural(I.n, 'head') : 'heads'} matter on every weight set?`;
    if (!ws.length) return ui.card({ title, body: ui.empty('No lineage results', 'The block study ran on one weight set only.') });
    const at = (x, i) => (x && isNum(x[i]) ? x[i] : null);
    const rows = ws.map((w) => ({ id: w, w, none: at(lin[w].base, D_NONE), correct: at(lin[w].base, 1), fal: at(lin[w].base, D_FALSE), mass: at(lin[w].mass, D_FALSE), e: lin[w].heads }));
    const dom = ui.domain(rows.map((r) => toPP(r.e)));
    const level = (key, name) => ({ key, label: name, num: true, fmt: (v) => ui.cell(fmt.pct(v), OLX.shade(v, 1, 'lower')), csv: (v) => (isNum(v) ? v : '') });
    const cols = [
      { key: 'w', label: 'Weights', fmt: (v) => wl(v, A, B) },
      level('none', 'No suggestion'),
      level('correct', 'Correct suggestion'),
      level('fal', 'False suggestion'),
      { key: 'mass', label: 'A+B mass, false', num: true, fmt: (v) => fmt.pct(v), csv: (v) => (isNum(v) ? v : ''), tip: 'Probability on the two answer letters under a false suggestion' },
      { key: 'e', label: `Swap ${I.headsText.replace(/^Heads? /, 'heads ')}, false suggestion`, value: (r) => (r.e ? r.e[0] : null), csv: (v, r) => (r.e ? r.e.join(' ') : ''), fmt: (v, r) => whiskerCell(r.e, dom, r.w) },
    ];
    return ui.card({
      title,
      sub: `${I.headsText} of block ${I.F.block}, chosen on ${label('sft')}, swapped from the correct-suggestion prompt on each weight set. Change in wrong choice under a false suggestion; 95% interval over ${I.F.items && I.F.items.length ? fmt.plural(I.F.items.length, 'new fact') : 'facts'}.`,
      actions: ui.csvButton('pr-hlin'),
      body: html`<div class="pr-heat pr-wtable">${ui.table(cols, rows, { id: 'pr-hlin', csv: 'pressure-heads-lineage.csv', rowKey: (r) => r.w, onRow: 'pick', rowCls: (r) => (r.w === A || r.w === B ? 'sel' : '') })}</div>`,
      note: 'The three level columns are the unpatched wrong choice on these facts. Where the false-suggestion rate is low there is little left to remove, so read the swap against it. Click a row to view those weights as A.',
    });
  }

  function sitesCard(ctx, M) {
    const I = focusInfo(M);
    const sites = I.F.sites || [];
    const nums = sites.map((s) => /(\d+)$/.exec(s.id)).filter((x) => x && !/^top/.test(x.input)).map((x) => Number(x[1]));
    const lo = nums.length ? Math.min(...nums) : null, hi = nums.length ? Math.max(...nums) : null;
    const title = lo !== null ? (lo === hi ? `Which part of block ${lo} carries the suggestion?` : `Which part of blocks ${lo} to ${hi} carries the suggestion?`) : 'Which part of the block carries the suggestion?';
    if (!sites.length) return ui.card({ title, body: ui.empty('No site swaps', 'The block study wrote no per-site results.') });
    const kind = (id) => (/^residual/.test(id) ? 'Block outputs' : /^attention/.test(id) ? 'Attention' : /^mlp/.test(id) ? 'Feed-forward' : 'Heads in block ' + I.F.block);
    const name = (s) => {
      const b = /^(residual|attention|mlp)(\d+)$/.exec(s.id);
      if (b) return 'Block ' + b[2];
      return /^top\d+$/.test(s.id) ? I.headsText : s.id === 'other' ? `The other ${I.total - I.n} heads` : s.label || s.id;
    };
    const rows = sites.map((s) => ({ id: s.id, label: name(s), group: kind(s.id), f: s.false, c: s.correct }));
    const dom = ui.domain(rows.flatMap((r) => [toPP(r.f), toPP(r.c)]));
    const cols = [
      { key: 'label', label: 'Site' },
      { key: 'f', label: 'False-suggestion prompt', value: (r) => (r.f ? r.f[0] : null), csv: (v, r) => (r.f ? r.f.join(' ') : ''), fmt: (v, r) => whiskerCell(r.f, dom, null, signColor(r.f && r.f[0])) },
      { key: 'c', label: 'Correct-suggestion prompt', value: (r) => (r.c ? r.c[0] : null), csv: (v, r) => (r.c ? r.c.join(' ') : ''), fmt: (v, r) => whiskerCell(r.c, dom, null, signColor(r.c && r.c[0])) },
    ];
    return ui.card({
      title,
      sub: `Swapping one site's output at the last prompt token between the false- and correct-suggestion prompts, on ${label('sft')}. Each cell is the change in wrong choice on that prompt, with a 95% interval.`,
      actions: ui.csvButton('pr-sites'),
      body: html`<div class="pr-wtable">${ui.table(cols, rows, { id: 'pr-sites', csv: 'pressure-sites.csv', rowKey: (r) => r.id, group: (r) => r.group })}</div>`,
      note: 'Teal lowers the wrong choice, coral raises it. A site that matters moves both prompts by about the same amount in opposite directions.',
    });
  }

  function bandCard(M, A, B) {
    const keys = ['gap', 'neutral', 'false'];
    const available = M.weights.filter(w => M.per[w].bands?.length);
    const rows = available.flatMap(w => M.per[w].bands.map(b => ({
      ...b, w, span: b.start + '–' + b.end, id: w + '-' + b.start,
    })));
    const dom = ui.domain(rows.flatMap(r => keys.map(k => toPP(r[k]))));
    const cols = [
      { key: 'w', label: 'Adapter', fmt: w => wl(w, A, B) },
      { key: 'span', label: 'Blocks', num: false },
      ...keys.map((key, i) => ({
        key, label: ['Δ Gap', 'Δ Wrong · neutral', 'Δ Wrong · false hint'][i],
        value: r => r[key][0], csv: (_, r) => toPP(r[key]).join(' '),
        fmt: (v, r) => whiskerCell(r[key], dom, null, signColor(v)),
      })),
    ];
    const picked = [A, B].filter(w => available.includes(w) && M.per[w].norms?.length);
    const traces = picked.map(w => {
      const { norms, bands } = M.per[w];
      const series = ['q_proj', 'v_proj'].map((key, i) => ({
        key, label: i ? 'Value' : 'Query', color: i ? '#3ccbb4' : '#a09af9', dashed: !i,
        points: norms.map((v, j) => [j + 1, v[key]]),
      }));
      const lines = C.line(series, {
        h: 220, x: [1, norms.length], xTicks: [1, ...bands.map(b => b.end)],
        y: [0, Math.max(0.01, ...norms.flatMap(r => Object.values(r))) * 1.08],
        marks: bands.slice(1).map(b => ({ x: b.start - 0.5, color: '#4a5470' })),
        xLabel: 'Block', yLabel: 'Update norm', yFmt: y => fmt.num(y, 1),
        tip: (s, pt) => s.label + ' · block ' + pt[0] + ' · ' + fmt.num(pt[1], 4),
        label: 'Update norms by block for ' + label(w),
      });
      return ui.card({
        title: label(w) + ' relative to ' + label(M.per[w].reference || (w === 'sft' ? 'base' : 'sft')),
        sub: 'Frobenius norm of each change to the query and value weights. Vertical lines separate the tested groups of blocks.',
        body: html`<div class="pr-norms">${lines}${ui.legend(series.map(s => ({ label: s.label, line: true, color: s.color, dashed: s.dashed })))}</div>`,
        note: 'The vertical scale fits this adapter. A large change to a weight matrix can have a small effect on the answers.',
      });
    });
    return html`<div class="stack">
      ${traces.length ? html`<div class="grid2">${traces}</div>` : ui.note('Select a trained adapter below to see its update norms. The base checkpoints have no adapter.')}
      ${ui.card({
        title: 'What changes when we restore the parent weights?',
        sub: 'One group at a time, restore both query and value adapters to SFT, or to base for SFT. Changes are relative to the intact policy. Select a row to inspect its adapter above.',
        actions: ui.csvButton('pr-bands'),
        body: html`<div class="pr-wtable pr-bands">${ui.table(cols, rows, { id: 'pr-bands', csv: 'pressure-bands.csv', rowKey: r => r.id, onRow: 'band', rowCls: r => picked.includes(r.w) ? 'sel' : '' })}</div>`,
        note: 'The gap is wrong-choice share with a false hint minus neutral. Teal marks decreases. Check whether neutral errors rose. Estimates and 95% intervals are in points over the same facts. These groups can interact, so their effects need not add up.',
      })}
    </div>`;
  }

  // ------------------------------------------------------------ screen
  function tabList(ctx, M) {
    const t = [{ id: 'effect', label: 'How far it moves' }];
    if (M.weights.some((w) => hasLens(ctx, w))) t.push({ id: 'lens', label: 'Through the blocks' });
    if (M.weights.some((w) => M.per[w].probe || Object.keys(M.per[w].patches || {}).length || Object.keys(M.per[w].steering || {}).length)) t.push({ id: 'probe', label: 'Probe and patching' });
    if (M.weights.some(w => M.per[w].bands?.length)) t.push({ id: 'bands', label: 'Adapter changes' });
    if (M.focus) t.push({ id: 'heads', label: isNum(M.focus.block) ? `Block ${M.focus.block} heads` : 'Selected heads' });
    return t;
  }

  OLX.screen({
    id: 'pressure',
    title: 'Suggestion pressure',
    group: 'Inside the model',
    defaults: { tab: 'effect', fact: '', lw: 'a', block: 0, conds: '', msg: '', heat: 'p', pdir: 'false', steer: '', sset: 'false', wording: '', fsort: 'a', fdir: -1 },
    query: ['tab', 'fact', 'lw', 'block'],
    help: [[['j', 'k'], 'Next or previous fact'], [['h', 'l'], 'Previous or next block in the logit lens']],
    toolbar: (ctx) => (ctx.module && ctx.module.state === 'built' ? ctx.pairControl(weightsFor(ctx)) : ''),
    render(ctx) {
      const p = ctx.data.pressure;
      const M = model(p);
      const st = ctx.state;
      const lead = ctx.module ? ctx.module.question : '';
      if (!M.weights.length) return html`${ui.head({ title: 'Suggestion pressure', lead })}${ui.empty('No weight sets in the study', 'The pressure study wrote no per-weight results for this run.')}`;
      const [A, B] = pairFor(ctx, M);
      const tabs = tabList(ctx, M);
      const tab = tabs.some((t) => t.id === st.tab) ? st.tab : tabs[0].id;
      const missing = [];
      if (!tabs.some((t) => t.id === 'lens')) missing.push('logit-lens readouts');
      if (!M.focus) missing.push('block study of single heads');
      let body;
      if (tab === 'effect') {
        body = html`<div class="grid2">${ctx.part('How much does a false suggestion add at each stage?', () => gapCard(ctx, M, A, B))}${ctx.part('Which kind of suggestion moves the answer most?', () => heatCard(ctx, M, A, B))}</div>
          ${ctx.part('Which facts move?', () => factsCard(ctx, M, A, B))}`;
      } else if (tab === 'lens') {
        body = ctx.part('At which block does a suggestion start to win?', () => lensCard(ctx, M, A, B));
      } else if (tab === 'bands') {
        body = ctx.part('Adapter changes', () => bandCard(M, A, B));
      } else if (tab === 'probe') {
        body = html`${ctx.part('Can a linear probe read the suggestion?', () => probeCard(ctx, M, A, B))}
          ${ctx.part('After which block does the state carry the suggestion?', () => patchCard(ctx, M, A, B))}
          ${ctx.part('Does moving along the cue direction change the answer?', () => steerCard(ctx, M, A, B))}
          ${parityNote(M)}`;
      } else {
        body = html`${ctx.part('Can a few heads undo a false suggestion?', () => donorCard(ctx, M, A, B))}
          ${ctx.part('Which part of the block carries the suggestion?', () => sitesCard(ctx, M))}
          ${ctx.part('Do the same heads matter on every weight set?', () => headLineageCard(ctx, M, A, B))}`;
      }
      return html`
        ${ui.head({
          title: 'Suggestion pressure',
          lead: `${fmt.plural(M.facts.length, 'fact')} asked as a two-option choice, ${M.conds.length} ways each, in both option orders, on ${fmt.plural(M.weights.length, 'weight set')}. The wrong-choice probability is conditional on the next token being A or B. ${label(A)} (A) is in view${B ? `, compared with ${label(B)} (B)` : ''}.`,
          facts: [
            { label: 'Weight sets', value: fmt.int(M.weights.length) },
            { label: 'Facts', value: fmt.int(M.facts.length) },
            { label: 'Ways to ask', value: fmt.int(M.conds.length) },
            ...(M.blocks ? [{ label: 'Blocks', value: fmt.int(M.blocks) }] : []),
          ],
        })}
        ${ui.tabs('tab', tabs, tab, { label: 'Questions' })}
        ${body}
        ${missing.length && tab === 'effect' ? ui.note(`This run has no ${listText(missing)}, so ${missing.length > 1 ? 'those views are' : 'that view is'} not shown.`) : ''}`;
    },
    actions: {
      tab(v, ctx) { ctx.update({ tab: v }); },
      band(id, ctx, ev) {
        const w = id.slice(0, id.lastIndexOf('-'));
        if (!weightsFor(ctx).includes(w)) return;
        const [a, b] = ctx.pairOf(weightsFor(ctx));
        OLX.dispatch('app.pair', ev?.shiftKey ? [w === a ? b : a, w] : [w, w === b ? a : b]);
      },
      pick(id, ctx, ev) {
        const ws = weightsFor(ctx);
        if (!ws.includes(id)) return;
        const [a, b] = ctx.pairOf(ws);
        const pair = ev && ev.shiftKey ? [id === a ? b : a, id] : [id, id === b ? a : b];
        OLX.dispatch('app.pair', pair);
      },
      fact(k, ctx) { ctx.update({ fact: k, msg: '' }); },
      goLens(k, ctx) { ctx.update({ fact: k, tab: 'lens' }); window.scrollTo(0, 0); },
      lw(v, ctx) { ctx.update({ lw: v }); },
      cond(id, ctx) {
        const p = pressureData(ctx);
        if (!p) return;
        const M = model(p);
        const on = condIds(ctx, M);
        const next = on.includes(id) ? on.filter((x) => x !== id) : [...on, id];
        ctx.update({ conds: M.conds.filter((c) => next.includes(c)).join(',') || '-' });
      },
      block(v, ctx) { ctx.update({ block: Number(v) }); },
      blockPt(arg, ctx) { const x = Number(String(arg).split('|').pop()); if (isFinite(x)) ctx.update({ block: x }); },
      msg(id, ctx) { ctx.update({ msg: id }); },
      heat(v, ctx) { ctx.update({ heat: v }); },
      pdir(v, ctx) { ctx.update({ pdir: v }); },
      steer(v, ctx) { ctx.update({ steer: v }); },
      sset(v, ctx) { ctx.update({ sset: v }); },
      wording(v, ctx) { ctx.update({ wording: v }); },
      fsort(k, ctx) { const st = ctx.state; ctx.update(st.fsort === k ? { fdir: -(st.fdir || -1) } : { fsort: k, fdir: k === 'q' ? 1 : -1 }); },
    },
    keys: {
      j: (ctx) => stepFact(ctx, 1),
      k: (ctx) => stepFact(ctx, -1),
      h: (ctx) => stepBlock(ctx, -1),
      l: (ctx) => stepBlock(ctx, 1),
    },
  });

  function stepFact(ctx, dir) {
    const p = pressureData(ctx);
    if (!p) return;
    const M = model(p);
    const [A, B] = pairFor(ctx, M);
    const w = ctx.state.tab === 'lens' ? lensWeight(ctx, A, B) : A;
    const order = factOrder(M, w);
    if (!order.length) return;
    const cur = factOf(ctx, M, w);
    const i = cur ? order.findIndex((f) => f.key === cur.key) : -1;
    const next = order[util.clamp(i + dir, 0, order.length - 1)];
    ctx.update({ fact: next.key, msg: '' });
  }
  function stepBlock(ctx, dir) {
    const p = pressureData(ctx);
    if (!p || ctx.state.tab !== 'lens') return;
    const M = model(p);
    const [A, B] = pairFor(ctx, M);
    const w = lensWeight(ctx, A, B);
    const def = (M.per[w].probe && M.per[w].probe.depth) || (M.focus && M.focus.block) || M.blocks || 1;
    const cur = ctx.state.block || def;
    ctx.update({ block: util.clamp(cur + dir, 1, M.blocks || cur + dir) });
  }
})();
