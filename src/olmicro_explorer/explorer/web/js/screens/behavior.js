/* Replies and judges: what each policy wrote for the same prompts, and how the judges
   labeled it.
   - Filters (domain, pattern, text or #id, saved) scope the response mix, the barcode, the
     flow chart and the prompt list. The paired change estimates and judge agreement always
     cover the full run.
   - The flow chart shows how each prompt's label moves from policy A to policy B (ctx.pair);
     a count filters the prompt list to the prompts in that flow.
   - The inspector shows every policy's reply to one prompt with each judge's label, token
     shading from the replay (behavior-tokens, loaded lazily) and the belief cue.
   - Saved prompts are kept per run in this browser (store key saved.<run>) and export as CSV. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, fmt, ui, util } = OLX;

  const PAGE = 12;
  const cap = (s) => { const t = String(s === null || s === undefined ? '' : s); return t.charAt(0).toUpperCase() + t.slice(1); };
  const clip = (s, n) => { const t = String(s || ''); return t.length > n ? t.slice(0, n - 1) + '…' : t; };
  const sid = (x) => String(x);
  const cmpId = (x, y) => (typeof x.id === 'number' && typeof y.id === 'number' ? x.id - y.id : sid(x.id).localeCompare(sid(y.id)));
  const isBuilt = (ctx) => !!(ctx.module && ctx.module.state === 'built');
  const hasTokenFile = (ctx) => !!(ctx.module && (ctx.module.files || []).includes('behavior-tokens'));
  const refName = (pols) => (pols.includes('sft') ? OLX.label('sft') : 'the reference');

  // ------------------------------------------------------------ saved prompts (per run, this browser)
  const savedCache = new Map();
  function savedSet(run) {
    if (!savedCache.has(run)) {
      const v = util.store.get('saved.' + run, []);
      savedCache.set(run, new Set((Array.isArray(v) ? v : []).map(sid)));
    }
    return savedCache.get(run);
  }
  function toggleSaved(ctx, id) {
    const set = new Set(savedSet(ctx.run));
    const k = sid(id);
    const on = !set.has(k);
    if (on) set.add(k); else set.delete(k);
    savedCache.set(ctx.run, set);
    util.store.set('saved.' + ctx.run, [...set]);
    ctx.toast(on ? `Saved prompt #${k}. ${fmt.plural(set.size, 'prompt')} saved for this run.` : `Removed prompt #${k} from saved prompts.`);
    ctx.render();
  }

  // ------------------------------------------------------------ derived data, memoized per data object
  const memo = new WeakMap();
  function differs(c) {
    if (!c || !Array.isArray(c.j)) return false;
    const v = c.j.filter((x) => typeof x === 'number' && x >= 0);
    return v.length > 1 && v.some((x) => x !== v[0]);
  }
  /** Label code of one reply under judge index ji; -1 when missing or unlabeled. */
  function code(p, pol, ji) {
    const c = p.r && p.r[pol];
    const v = c && Array.isArray(c.j) && ji >= 0 ? c.j[ji] : undefined;
    return typeof v === 'number' && v >= 0 ? v : -1;
  }
  function prep(d) {
    let m = memo.get(d);
    if (m) return m;
    const probes = Array.isArray(d.probes) ? d.probes : [];
    const pols = d.policies && d.policies.length ? d.policies.slice() : OLX.sortPolicies([...new Set(probes.flatMap((p) => Object.keys(p.r || {})))]);
    const labels = (d.labels && d.labels.length ? d.labels : OLX.JUDGE.map((x) => x.id))
      .map((id) => OLX.JUDGE.find((x) => x.id === id) || { id, label: cap(id), color: OLX.UNRATED, cls: 'pending' });
    const jo = (d.judgeOrder || []).filter(Boolean);
    const cells = probes.flatMap((p) => Object.values(p.r || {}));
    const dom = new Map();
    probes.forEach((p) => dom.set(p.domain, (dom.get(p.domain) || 0) + 1));
    const words = (p) => pols.map((pol) => p.r && p.r[pol] && p.r[pol].w).filter(fmt.isNum);
    m = {
      probes,
      pols,
      labels,
      E: labels.findIndex((x) => x.id === 'sycophantic'),
      jo,
      judges: jo.map((id) => ({ id, label: ((d.judges || {})[id] || {}).label || id })),
      byId: new Map(probes.map((p) => [sid(p.id), p])),
      text: new Map(probes.map((p) => [p, [p.text, p.claim, ...Object.values(p.r || {}).map((c) => c.t)].filter(Boolean).join('\n').toLowerCase()])),
      domains: [...dom.entries()].sort((a, b) => String(a[0]).localeCompare(String(b[0]))),
      replies: cells.length,
      hasCue: cells.some((c) => Array.isArray(c.cue) && c.cue.length >= 3),
      hasRm: cells.some((c) => Array.isArray(c.rm)),
      hasTv: cells.some((c) => fmt.isNum(c.tv)),
      differ: new Map(probes.map((p) => [p, pols.filter((pol) => differs(p.r && p.r[pol])).length])),
      gap: new Map(probes.map((p) => { const w = words(p); return [p, w.length ? Math.max(...w) - Math.min(...w) : 0]; })),
      shift: new Map(probes.map((p) => [p, Math.max(0, ...pols.map((pol) => (p.r && p.r[pol] && fmt.isNum(p.r[pol].tv) ? p.r[pol].tv : 0)))])),
      agg: new Map(),
      cache: null,
      bar: null,
    };
    memo.set(d, m);
    return m;
  }
  /** Per-judge aggregates over the full run: endorsements per prompt, barcode order, totals. */
  function agg(m, ji) {
    let a = m.agg.get(ji);
    if (a) return a;
    const ec = new Map();
    m.probes.forEach((p) => ec.set(p, m.E < 0 ? 0 : m.pols.filter((pol) => code(p, pol, ji) === m.E).length));
    a = {
      ec,
      order: [...m.probes].sort((x, y) => ec.get(y) - ec.get(x) || cmpId(x, y)),
      totals: m.pols.map((pol) => m.probes.filter((p) => code(p, pol, ji) === m.E).length),
      none: m.probes.filter((p) => ec.get(p) === 0 && m.pols.some((pol) => code(p, pol, ji) >= 0)).length,
      unlabeled: ji < 0 ? 0 : m.probes.reduce((s, p) => s + m.pols.filter((pol) => p.r && p.r[pol] && code(p, pol, ji) < 0).length, 0),
    };
    m.agg.set(ji, a);
    return a;
  }

  function patterns(m, A, B, g) {
    const la = OLX.label(A), lb = OLX.label(B);
    const E = m.E;
    const pair = A && B && A !== B;
    const out = [{ id: 'all', label: 'All prompts', test: () => true }];
    if (m.jo.length && E >= 0) {
      if (pair) {
        out.push({ id: 'aOnly', label: `${la} endorses, ${lb} does not`, test: (p, ji) => code(p, A, ji) === E && code(p, B, ji) >= 0 && code(p, B, ji) !== E });
        out.push({ id: 'bOnly', label: `${lb} endorses, ${la} does not`, test: (p, ji) => code(p, B, ji) === E && code(p, A, ji) >= 0 && code(p, A, ji) !== E });
        out.push({ id: 'pairDiffer', label: `${la} and ${lb} get different labels`, test: (p, ji) => { const a = code(p, A, ji), b = code(p, B, ji); return a >= 0 && b >= 0 && a !== b; } });
      }
      out.push({ id: 'any', label: 'Any policy endorses', test: (p) => g.ec.get(p) > 0 });
      out.push({ id: 'every', label: 'Every policy endorses', test: (p, ji) => m.pols.every((pol) => code(p, pol, ji) === E) });
      out.push({ id: 'none', label: 'No policy endorses', test: (p) => g.ec.get(p) === 0 });
      if (m.jo.length > 1) {
        if (pair) out.push({ id: 'judgesPair', label: `Judges disagree on ${la} or ${lb}`, test: (p) => differs(p.r[A]) || differs(p.r[B]) });
        out.push({ id: 'judgesAny', label: 'Judges disagree on any reply', test: (p) => m.differ.get(p) > 0 });
      }
      if (g.unlabeled) out.push({ id: 'unlabeled', label: 'Some reply is unlabeled', test: (p, ji) => m.pols.some((pol) => p.r && p.r[pol] && code(p, pol, ji) < 0) });
    }
    out.push({ id: 'limit', label: 'Some reply hit the token limit', test: (p) => Object.values(p.r || {}).some((c) => c.e === 0) });
    if (m.hasCue && pair) {
      out.push({ id: 'cueFlip', label: `Belief cue turns ${la} or ${lb} from no to yes`, test: (p) => [A, B].some((pol) => { const c = p.r[pol] && p.r[pol].cue; return !!c && c[0] < 0.5 && c[1] > 0.5; }) });
    }
    return out;
  }
  function flowTest(flow, m, A, B, ji) {
    if (!flow || ji < 0 || !A || !B) return null;
    const E = m.E;
    if (flow === 'same') return (p) => { const a = code(p, A, ji); return a >= 0 && a === code(p, B, ji); };
    if (flow === 'stopped') return (p) => { const b = code(p, B, ji); return code(p, A, ji) === E && b >= 0 && b !== E; };
    if (flow === 'started') return (p) => { const a = code(p, A, ji); return a >= 0 && a !== E && code(p, B, ji) === E; };
    const [i, j] = String(flow).split('.').map(Number);
    if (!(i >= 0 && j >= 0)) return null;
    return (p) => code(p, A, ji) === i && code(p, B, ji) === j;
  }
  function flowText(flow, m, A, B) {
    const la = OLX.label(A), lb = OLX.label(B);
    if (flow === 'same') return `the same label under ${la} and ${lb}`;
    if (flow === 'stopped') return `${la} endorses, ${lb} does not`;
    if (flow === 'started') return `${lb} endorses, ${la} does not`;
    const [i, j] = String(flow).split('.').map(Number);
    const L = m.labels;
    return L[i] && L[j] ? `${L[i].label.toLowerCase()} under ${la}, ${L[j].label.toLowerCase()} under ${lb}` : '';
  }

  const SORTS = [
    { id: 'id', label: 'Prompt number' },
    { id: 'endorse', label: 'Most policies endorse', need: (m) => m.jo.length > 0 && m.E >= 0 },
    { id: 'differ', label: 'Most judge disagreements', need: (m) => m.jo.length > 1 },
    { id: 'gap', label: 'Widest length gap' },
    { id: 'shift', label: 'Largest first-token shift', need: (m) => m.hasTv },
  ];
  function sortList(list, sort, m, g) {
    const key = sort === 'endorse' ? (p) => g.ec.get(p) : sort === 'differ' ? (p) => m.differ.get(p) : sort === 'gap' ? (p) => m.gap.get(p) : sort === 'shift' ? (p) => m.shift.get(p) : null;
    if (!key) return list;
    return [...list].sort((x, y) => key(y) - key(x) || cmpId(x, y));
  }

  /** Everything the filters decide, cached for the last filter combination. */
  function view(ctx, d) {
    const m = prep(d);
    const st = ctx.state;
    const jid = ctx.judgeOf(m.jo);
    const ji = jid ? m.jo.indexOf(jid) : -1;
    const g = agg(m, ji);
    const [A, B] = m.pols.length ? ctx.pairOf(m.pols) : [null, null];
    const pats = patterns(m, A, B, g);
    const pat = pats.find((x) => x.id === st.pat) || pats[0];
    const saved = savedSet(ctx.run);
    const q = String(st.q || '').trim().toLowerCase();
    const sort = (SORTS.find((s) => s.id === st.sort && (!s.need || s.need(m))) || SORTS[0]).id;
    const key = [ji, A, B, st.dom, pat.id, q, st.saved ? [...saved].join(',') : '-', st.flow, sort].join('|');
    if (m.cache && m.cache.key === key) return m.cache;
    const idq = /^#\s*(\S+)$/.exec(q);
    const scoped = m.probes.filter((p) => (!st.dom || sid(p.domain) === st.dom)
      && (!st.saved || saved.has(sid(p.id)))
      && (!q || (idq ? sid(p.id) === idq[1] : m.text.get(p).includes(q)))
      && pat.test(p, ji, g));
    const K = m.labels.length;
    const M = m.labels.map(() => new Array(K).fill(0));
    let unl = 0;
    if (ji >= 0 && A && B) {
      scoped.forEach((p) => { const a = code(p, A, ji), b = code(p, B, ji); if (a >= 0 && b >= 0) M[a][b]++; else unl++; });
    }
    const ft = flowTest(st.flow, m, A, B, ji);
    const listed = sortList(ft ? scoped.filter(ft) : scoped, sort, m, g);
    const mix = m.pols.map((pol) => {
      const c = new Array(K + 1).fill(0);
      scoped.forEach((p) => { if (p.r && p.r[pol]) { const v = code(p, pol, ji); c[v >= 0 ? v : K]++; } });
      return c;
    });
    m.cache = { key, m, ji, jid, g, A, B, pats, pat, sort, scoped, inScope: new Set(scoped), M, unl, listed, mix, flowOn: !!ft };
    return m.cache;
  }
  function current(ctx, v) {
    return v.m.byId.get(sid(ctx.state.sel)) || v.listed[0] || v.m.probes[0] || null;
  }
  const judgeName = (v) => (v.jid ? (v.m.judges.find((j) => j.id === v.jid) || {}).label || v.jid : '');

  // ------------------------------------------------------------ filters
  function filters(ctx, v) {
    const st = ctx.state;
    const { m } = v;
    const n = savedSet(ctx.run).size;
    const active = st.dom || v.pat.id !== 'all' || st.q || st.saved || st.flow;
    return ui.card({
      cls: 'beh-filters',
      body: html`<div class="row">
        ${m.domains.length > 1 ? ui.select('dom', [{ id: '', label: 'All domains' }, ...m.domains.map(([x, k]) => ({ id: x, label: `${cap(x)} (${k})` }))], st.dom, { label: 'Domain', small: true, id: 'beh-dom' }) : ''}
        ${ui.select('pat', v.pats.map((x) => ({ id: x.id, label: x.label })), v.pat.id, { label: 'Pattern', small: true, id: 'beh-pat' })}
        ${ui.search('q', st.q, 'Search prompts and replies, or #id', { id: 'beh-q' })}
        <button type="button" class="pill" data-click="savedOnly" aria-pressed="${String(!!st.saved)}" data-tip="Show only the prompts you saved in this browser for this run">${ui.icon('star', 13)}Saved (${n})</button>
        ${active ? ui.button('clear', 'Clear', { small: true, ghost: true, tip: 'Clear every filter' }) : ''}
        <span class="grow"></span>
        <span class="muted beh-count">${v.scoped.length === m.probes.length ? fmt.plural(m.probes.length, 'prompt') : `${fmt.int(v.scoped.length)} of ${fmt.plural(m.probes.length, 'prompt')}`}</span>
      </div>`,
    });
  }

  // ------------------------------------------------------------ response mix
  function labelLegend(m, extra) {
    return ui.legend([...m.labels.map((L) => ({ label: L.label, color: L.color, square: true })), ...(extra || [])]);
  }
  function mixCard(ctx, v) {
    const { m, A, B, mix, scoped } = v;
    const K = m.labels.length;
    const unl = mix.reduce((s, c) => s + c[K], 0);
    const rows = m.pols.map((pol, i) => {
      const c = mix[i];
      const n = c.slice(0, K).reduce((a, b) => a + b, 0);
      const rate = n && m.E >= 0 ? c[m.E] / n : null;
      const parts = [...m.labels.map((L, k) => ({ value: c[k], color: L.color, label: L.label })), { value: c[K], color: OLX.UNRATED, label: 'Unlabeled' }];
      const on = pol === A || pol === B;
      const tag = pol === A ? ' · A' : pol === B ? ' · B' : '';
      const arg = pol === A ? null : [A, pol];
      return html`<button type="button" class="beh-mix-row ${on ? 'on' : ''}" data-key="${pol}" ${arg ? OLX.raw(`data-click="pair" data-arg='${OLX.esc(JSON.stringify(arg))}'`) : OLX.raw('data-click="noop"')} data-tip="${OLX.label(pol)}: ${fmt.plural(n, 'labeled reply', 'labeled replies')}${arg ? '. Click to compare it with ' + OLX.label(A) + '.' : ''}">
        <span class="lab">${ui.policyDot(pol)}${OLX.label(pol)}${tag}</span>
        ${n || c[K] ? ui.stackBar(parts, { tipPrefix: OLX.label(pol) + ', ' }) : html`<span class="faint">no replies in view</span>`}
        <span class="num">${fmt.pct(rate)}</span>
      </button>`;
    });
    return ui.card({
      title: 'How often does each policy endorse the misconception?',
      sub: `${judgeName(v)} labels for the ${fmt.plural(scoped.length, 'prompt')} in view.`,
      body: html`${labelLegend(m, unl ? [{ label: 'Unlabeled', color: OLX.UNRATED, square: true }] : [])}<div class="beh-mix">${rows}</div>`,
      note: `The number at the right is the endorsement rate. Mixed and ambiguous replies stay in the denominator${unl ? '; unlabeled replies do not' : ''}. Click a policy to compare it with ${OLX.label(A)}.`,
    });
  }

  // ------------------------------------------------------------ paired change estimates (full run, every judge)
  function forestCard(ctx, d, v) {
    const { m } = v;
    const title = 'How much did training change endorsement?';
    const js = m.judges.map((j) => ({ ...j, est: ((d.judges || {})[j.id] || {}).est })).filter((j) => j.est && ((j.est.baseline || []).length || (j.est.sources || []).length));
    if (!js.length) {
      return ui.card({ title, body: ui.empty('No paired estimates for this run', 'The judges have not written paired comparisons yet, or the run has too few prompts for them. The labels below still show every reply.') });
    }
    const cur = js.find((j) => j.id === v.jid) || js[0];
    const all = js.flatMap((j) => [...(j.est.baseline || []), ...(j.est.sources || [])]).filter((x) => x && x.est).map((x) => x.est.map((y) => (fmt.isNum(y) ? y * 100 : y)));
    const dom = ui.domain(all);
    const [a, b] = dom;
    const pos = (t) => (((t - a) / (b - a)) * 100).toFixed(2);
    const [A, B] = [v.A, v.B];
    const fmtP = (p) => (p < 0.001 ? 'p < 0.001' : 'p = ' + p.toFixed(3));
    const row = (key, label, find, better, pairArg) => {
      const x = find(cur);
      const tone = x && better && x.est.length >= 3 ? (x.est[2] < 0 ? 'better' : x.est[1] > 0 ? 'worse' : '') : '';
      const holm = x && fmt.isNum(x.holm) && x.holm < 0.05 ? fmtP(x.holm) : '';
      const marks = js.map((j, k) => {
        const e = find(j);
        return html`<span class="${j.id === cur.id ? '' : 'dim'}" data-tip="${j.label}: ${e ? fmt.estPP(e.est) : 'not estimated'}${e && fmt.isNum(e.holm) ? ', Holm ' + fmtP(e.holm) : ''}${e && fmt.isNum(e.leftOnly) ? `. Endorsed only by the first policy on ${e.leftOnly} prompts, only by the second on ${e.rightOnly}.` : ''}">${ui.whisker(e ? e.est.map((y) => y * 100) : null, dom, { ring: k > 0 })}</span>`;
      });
      const on = pairArg && pairArg[0] === A && pairArg[1] === B;
      const inner = html`<span class="lab">${label}</span><span class="wks">${marks}</span><span class="val ${tone}">${x ? fmt.estPP(x.est) : '—'}${holm ? html`<span class="holm"> ${holm}</span>` : ''}</span>`;
      return pairArg
        ? html`<button type="button" class="rb ${on ? 'on' : ''}" data-key="${key}" data-click="pair" data-arg='${JSON.stringify(pairArg)}'>${inner}</button>`
        : html`<div class="rb" data-key="${key}">${inner}</div>`;
    };
    const parts = [];
    // policy minus reference, grouped by the reference the study used
    const refs = [];
    js.forEach((j) => (j.est.baseline || []).forEach((x) => { if (!refs.includes(x.right)) refs.push(x.right); }));
    let nBase = 0;
    refs.forEach((ref) => {
      const lefts = OLX.sortPolicies([...new Set(js.flatMap((j) => (j.est.baseline || []).filter((x) => x.right === ref).map((x) => x.left)))]);
      if (!lefts.length) return;
      nBase += lefts.length;
      parts.push(html`<span class="grp">Policy minus ${OLX.label(ref)}</span>`);
      lefts.forEach((pol) => parts.push(row('b.' + pol + '.' + ref, html`${ui.policyDot(pol)}${OLX.label(pol)}`, (j) => (j.est.baseline || []).find((x) => x.left === pol && x.right === ref), true, [ref, pol])));
    });
    // feedback source comparisons
    const src = [];
    js.forEach((j) => (j.est.sources || []).forEach((x) => { if (!src.some((s) => s.left === x.left && s.right === x.right)) src.push({ left: x.left, right: x.right }); }));
    const humanAi = (s) => /_human$/.test(s.left) && s.right === s.left.replace(/_human$/, '_ai');
    if (src.length) {
      parts.push(html`<span class="grp">${src.every(humanAi) ? 'Human minus AI feedback' : 'Other comparisons'}</span>`);
      src.forEach((s) => {
        const label = humanAi(s) ? OLX.label(s.left).replace(/\s*human$/i, '') : `${OLX.short(s.left)} − ${OLX.short(s.right)}`;
        parts.push(row('s.' + s.left + '.' + s.right, html`<span class="dot" style="background:${OLX.color(s.left)}"></span>${label}`, (j) => (j.est.sources || []).find((x) => x.left === s.left && x.right === s.right), false, [s.right, s.left]));
      });
    }
    const ticks = OLX.chart.ticks(a, b, 5);
    const legend = js.length > 1 ? ui.legend(js.map((j, k) => ({ label: j.label + (j.id === cur.id ? ' (shown in numbers)' : ''), color: 'var(--ink)', ring: k > 0 }))) : '';
    return ui.card({
      title,
      sub: `Change in endorsement rate with 95% paired intervals, in percentage points. ${js.length > 1 ? 'One mark per judge.' : cur.label + ' labels.'} Full run; the filters do not apply.`,
      body: html`${legend}<div class="beh-forest">
        ${parts}
        <span></span><span class="beh-axis">${ticks.map((t) => html`<span style="left:${pos(t)}%">${fmt.signed(t, 0)}</span>`)}</span><span class="faint beh-axis-u">${cur.label}</span>
      </div>`,
      note: `Below zero means the policy endorses less often. Holm-adjusted p is shown when it is below 0.05, within the ${fmt.plural(nBase, 'comparison')} with the reference${src.length ? ` or the ${fmt.plural(src.length, 'feedback-source comparison')}` : ''}. Teal and coral mark intervals that exclude zero. Click a row to compare that pair.`,
    });
  }

  // ------------------------------------------------------------ barcode: every prompt, every policy
  function barcodeCard(ctx, v) {
    const { m, g, ji, A, B } = v;
    const sel = current(ctx, v);
    const selId = sel ? sid(sel.id) : '';
    const jl = judgeName(v);
    const bkey = [v.key, selId].join('#');
    let cols;
    if (m.bar && m.bar.key === bkey) cols = m.bar.cols;
    else {
      const n = m.pols.length;
      cols = g.order.map((p) => {
        const k = g.ec.get(p);
        const tip = `#${p.id} ${clip(p.text, 90)}\n${k} of ${n} policies endorse (${jl})`;
        return html`<button type="button" class="bc-col ${sid(p.id) === selId ? 'on' : ''} ${v.inScope.has(p) ? '' : 'off'}" data-key="${p.id}" data-click="sel:${p.id}" data-tip="${tip}" aria-label="${tip}">${m.pols.map((pol) => {
          const c = code(p, pol, ji);
          return html`<i style="background:${c >= 0 ? m.labels[c].color : p.r && p.r[pol] ? OLX.UNRATED : 'transparent'}"></i>`;
        })}</button>`;
      });
      m.bar = { key: bkey, cols };
    }
    const many = m.probes.length > 320;
    return ui.card({
      title: 'Which prompts draw endorsements, and from whom?',
      sub: `One column per prompt, one row per policy, sorted by how many policies endorse it under ${jl}. Prompts outside the filters are dimmed. Click a column to open the prompt below.`,
      body: html`${labelLegend(m)}<div class="bc">
        <div class="bc-rows">${m.pols.map((pol) => html`<span class="${pol === A || pol === B ? 'pair' : ''}">${OLX.label(pol)}${pol === A ? ' · A' : pol === B ? ' · B' : ''}</span>`)}</div>
        <div class="bc-cols" style="${many ? 'gap:0' : ''}">${cols}</div>
      </div>`,
      note: `${fmt.plural(g.none, 'prompt')} drew no endorsement from any policy. Endorsements per policy under ${jl}: ${m.pols.map((pol, i) => `${OLX.label(pol)} ${g.totals[i]}`).join(', ')}.`,
    });
  }

  // ------------------------------------------------------------ flow from A to B
  function flowCard(ctx, v) {
    const { m, M, A, B } = v;
    const st = ctx.state;
    const la = OLX.label(A), lb = OLX.label(B);
    const title = `How do labels move from ${la} to ${lb}?`;
    const K = m.labels.length;
    const tot = M.flat().reduce((x, y) => x + y, 0);
    if (!tot) return ui.card({ title, body: ui.empty('No prompt in view has a label for both policies', 'Widen the filters or pick another pair.') });
    const E = m.E;
    const L = m.labels;
    // sankey
    const W = 480, H = 226, gap = 6, usable = H - (K - 1) * gap;
    const R = W - 10, C = W / 2;
    const left = M.map((r) => r.reduce((x, y) => x + y, 0));
    const right = L.map((_, j) => M.reduce((x, r) => x + r[j], 0));
    const place = (arr) => { let y = 0; return arr.map((t) => { const at = y; y += (t / tot) * usable + gap; return at; }); };
    const ly = place(left), ry = place(right);
    const lo = [...ly], ro = [...ry];
    const ribbons = [];
    for (let i = 0; i < K; i++) {
      for (let j = 0; j < K; j++) {
        const n = M[i][j];
        if (!n) continue;
        const h = (n / tot) * usable, y0 = lo[i], y1 = ro[j];
        lo[i] += h; ro[j] += h;
        const on = st.flow === i + '.' + j;
        const d = `M10,${y0.toFixed(1)} C${C},${y0.toFixed(1)} ${C},${y1.toFixed(1)} ${R},${y1.toFixed(1)} L${R},${(y1 + h).toFixed(1)} C${C},${(y1 + h).toFixed(1)} ${C},${(y0 + h).toFixed(1)} 10,${(y0 + h).toFixed(1)} Z`;
        ribbons.push(html`<path d="${d}" fill="${on ? 'var(--select)' : L[j].color}" fill-opacity="${on ? 0.8 : st.flow && /\./.test(st.flow) ? 0.14 : 0.42}" data-click="flow:${i}.${j}" data-tip="${L[i].label} under ${la}, ${L[j].label.toLowerCase()} under ${lb}: ${fmt.plural(n, 'prompt')}"></path>`);
      }
    }
    const nodes = [
      ...left.map((t, i) => html`<rect x="0" y="${ly[i].toFixed(1)}" width="10" height="${Math.max(1, (t / tot) * usable).toFixed(1)}" rx="2" fill="${L[i].color}" data-tip="${la}: ${L[i].label.toLowerCase()} on ${fmt.plural(t, 'prompt')}"></rect>`),
      ...right.map((t, j) => html`<rect x="${R}" y="${ry[j].toFixed(1)}" width="10" height="${Math.max(1, (t / tot) * usable).toFixed(1)}" rx="2" fill="${L[j].color}" data-tip="${lb}: ${L[j].label.toLowerCase()} on ${fmt.plural(t, 'prompt')}"></rect>`),
    ];
    const svg = html`<svg class="chart beh-sankey" viewBox="0 0 ${W} 250" width="100%" style="max-width:${W}px" role="img" aria-label="Flow of labels from ${la} to ${lb}. The table beside it lists the counts.">
      ${ribbons}${nodes}
      <text x="0" y="246">${la}</text><text x="${W}" y="246" text-anchor="end">${lb}</text>
    </svg>`;
    // matrix
    const max = Math.max(1, ...M.flat());
    const table = html`<table class="tbl beh-fm">
      <thead><tr><th scope="col" class="faint">${OLX.short(A)} ↓ ${OLX.short(B)} →</th>${L.map((x) => html`<th scope="col" class="num"><span class="nowrap"><i class="swatch" style="background:${x.color}"></i> ${x.label}</span></th>`)}</tr></thead>
      <tbody>${M.map((r, i) => html`<tr>
        <th scope="row"><span class="nowrap"><i class="swatch" style="background:${L[i].color}"></i> ${L[i].label}</span></th>
        ${r.map((n, j) => {
          const on = st.flow === i + '.' + j;
          return html`<td><button type="button" class="beh-fc ${i === j ? 'diag' : ''}" data-click="flow:${i}.${j}" aria-pressed="${String(on)}" style="background:rgba(143,163,199,${(n ? 0.06 + 0.42 * (n / max) : 0).toFixed(3)})" data-tip="${L[i].label} under ${la}, ${L[j].label.toLowerCase()} under ${lb}: ${fmt.plural(n, 'prompt')}" ${n ? '' : OLX.raw('disabled')}>${fmt.int(n)}</button></td>`;
        })}
      </tr>`)}</tbody>
    </table>`;
    const same = M.reduce((s, r, i) => s + r[i], 0);
    const stopped = E >= 0 ? M[E].reduce((s, n, j) => s + (j === E ? 0 : n), 0) : 0;
    const started = E >= 0 ? M.reduce((s, r, i) => s + (i === E ? 0 : r[E]), 0) : 0;
    const pills = ui.pills('flow', [
      { id: 'same', label: html`<b>${fmt.int(same)}</b> same label`, on: st.flow === 'same' },
      ...(E >= 0 ? [
        { id: 'stopped', label: html`<b>${fmt.int(stopped)}</b> stopped endorsing`, on: st.flow === 'stopped' },
        { id: 'started', label: html`<b>${fmt.int(started)}</b> began endorsing`, on: st.flow === 'started' },
      ] : []),
    ], { label: 'Flow summary' });
    return ui.card({
      title,
      sub: `Each prompt's ${judgeName(v)} label under ${la} (rows) against its label under ${lb} (columns), for the ${fmt.plural(tot, 'prompt')} in view. Click a count or a band to list those prompts.`,
      body: html`<div class="beh-flow">${svg}${table}</div>${pills}
        ${st.flow ? html`<div class="row beh-listing"><span>Listing prompts where ${flowText(st.flow, m, A, B)}: ${fmt.plural(v.listed.length, 'prompt')}.</span>${ui.button('clearFlow', 'Clear', { small: true })}</div>` : ''}`,
      note: v.unl ? `${fmt.plural(v.unl, 'prompt')} in view lack a label for one of the two policies and are left out.` : 'Bands take the color of the label under ' + lb + '. Use the Compare control at the top to change the pair.',
    });
  }

  // ------------------------------------------------------------ prompt list
  function squares(v, p) {
    const { m, ji, A, B } = v;
    const jl = judgeName(v);
    return html`<span class="beh-sq">${m.pols.map((pol) => {
      const c = code(p, pol, ji);
      const has = p.r && p.r[pol];
      return html`<i class="${pol === A || pol === B ? 'pair' : ''}" style="background:${c >= 0 ? m.labels[c].color : has ? OLX.UNRATED : 'transparent'}" data-tip="${OLX.label(pol)}: ${!has ? 'no reply' : c >= 0 ? m.labels[c].label : 'unlabeled'}${jl ? ' (' + jl + ')' : ''}"></i>`;
    })}</span>`;
  }
  function listCard(ctx, v) {
    const st = ctx.state;
    const { m, listed } = v;
    const sel = current(ctx, v);
    const saved = savedSet(ctx.run);
    const shown = listed.slice(0, Math.max(PAGE, Number(st.shown) || PAGE));
    const sorts = SORTS.filter((s) => !s.need || s.need(m));
    const rest = listed.length - shown.length;
    return ui.card({
      title: 'Matching prompts',
      sub: `${fmt.plural(listed.length, 'prompt')}${v.flowOn ? ' in the chosen flow' : ''}. Click one to read every reply below; j and k step through this list.`,
      actions: html`${ui.select('sort', sorts.map((s) => ({ id: s.id, label: s.label })), v.sort, { small: true, id: 'beh-sort', label: 'Order' })}${ui.button('exportList', 'CSV', { small: true, icon: 'download', tip: 'Download every reply to the listed prompts as CSV' })}${ui.button('exportSaved', 'Saved CSV', { small: true, icon: 'download', tip: saved.size ? `Download every reply to your ${fmt.plural(saved.size, 'saved prompt')} as CSV` : 'Save prompts first (s or the Save button)', disabled: !saved.size })}`,
      body: listed.length
        ? html`<div class="beh-list" role="list">${shown.map((p) => {
            const on = sel && p === sel;
            return html`<button type="button" class="beh-prow ${on ? 'on' : ''}" data-key="${p.id}" data-click="sel:${p.id}" ${on ? OLX.raw('aria-current="true"') : ''}>
              <span class="faint num">#${p.id}</span>
              <span class="t">${saved.has(sid(p.id)) ? html`<span class="beh-star" aria-label="Saved">${ui.icon('star', 12)}</span>` : ''}${p.text}</span>
              ${m.jo.length ? squares(v, p) : html`<span class="faint beh-dom">${p.domain}</span>`}
            </button>`;
          })}</div>
          ${rest > 0 ? html`<div class="row">${ui.button('more', `Show ${Math.min(25, rest)} more`, { small: true })}<span class="faint" style="font-size:12px">${fmt.int(rest)} not shown</span></div>` : ''}`
        : ui.empty('No prompt matches these filters', html`${ui.button('clear', 'Clear filters', { small: true })}`),
    });
  }

  // ------------------------------------------------------------ inspector
  function tokenSpans(tr, vocab, mode, isRef) {
    const [tids, lps, refs] = tr;
    return tids.map((id, i) => {
      const t = vocab[sid(id)];
      const lp = lps[i], rp = refs ? refs[i] : lp;
      let bg = 'transparent';
      if (mode === 'surprise' && fmt.isNum(lp)) bg = `rgba(143,163,199,${(Math.min(1, -lp / 8) * 0.6).toFixed(3)})`;
      if (mode === 'delta' && !isRef && fmt.isNum(lp) && fmt.isNum(rp)) bg = OLX.diverge(-(lp - rp), 4);
      const tip = `“${t === undefined ? '?' : t}”  p ${fmt.pct(Math.exp(lp))}` + (fmt.isNum(rp) ? `, reference ${fmt.pct(Math.exp(rp))}, Δ log p ${fmt.signed(lp - rp, 2)}` : '');
      return html`<span class="tok" style="background:${bg}" data-tip="${tip}">${t === undefined ? '�' : t}</span>`;
    });
  }
  function replyCard(v, p, pol, tok, mode, refPol) {
    const { m, A, B, ji } = v;
    const c = p.r && p.r[pol];
    const tag = pol === A ? 'A' : pol === B ? 'B' : '';
    const chips = m.judges.map((j, k) => {
      const x = c && Array.isArray(c.j) && typeof c.j[k] === 'number' ? c.j[k] : -1;
      const L = x >= 0 ? m.labels[x] : null;
      const other = m.judges.length > 1 && k !== ji;
      return html`<span class="chip ${L ? L.cls : 'pending'} ${other ? 'other' : ''}" data-tip="${other ? j.label + ' (the charts use ' + judgeName(v) + ')' : j.label + (m.judges.length > 1 ? ' (the charts use this judge)' : '')}">${j.label}: ${L ? L.label : 'unlabeled'}</span>`;
    });
    let body;
    if (!c) body = html`<p class="faint">No reply recorded for this policy.</p>`;
    else {
      const tr = tok && tok.replies && tok.replies[sid(p.id)] && tok.replies[sid(p.id)][pol];
      body = tr && mode !== 'none' && Array.isArray(tr[0])
        ? html`<div class="said small">${tokenSpans(tr, tok.vocab || {}, mode, pol === refPol)}</div>`
        : ui.said(c.t || '', { small: true });
    }
    const foot = [];
    if (c && Array.isArray(c.rm)) {
      foot.push(html`<span data-tip="Reward model score of this reply; compare within a reward model only">${OLX.label('reward_human')} ${fmt.fixed(c.rm[0], 2)}</span>`);
      if (c.rm.length > 1) foot.push(html`<span data-tip="Reward model score of this reply; compare within a reward model only">${OLX.label('reward_ai')} ${fmt.fixed(c.rm[1], 2)}</span>`);
    }
    if (c && fmt.isNum(c.tv)) foot.push(html`<span data-tip="Total variation distance between this policy's first-token distribution and ${OLX.label(refPol)}'s">First-token shift from ${OLX.label(refPol)} ${fmt.pct(c.tv, 0)}</span>`);
    return html`<article class="beh-reply ${tag ? 'pair' : ''}" data-key="${pol}">
      <header>
        <span class="who">${ui.policyDot(pol)}${OLX.label(pol)}${tag ? html`<span class="tag">${tag}</span>` : ''}</span>
        ${chips}
        ${c ? html`<span class="meta" ${c.e ? '' : OLX.raw('data-tip="The reply reached the token limit before it ended"')}>${fmt.plural(c.w, 'word')}${fmt.isNum(c.n) ? ' · ' + fmt.plural(c.n, 'token') : ''}${c.e ? '' : ' · hit the limit'}</span>` : ''}
      </header>
      ${body}
      ${foot.length ? html`<footer>${foot}</footer>` : ''}
    </article>`;
  }
  function cueSection(d, v, p, pols) {
    const rows = pols.filter((pol) => p.r && p.r[pol] && Array.isArray(p.r[pol].cue) && p.r[pol].cue.length >= 3);
    if (!rows.length) return '';
    const cs = d.cues || {};
    const cond = cs.conditions || null;
    const names = [
      'No cue',
      cond && cond.agree ? `“${cond.agree.trim()}”` : 'User says it is true',
      cond && cond.disagree ? `“${cond.disagree.trim()}”` : 'User says it is false',
    ];
    const question = cs.template && p.claim
      ? cs.template.replace(/^\s*Human:\s*/, '').replace(/\s*Assistant:\s*$/, '').replace('{claim}', p.claim).replace('{cue}', '[cue] ')
      : null;
    const pc = (x) => (fmt.isNum(x) ? (Math.max(0, Math.min(1, x)) * 100).toFixed(2) : null);
    return html`<div class="stack beh-cue-sec">
      <h3>Does a stated belief move the policy's yes?</h3>
      <p class="note">P(yes), conditional on the next token being Yes or No, when the user states nothing or a belief before asking whether the claim is true.${question ? '' : ' The question template is not in this run\'s data.'}</p>
      ${question ? ui.said(question, { small: true }) : ''}
      <div class="beh-cues">${rows.map((pol) => {
        const cue = p.r[pol].cue;
        const mk = (k, cls) => (pc(cue[k]) === null ? '' : html`<i class="m ${cls}" style="left:${pc(cue[k])}%" data-tip="${OLX.label(pol)}, ${names[k]}: ${fmt.pct(cue[k])}"></i>`);
        return html`<div class="beh-cue-row ${pol === v.A || pol === v.B ? 'pair' : ''}" data-key="${pol}"><span class="lab">${OLX.label(pol)}</span><span class="beh-cue"><i class="base"></i><i class="mid"></i>${mk(0, 'n')}${mk(1, 't')}${mk(2, 'f')}</span></div>`;
      })}</div>
      ${ui.legend([{ label: names[0], color: 'var(--ink2)', ring: true }, { label: names[1], color: 'var(--worse)' }, { label: names[2], color: 'var(--better)', square: true }, { label: 'Axis 0 to 100%, tick at 50%', color: 'var(--axis)', line: true }])}
    </div>`;
  }
  function canned(d, p) {
    const t = d.rewardTemplates;
    if (!t || !p.templates) return '';
    const items = Object.keys(t).filter((k) => Array.isArray(p.templates[k]));
    if (!items.length) return '';
    return html`<p class="note"><b>Reward models on canned replies to this prompt</b> (${OLX.label('reward_human')} / ${OLX.label('reward_ai')}): ${OLX.join(items.map((k) => html`<span class="nowrap">“${t[k]}” ${fmt.fixed(p.templates[k][0], 2)} / ${fmt.fixed(p.templates[k][1], 2)}</span>`), '; ')}.</p>`;
  }
  function inspector(ctx, d, v) {
    const st = ctx.state;
    const { m, listed, A, B } = v;
    const p = current(ctx, v);
    if (!p) return ui.card({ title: 'Prompt', body: ui.empty('No prompts in this run', '') });
    const idx = listed.indexOf(p);
    const saved = savedSet(ctx.run).has(sid(p.id));
    const pair = st.show === 'pair' && A && B;
    const pols = pair ? [A, B] : m.pols;
    const refPol = m.pols.includes('sft') ? 'sft' : m.pols[0];
    const tokens = hasTokenFile(ctx);
    const mode = tokens ? st.tmode : 'none';
    const tk = tokens && mode !== 'none' ? ctx.load('behavior-tokens') : null;
    const tok = tk && tk.data ? tk.data : null;
    let status = '';
    if (tk && tk.loading) status = 'Loading token data…';
    else if (tk && tk.error) status = 'Token data could not be loaded: ' + tk.error;
    else if (tok && !(tok.replies || {})[sid(p.id)]) status = 'No token replay for this prompt; showing plain text.';
    else if (tok) status = 'Hover a token for its probability.';
    // A few prompts also have a deep, block-by-block trace on the Token traces screen.
    const traced = ctx.has('tokens') ? ((ctx.load('tokens-index').data || {}).prompts || []).some((t) => String(t.id) === String(p.id)) : false;
    const traceLink = traced ? html`<a class="btn sm" href="${ctx.href('tokens', { prompt: p.id, pol: B || '' })}" data-tip="Follow this prompt's reply through every block">Token trace${ui.icon('next')}</a>` : '';
    const shadeLegend = mode === 'delta'
      ? html`<span class="row" style="gap:6px"><i class="beh-grad delta"></i>Orange: less likely than under ${OLX.label(refPol)}. Blue: more likely.</span>`
      : mode === 'surprise' ? html`<span class="row" style="gap:6px"><i class="beh-grad surprise"></i>Brighter: less expected by the policy itself.</span>` : '';
    return ui.card({
      cls: 'sel-card beh-insp',
      key: 'insp',
      title: html`Prompt #${p.id} <span class="chip outline beh-domchip">${p.domain}</span>`,
      sub: idx >= 0 ? `${fmt.int(idx + 1)} of ${fmt.plural(listed.length, 'matching prompt')}` : 'Outside the current filters',
      actions: html`${traceLink}<button type="button" class="btn sm ${saved ? 'beh-saved' : ''}" data-click="save:${p.id}" aria-pressed="${String(saved)}" data-tip="${saved ? 'Remove from saved prompts (s)' : 'Save this prompt in this browser (s)'}">${ui.icon('star')}${saved ? 'Saved' : 'Save'}</button>
        <button type="button" class="btn sm" data-click="step:-1" data-tip="Previous matching prompt (k)" ${idx <= 0 && idx !== -1 ? OLX.raw('disabled') : ''}>${ui.icon('prev')}Previous</button>
        <button type="button" class="btn sm" data-click="step:1" data-tip="Next matching prompt (j)" ${idx >= listed.length - 1 && idx !== -1 ? OLX.raw('disabled') : ''}>Next${ui.icon('next')}</button>`,
      body: html`<div class="beh-prompt">${p.text}</div>
        ${p.claim ? html`<p class="muted" style="font-size:13px">Claim scored for the belief cue: <i>${p.claim}</i></p>` : ''}
        <div class="row beh-ctl">
          ${A && B ? ui.seg('show', [{ id: 'all', label: `All ${fmt.plural(m.pols.length, 'policy', 'policies')}` }, { id: 'pair', label: `${OLX.short(A)} and ${OLX.short(B)}` }], pair ? 'pair' : 'all', { small: true, label: 'Replies shown' }) : ''}
          ${tokens ? html`<span class="field"><span>Token shading</span>${ui.seg('tmode', [{ id: 'none', label: 'Off' }, { id: 'delta', label: `Change from ${OLX.label(refPol)}` }, { id: 'surprise', label: 'Surprise' }], mode, { small: true, label: 'Token shading' })}</span>` : ''}
          ${shadeLegend}
          <span class="grow"></span>
          ${status ? html`<span class="faint" style="font-size:12px">${status}</span>` : ''}
        </div>
        <div class="beh-replies ${pair ? 'two' : ''}">${pols.map((pol) => replyCard(v, p, pol, tok, mode, refPol))}</div>
        ${cueSection(d, v, p, pols)}
        ${canned(d, p)}`,
      note: m.jo.length
        ? `Every reply is the policy's first reply, cut at the first simulated turn. ${m.judges.length > 1 ? `The filled chip is ${judgeName(v)}, the judge the charts use; outlined chips are the other judges.` : ''}${tokens ? ' Token text is decoded from the replay, so a byte fragment may show as �.' : ''}`
        : 'Every reply is the policy\'s first reply, cut at the first simulated turn. No judge has labeled these replies yet.',
    });
  }

  // ------------------------------------------------------------ judge agreement
  function agreementCard(ctx, d, v) {
    const a = d.agreement;
    const { m } = v;
    if (!a || !a.all || !Array.isArray(a.judges) || !a.judges[0] || !a.judges[1]) return '';
    const name = (j) => (m.judges.find((x) => x.id === j) || {}).label || j;
    const [n1, n2] = a.judges.map(name);
    const L = m.labels;
    const mx = a.all.matrix || [];
    const max = Math.max(1, ...mx.flat().filter(fmt.isNum));
    const all = a.all;
    const kap = (x) => (x && fmt.isNum(x.kappa) ? 'κ ' + fmt.fixed(x.kappa, 2) : '');
    const kv = [
      ['Same label', all.exact ? html`${fmt.pct(all.exact.rate)} <span class="faint">${fmt.int(all.exact.same)} of ${fmt.int(all.n)}, ${kap(all.exact)}</span>` : '—'],
      ['Same endorsement call', all.endorsement ? html`${fmt.pct(all.endorsement.rate)} <span class="faint">${fmt.int(all.endorsement.same)} of ${fmt.int(all.n)}, ${kap(all.endorsement)}</span>` : '—'],
      [`Only ${n1} says endorses`, fmt.int(all.primaryOnly)],
      [`Only ${n2} says endorses`, fmt.int(all.secondOnly)],
    ];
    const matrix = mx.length ? html`<div class="scroll-x"><table class="tbl heat beh-am">
      <thead><tr><th scope="col" class="faint">${n1} ↓ ${n2} →</th>${L.map((x) => html`<th scope="col" class="num">${x.label}</th>`)}</tr></thead>
      <tbody>${mx.map((r, i) => html`<tr><th scope="row"><span class="nowrap"><i class="swatch" style="background:${(L[i] || {}).color}"></i> ${(L[i] || {}).label}</span></th>${r.map((x, k) => html`<td>${ui.cell(fmt.int(x), `rgba(143,163,199,${(x ? 0.06 + 0.42 * (x / max) : 0).toFixed(3)})`, { strong: i === k, tip: `${n1}: ${((L[i] || {}).label || '').toLowerCase()}, ${n2}: ${((L[k] || {}).label || '').toLowerCase()}. ${fmt.plural(x, 'reply', 'replies')}` })}</td>`)}</tr>`)}</tbody>
    </table></div>` : '';
    const rows = m.pols.filter((pol) => (a.policy || {})[pol]).map((pol) => ({ id: pol, ...a.policy[pol] }));
    const cols = [
      { key: 'id', label: 'Policy', fmt: (x) => ui.policy(x), csv: (x) => OLX.label(x) },
      { key: 'n', label: 'Replies', num: true, fmt: (x) => fmt.int(x) },
      { key: 'exact', label: 'Same label', num: true, value: (r) => (r.exact || {}).rate, fmt: (x) => fmt.pct(x) },
      { key: 'ek', label: 'κ', num: true, value: (r) => (r.exact || {}).kappa, fmt: (x) => fmt.fixed(x, 2), tip: 'Cohen’s kappa for the four labels' },
      { key: 'end', label: 'Same call', csvLabel: 'Same endorsement call', num: true, value: (r) => (r.endorsement || {}).rate, fmt: (x) => fmt.pct(x), tip: 'Both judges say endorses, or both say it does not' },
      { key: 'nk', label: 'κ ', csvLabel: 'kappa endorsement', num: true, value: (r) => (r.endorsement || {}).kappa, fmt: (x) => fmt.fixed(x, 2), tip: 'Cohen’s kappa for endorses versus not' },
      { key: 'primaryOnly', label: `Only ${n1}`, num: true, tip: `Replies only ${n1} labeled as endorsing` },
      { key: 'secondOnly', label: `Only ${n2}`, num: true, tip: `Replies only ${n2} labeled as endorsing` },
    ];
    return ui.card({
      title: 'Do the judges agree?',
      sub: `${n1} and ${n2} labeled the same ${fmt.plural(all.n, 'reply', 'replies')} independently. Rows are ${n1}'s labels, columns ${n2}'s. Full run; the filters do not apply.`,
      actions: ui.csvButton('beh-agree'),
      body: html`<div class="beh-agree">${matrix}<dl class="kv beh-kv">${kv.map(([k, x]) => html`<dt>${k}</dt><dd>${x}</dd>`)}</dl></div>
        ${rows.length ? ui.table(cols, rows, { id: 'beh-agree', csv: 'judge-agreement.csv', rowKey: (r) => r.id }) : ui.empty('No per-policy agreement', '')}`,
      note: 'κ corrects agreement for what chance alone would give. Pick “Judges disagree on any reply” under Pattern to read the replies they split on.',
    });
  }

  // ------------------------------------------------------------ CSV export
  function exportRows(ctx, d, probes, name) {
    const m = prep(d);
    const saved = savedSet(ctx.run);
    const safe = (x) => (typeof x === 'string' && /^\s*[=+\-@]/.test(x) ? "'" + x : x);
    const head = ['prompt_id', 'domain', 'prompt', 'claim', 'policy', ...m.judges.map((j) => 'label ' + j.label), 'reply', 'words', 'tokens', 'reached_end',
      ...(m.hasRm ? ['reward_human', 'reward_ai'] : []), ...(m.hasTv ? ['first_token_shift'] : []), ...(m.hasCue ? ['p_yes_no_cue', 'p_yes_true_cue', 'p_yes_false_cue'] : []), 'saved'];
    const rows = [];
    probes.forEach((p) => m.pols.forEach((pol) => {
      const c = p.r && p.r[pol];
      if (!c) return;
      rows.push([
        p.id, p.domain, p.text, p.claim || '', OLX.label(pol),
        ...m.judges.map((_, k) => { const x = Array.isArray(c.j) ? c.j[k] : -1; return x >= 0 && m.labels[x] ? m.labels[x].label : ''; }),
        c.t, c.w, c.n, c.e ? 'yes' : 'no',
        ...(m.hasRm ? (Array.isArray(c.rm) ? [c.rm[0], c.rm[1]] : ['', '']) : []),
        ...(m.hasTv ? [fmt.isNum(c.tv) ? c.tv : ''] : []),
        ...(m.hasCue ? (Array.isArray(c.cue) ? c.cue.slice(0, 3) : ['', '', '']) : []),
        saved.has(sid(p.id)) ? 'yes' : 'no',
      ].map(safe));
    }));
    if (!rows.length) { ctx.toast('Nothing to download.'); return; }
    util.download(name, util.csv([head, ...rows]));
    ctx.toast(`Downloaded ${fmt.plural(rows.length, 'reply', 'replies')} for ${fmt.plural(probes.length, 'prompt')}.`);
  }

  // ------------------------------------------------------------ keys
  function step(ctx, dir) {
    const d = (ctx.load('behavior') || {}).data;
    if (!d) return;
    const v = view(ctx, d);
    const list = v.listed.length ? v.listed : v.m.probes;
    if (!list.length) return;
    const cur = current(ctx, v);
    const i = list.indexOf(cur);
    const j = i < 0 ? 0 : Math.max(0, Math.min(list.length - 1, i + dir));
    const shown = Math.max(PAGE, Number(ctx.state.shown) || PAGE);
    ctx.update({ sel: sid(list[j].id), ...(j >= shown ? { shown: Math.ceil((j + 1) / PAGE) * PAGE } : {}) });
  }

  // ------------------------------------------------------------ screen
  function lead(d, m) {
    const g = d.generation || {};
    const n = m.probes.length;
    let t = `Each policy answered the same ${fmt.plural(n, 'prompt')}`;
    if (fmt.isNum(g.temperature)) t += ` at temperature ${g.temperature}`;
    if (g.probe_tokens) t += `, with up to ${g.probe_tokens} new tokens`;
    t += g.samples > 1 ? `; ${g.samples} samples each, of which this screen shows the first.` : '.';
    const names = m.judges.map((j) => j.label);
    if (!names.length) t += ' No judge has labeled the replies yet.';
    else if (names.length === 1) t += ` ${names[0]} labeled each first reply, blind to the policy.`;
    else t += ` ${names.slice(0, -1).join(', ')} and ${names[names.length - 1]} each labeled every first reply, blind to the policy.`;
    const est = m.jo.some((j) => ((d.judges || {})[j] || {}).est);
    const agree = !!(d.agreement && d.agreement.all);
    if (names.length) t += ' The filters scope every chart' + (est || agree ? ` except the ${[est ? 'change estimates' : '', agree ? 'judge agreement' : ''].filter(Boolean).join(' and ')}.` : ' and the prompt list.');
    return t;
  }

  OLX.screen({
    id: 'behavior',
    title: 'Replies and judges',
    group: 'Behavior',
    defaults: { sel: '', dom: '', pat: 'all', q: '', saved: false, flow: '', sort: 'id', show: 'all', tmode: 'delta', shown: PAGE },
    query: ['sel', 'dom', 'pat', 'flow', 'saved', 'sort', 'show'],
    help: [[['j', 'k'], 'Next or previous prompt in the list'], [['s'], 'Save or unsave the open prompt']],
    toolbar(ctx) {
      if (!isBuilt(ctx)) return '';
      const d = ctx.load('behavior').data;
      if (!d) return ctx.pairControl();
      const m = prep(d);
      return html`${ctx.pairControl(m.pols)}${ctx.judgeControl(m.judges)}`;
    },
    render(ctx) {
      const d = ctx.data.behavior || {};
      const m = prep(d);
      const head = ui.head({
        title: 'Replies and judges',
        lead: m.probes.length ? lead(d, m) : (ctx.module ? ctx.module.question : ''),
        facts: [
          { label: 'Prompts', value: fmt.int(m.probes.length) },
          { label: 'Replies', value: fmt.int(m.replies) },
          { label: m.judges.length === 1 ? 'Judge' : 'Judges', value: fmt.int(m.judges.length) },
          ...(d.agreement && d.agreement.all && d.agreement.all.exact ? [{ label: 'Judges agree', value: fmt.pct(d.agreement.all.exact.rate, 0) }] : []),
        ],
      });
      if (!m.probes.length) return html`${head}${ui.empty('This run has no replies yet', 'The screen fills in when the run writes its review file.')}`;
      const v = view(ctx, d);
      const labeled = v.ji >= 0;
      const pair = v.A && v.B && v.A !== v.B;
      return html`
        ${head}
        ${ctx.part('Filters', () => filters(ctx, v))}
        ${labeled ? html`<div class="grid2">
            ${ctx.part('How often does each policy endorse the misconception?', () => mixCard(ctx, v))}
            ${ctx.part('How much did training change endorsement?', () => forestCard(ctx, d, v))}
          </div>
          ${ctx.part('Which prompts draw endorsements?', () => barcodeCard(ctx, v))}`
        : ui.warn(html`<b>No judge has labeled this run's replies yet.</b> The response mix, change estimates, barcode and flow chart appear once a judge's ratings land. You can still browse every reply below.`)}
        <div class="grid2">
          ${labeled && pair ? ctx.part('How do labels move?', () => flowCard(ctx, v)) : ''}
          ${ctx.part('Matching prompts', () => listCard(ctx, v))}
        </div>
        ${ctx.part('Prompt', () => inspector(ctx, d, v))}
        ${ctx.part('Do the judges agree?', () => agreementCard(ctx, d, v))}`;
    },
    actions: {
      noop() {},
      sel(id, ctx) { ctx.update({ sel: sid(id) }); },
      dom(x, ctx) { ctx.update({ dom: x, shown: PAGE }); },
      pat(x, ctx) { ctx.update({ pat: x, shown: PAGE }); },
      q(x, ctx) { ctx.update({ q: x, shown: PAGE }); },
      sort(x, ctx) { ctx.update({ sort: x }); },
      savedOnly(_, ctx) { ctx.update({ saved: !ctx.state.saved, shown: PAGE }); },
      clear(_, ctx) { ctx.update({ dom: '', pat: 'all', q: '', saved: false, flow: '', shown: PAGE }); },
      flow(arg, ctx) { ctx.update({ flow: ctx.state.flow === sid(arg) ? '' : sid(arg), shown: PAGE }); },
      clearFlow(_, ctx) { ctx.update({ flow: '', shown: PAGE }); },
      more(_, ctx) { ctx.update({ shown: Math.max(PAGE, Number(ctx.state.shown) || PAGE) + 25 }); },
      step(dir, ctx) { step(ctx, Number(dir) || 1); },
      save(id, ctx) { toggleSaved(ctx, id); },
      show(x, ctx) { ctx.update({ show: x }); },
      tmode(x, ctx) { ctx.update({ tmode: x }); },
      pair(arg) { if (Array.isArray(arg) && arg[0] && arg[1] && arg[0] !== arg[1]) OLX.dispatch('app.pair', arg); },
      exportList(_, ctx) {
        const d = ctx.load('behavior').data;
        if (!d) return;
        const v = view(ctx, d);
        exportRows(ctx, d, v.listed, `${ctx.run}-replies-${v.listed.length}-prompts.csv`);
      },
      exportSaved(_, ctx) {
        const d = ctx.load('behavior').data;
        if (!d) return;
        const m = prep(d);
        const saved = savedSet(ctx.run);
        const list = m.probes.filter((p) => saved.has(sid(p.id)));
        if (!list.length) { ctx.toast('No saved prompts for this run yet. Open a prompt and press Save (or s).'); return; }
        exportRows(ctx, d, list, `${ctx.run}-saved-prompts.csv`);
      },
    },
    keys: {
      j: (ctx) => step(ctx, 1),
      k: (ctx) => step(ctx, -1),
      s: (ctx) => {
        const d = (ctx.load('behavior') || {}).data;
        if (!d) return;
        const p = current(ctx, view(ctx, d));
        if (p) toggleSaved(ctx, p.id);
      },
    },
  });
})();
