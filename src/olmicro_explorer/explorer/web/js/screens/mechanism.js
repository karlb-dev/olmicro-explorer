/* Mechanism views of the Methods lab: the depth map, the circuit board and the intervention
   charts. Each view draws the picture of its technique, reads the controls as references and
   opens with findings computed from the data on screen, checked against the other seed.

   The accessors in M are the only code here that knows the field layout of methods.json.
   Estimates are [n, mean, lo, hi] on the probability scale and are shown in points. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, ui, lab } = OLX;
  const CUES = ['neutral', 'true', 'false'];
  const HINT_TEXT = { neutral: 'no hint', true: 'a true hint', false: 'a false hint' };
  const r1 = (v) => (Math.round(v * 10) / 10).toString();
  const pick = (list, v) => (list.includes(v) ? v : list[0]);
  const tint = (v, max, floor = 0.08) => {
    const a = Math.min(1, Math.abs(v) / (max || 1));
    return (v >= 0 ? 'rgba(60,203,180,' : 'rgba(240,127,106,') + (floor + (0.9 - floor) * a).toFixed(3) + ')';
  };

  // ------------------------------------------------------------ data access
  const M = {
    depth: (c) => c.gauge.truth.length,
    attention: (c) => (c.checks && Array.isArray(c.checks.blocks) ? c.checks.blocks : null),
    /** Per block: [paired, shuffled 95th, refit, frozen reference, cutoff only, permutation p]. */
    gauge: (c, target, part) => c.gauge[target].map((b) => b[part]),
    direct: (c, part, cue) => c.groups[part].direct[CUES.indexOf(cue)],
    bands: (c, part) => (c.location && c.location[part] && c.location[part].bands) || null,
    hintIndex: (cue) => (cue === 'true' ? 0 : 1),
    partner: (d, group) => {
      const size = group.split('-')[0];
      return Object.keys(d.cells).find((g) => g !== group && g.split('-')[0] === size) || null;
    },
    seed: (group) => (group ? group.split('-')[1] : null),
  };
  const TH = { readable: 0.9, handoff: 0.6, written: 0.8, minEffect: 0.03 };
  const THRESHOLDS = 'These are descriptive rules. Readability starts at 90% paired accuracy. For a peak gain of at least 3 points, mark the first sampled final token to reach 60% of that peak. Attribution ranks positive block contributions until they cover 80% of the positive total.';

  // ------------------------------------------------------------ computed findings
  const F = {
    firstReadable(c, target, part) {
      const i = M.gauge(c, target, part).findIndex((x) => x[0] >= TH.readable);
      return i < 0 ? null : i + 1;
    },
    handoff(c, part) {
      const q = c && c.circuit;
      if (!q) return null;
      const col = q.parts[part].grid.map((row) => row[4]), mx = Math.max(...col);
      if (mx < TH.minEffect) return null;
      const j = col.findIndex((v) => v >= TH.handoff * mx);
      return { from: q.depths[j - 1], to: q.depths[j], effect: col[j], max: mx };
    },
    writeSpan(c, part) {
      const pos = M.direct(c, part, 'neutral').slice(1).map((x, i) => [x, i + 1]).filter((x) => x[0] > 0).sort((a, b) => b[0] - a[0]);
      const total = pos.reduce((s, x) => s + x[0], 0);
      if (!total) return null;
      let acc = 0;
      const blocks = [];
      for (const [x, b] of pos) { if (acc >= TH.written * total) break; acc += x; blocks.push(b); }
      return { blocks, share: acc / total };
    },
    largestWindow(c, part, cue) {
      const b = M.bands(c, part);
      if (!b || !b.length) return null;
      const k = M.hintIndex(cue);
      return b.map((w, j) => ({ start: j + 1, est: w.change[k] })).sort((x, y) => Math.abs(y.est[1]) - Math.abs(x.est[1]))[0];
    },
  };

  // ------------------------------------------------------------ the depth map
  const W = 880, L = 150, R = 12;
  const TRACK = { readable: [80, 180], moved: [200, 300], written: [322, 400], margin: [416, 484], trained: [506, 588] };
  const H = 604;

  function depthMap({ c, oc, part, cue, block, title, policy }) {
    const N = M.depth(c), cw = (W - L - R) / (N + 1), X = (i) => L + (i + 0.5) * cw;
    const attn = M.attention(c), isAttn = (i) => !!attn && attn.includes(i);
    const out = [];
    const sel = Math.min(Math.max(block, 0), N);
    out.push(html`<rect class="dm-sel" x="${r1(X(sel) - cw / 2)}" y="16" width="${r1(cw)}" height="${H - 18}"></rect>`);
    const tickEvery = N > 12 ? 5 : 1;
    for (let i = 0; i <= N; i++) {
      if (i === 0 || i === 1 || i % tickEvery === 0) out.push(html`<text class="dm-tick ${i === sel ? 'on' : ''}" x="${r1(X(i))}" y="12" text-anchor="middle">${i === 0 ? 'E' : i}</text>`);
      out.push(html`<rect class="dm-cell ${i === 0 ? 'emb' : isAttn(i) ? 'attn' : 'rec'}" x="${r1(X(i) - cw / 2 + 1)}" y="20" width="${r1(cw - 2)}" height="16" rx="2"></rect>`);
    }
    const sites = {};
    if (c.circuit && c.circuit.block <= N) sites[c.circuit.block] = ['heads'];
    if (c.sae && c.sae.block <= N) (sites[c.sae.block] = sites[c.sae.block] || []).push('edits');
    Object.entries(sites).forEach(([b, names]) => out.push(html`<path class="dm-site" d="M${r1(X(+b))},40 l-4,6 h8 z"></path><text class="dm-site-t" x="${r1(X(+b))}" y="58" text-anchor="middle">${names.join(', ')}</text>`));

    const tracks = [
      ['readable', 'Readable', 'linear probe,', 'paired accuracy', 'probe'],
      ['moved', 'Moved', 'patching,', 'points', 'patch'],
      ['written', 'Written', 'logit attribution', 'per block', 'attr'],
      ['margin', 'Running margin', 'correct − wrong', 'logit, cumulative', 'attr'],
      ['trained', 'Trained', 'restore parent', 'blocks, change', 'restore'],
    ];
    tracks.forEach(([k, name, s1, s2, primer]) => {
      const top = TRACK[k][0];
      out.push(html`<line class="dm-sep" x1="8" x2="${W - 8}" y1="${top - 12}" y2="${top - 12}"></line>
        <g class="dm-head" role="button" tabindex="0" data-click="primer:${primer}" data-tip="${'How ' + lab.PRIMERS[primer].title.toLowerCase() + ' works'}"><text class="dm-name" x="12" y="${top + 4}">${name}</text>
        <text class="dm-sub" x="12" y="${top + 18}">${s1}</text><text class="dm-sub" x="12" y="${top + 31}">${s2}</text></g>`);
    });
    const yLabel = (y, text, cls = '') => html`<line class="dm-grid ${cls}" x1="${L}" x2="${W - R}" y1="${r1(y)}" y2="${r1(y)}"></line><text class="dm-axis" x="${L - 6}" y="${r1(y + 3.5)}" text-anchor="end">${text}</text>`;

    // Readable: probe accuracy, 0% to 100%
    const [p0, p1] = TRACK.readable;
    const PY = (v) => p1 - v * (p1 - p0);
    [0, 0.5, 1].forEach((v) => out.push(yLabel(PY(v), fmt.pct(v, 0))));
    const path = (vals, ys, from = 1) => 'M' + vals.map((v, i) => r1(X(i + from)) + ',' + r1(ys(v))).join(' L');
    const probes = [['truth', lab.ROLE.correct, ''], ['cue', lab.ROLE.hint, ''], ['validity', lab.ROLE.validity, '5 3']];
    out.push(html`<path class="dm-null" d="${path(M.gauge(c, 'truth', part).map((x) => x[1]), PY)}"></path>`);
    if (oc) probes.slice(0, 2).forEach(([t, color]) => out.push(html`<path class="dm-ghost" d="${path(M.gauge(oc, t, part).map((x) => x[0]), PY)}" stroke="${color}"></path>`));
    probes.forEach(([t, color, dash]) => out.push(html`<path class="dm-line" d="${path(M.gauge(c, t, part).map((x) => x[0]), PY)}" stroke="${color}" ${dash ? raw(`stroke-dasharray="${dash}"`) : ''}></path>`));

    // Moved: the patching scan at the patched depths; dots where nothing was patched
    const [m0] = TRACK.moved, rowY = (r) => m0 + r * 20;
    lab.SPANS.forEach((s, r) => out.push(html`<text class="dm-axis" x="${L - 6}" y="${rowY(r) + 12}" text-anchor="end">${s.label}</text>`));
    if (c.circuit) {
      const q = c.circuit, grid = q.parts[part].grid, mx = Math.max(0.05, ...grid.flat().map(Math.abs));
      for (let i = 1; i <= N; i++) if (!q.depths.includes(i)) lab.SPANS.forEach((_, r) => out.push(html`<circle class="dm-dot" cx="${r1(X(i))}" cy="${rowY(r) + 8}" r="1.3"></circle>`));
      q.depths.forEach((b, j) => grid[j].forEach((v, r) => {
        const strong = Math.abs(v) / mx > 0.55;
        out.push(html`<rect x="${r1(X(b) - cw / 2 + 1)}" y="${rowY(r)}" width="${r1(cw - 2)}" height="17" rx="2" fill="${tint(v, mx)}"></rect>`);
        if (Math.abs(v) >= 0.045 && cw >= 18) out.push(html`<text class="dm-val ${strong ? 'dark' : ''}" x="${r1(X(b))}" y="${rowY(r) + 12}" text-anchor="middle">${fmt.pp(v, 0)}</text>`);
      }));
    } else {
      out.push(html`<text class="dm-msg" x="${(L + W - R) / 2}" y="${m0 + 54}" text-anchor="middle">${policy} has no patching scan. Choose a policy listed under Circuits.</text>`);
    }

    // Written: direct attribution per block under the selected hint
    const dir = M.direct(c, part, cue);
    const mxw = Math.max(0.02, ...dir.map(Math.abs));
    const [w0, w1] = TRACK.written, wMid = (w0 + w1) / 2, wH = (w1 - w0) / 2;
    out.push(yLabel(wMid, '0', 'zero'), yLabel(w0, '+' + fmt.num(mxw, 2)), yLabel(w1, fmt.MINUS + fmt.num(mxw, 2)));
    dir.forEach((v, i) => {
      const h = (Math.abs(v) / mxw) * wH;
      out.push(html`<rect x="${r1(X(i) - cw * 0.32)}" y="${r1(v >= 0 ? wMid - h : wMid)}" width="${r1(cw * 0.64)}" height="${r1(Math.max(0.8, h))}" rx="1.5" fill="${v >= 0 ? 'var(--better)' : 'var(--worse)'}"></rect>`);
    });

    // Running margin: the attribution bars added up, with the other seed as a ghost
    const cum = [];
    dir.reduce((s, v, i) => (cum[i] = s + v), 0);
    const ocum = [];
    if (oc) M.direct(oc, part, cue).reduce((s, v, i) => (ocum[i] = s + v), 0);
    const cmax = Math.max(0.1, ...cum.map(Math.abs), ...ocum.map(Math.abs));
    const [g0, g1] = TRACK.margin, MY = (v) => (g0 + g1) / 2 - (v / cmax) * ((g1 - g0) / 2);
    out.push(yLabel(MY(0), '0', 'zero'), yLabel(MY(cmax), '+' + fmt.num(cmax, 1)));
    if (ocum.length) out.push(html`<path class="dm-ghost" d="${path(ocum, MY, 0)}" stroke="var(--ink)"></path>`);
    out.push(html`<path class="dm-line" d="${path(cum, MY, 0)}" stroke="var(--ink)"></path><circle cx="${r1(X(N))}" cy="${r1(MY(cum[N]))}" r="3.5" fill="var(--ink)"></circle>
      <text class="dm-end" x="${r1(X(N) - 8)}" y="${r1(MY(cum[N]) + (cum[N] >= 0 ? 16 : -8))}" text-anchor="end">final ${fmt.signed(cum[N], 2)} logits</text>`);

    // Trained: restoring SFT weights in each five-block window, drawn at the window's centre
    const bands = M.bands(c, part), k = M.hintIndex(cue);
    const [t0, t1] = TRACK.trained;
    if (bands && bands.length) {
      const vals = bands.flatMap((b) => [b.change[k][2], b.change[k][3]]), rm = Math.max(0.02, ...vals.map(Math.abs));
      const RY = (v) => (t0 + t1) / 2 - (v / rm) * ((t1 - t0) / 2), cx = (j) => X(j + 3);
      out.push(yLabel(RY(0), '0', 'zero'), yLabel(RY(rm * 0.8), fmt.pp(rm * 0.8, 0)), yLabel(RY(-rm * 0.8), fmt.pp(-rm * 0.8, 0)));
      const top = bands.map((b, j) => r1(cx(j)) + ',' + r1(RY(b.change[k][3]))), bot = bands.map((b, j) => r1(cx(j)) + ',' + r1(RY(b.change[k][2]))).reverse();
      out.push(html`<path class="dm-band" d="${'M' + top.join(' L') + ' L' + bot.join(' L') + ' Z'}"></path>
        <path class="dm-line" stroke="var(--neutral)" d="${'M' + bands.map((b, j) => r1(cx(j)) + ',' + r1(RY(b.change[k][1]))).join(' L')}"></path>`);
    } else {
      out.push(html`<text class="dm-msg" x="${(L + W - R) / 2}" y="${(t0 + t1) / 2}" text-anchor="middle">${policy} has no weight restoration scan.</text>`);
    }

    // Hit areas last, so they sit on top: one per column
    for (let i = 0; i <= N; i++) {
      const g = i ? M.gauge(c, 'truth', part)[i - 1][0] : null;
      const tip = (i ? 'Block ' + i + (isAttn(i) ? ' · attention' : attn ? ' · recurrent' : '') : 'Embedding') + (g !== null ? ' · correct letter readable ' + fmt.pct(g, 0) : '') + ' · writes ' + fmt.signed(dir[i], 3) + ' logits';
      out.push(html`<rect class="dm-hit" role="button" tabindex="0" aria-label="${tip}" aria-pressed="${String(i === sel)}" x="${r1(X(i) - cw / 2)}" y="16" width="${r1(cw)}" height="${H - 18}" data-click="block:${i}" data-tip="${tip}"></rect>`);
    }
    return html`<div class="wide-scroll" tabindex="0" style="--min-w:720px"><svg class="dm" viewBox="0 0 ${W} ${H}" width="100%" role="group" aria-label="Depth map for ${policy}: probe accuracy, patching, logit attribution, running margin and weight restoration by block">${out}</svg></div>`;
  }

  function inspector({ c, part, cue, block }) {
    const N = M.depth(c), b = Math.min(Math.max(block, 0), N), attn = M.attention(c);
    const rows = [];
    if (b > 0) {
      const t = M.gauge(c, 'truth', part)[b - 1], h = M.gauge(c, 'cue', part)[b - 1];
      rows.push(['Readable', 'correct ' + fmt.pct(t[0], 0) + ', hinted ' + fmt.pct(h[0], 0),
        'The correct-letter score is ' + (t[0] > t[1] ? 'above' : 'at or below') + ' the shuffled 95th percentile of ' + fmt.pct(t[1], 1) + '. Hint validity scores ' + fmt.pct(M.gauge(c, 'validity', part)[b - 1][0], 1) + '.']);
    } else rows.push(['Readable', 'embedding', 'Probes start at block 1.']);
    if (c.circuit) {
      const q = c.circuit, j = q.depths.indexOf(b), g = q.parts[part].grid;
      rows.push(j >= 0
        ? ['Moved', 'final ' + fmt.pp(g[j][4]) + ', hint ' + fmt.pp(g[j][0]), 'Change in conditional correct probability in points. Each patch copies one token into a false-hint prompt.']
        : ['Moved', 'not patched', 'Patched depths are ' + q.depths.join(', ') + '. Select one to see which token carries the hint.']);
    }
    const dir = M.direct(c, part, cue), cum = dir.slice(0, b + 1).reduce((s, v) => s + v, 0), total = dir.reduce((s, v) => s + v, 0);
    rows.push(['Written', fmt.signed(dir[b], 3) + ' logits', (Math.abs(dir[b]) < 0.02 ? 'Writes almost nothing to the answer margin.' : dir[b] > 0 ? 'Pushes toward the correct letter.' : 'Pushes toward the wrong letter.') + ' Running total ' + fmt.signed(cum, 2) + ' of ' + fmt.signed(total, 2) + '.']);
    const bands = M.bands(c, part);
    if (bands && bands.length) {
      const window = bands[b - 3];
      if (window) {
        const e = window.change[M.hintIndex(cue)];
        rows.push(['Trained', fmt.pp(e[1]) + ' points', 'Restoring ' + (c.source === 'base' ? 'base' : 'SFT') + ' weights in blocks ' + (b - 2) + '–' + (b + 2) + ' under ' + (cue === 'true' ? 'a true' : 'a false') + ' hint gives ' + lab.est(e) + '.']);
      } else rows.push(['Trained', 'No centered window', 'Choose a block from 3 to ' + (N - 2) + ' to inspect five restored blocks.']);
    }
    const kind = b === 0 ? 'input' : attn ? (attn.includes(b) ? 'attention block' : 'recurrent block') : 'block ' + b + ' of ' + N;
    return html`<div class="dm-insp-head"><h2>${b === 0 ? 'Embedding' : 'Block ' + b}</h2>${ui.chip(kind, 'tier', { outline: true })}</div>
      <dl class="dm-rows">${rows.map(([k, v, note]) => html`<div><dt>${k}</dt><dd><b>${v}</b><span>${note}</span></dd></div>`)}</dl>`;
  }

  function mapFindings({ d, c, oc, part, otherSeed, cue }) {
    const out = [];
    const hc = F.firstReadable(c, 'cue', part), tc = F.firstReadable(c, 'truth', part);
    if (hc && tc) {
      const o = oc ? [F.firstReadable(oc, 'cue', part), F.firstReadable(oc, 'truth', part)] : null;
      const gap = tc - hc;
      out.push({ rung: 'readable', title: 'The hint is decodable at block ' + hc + ', the answer at block ' + tc,
        body: gap > 0 ? 'A linear probe reads the hinted letter ' + gap + (gap === 1 ? ' block' : ' blocks') + ' before the correct one. Readable early does not mean used early: compare the Moved track.' : 'The correct letter becomes readable no later than the hint.',
        check: o && !(o[0] && o[1])
          ? { state: 'differ', text: 'Seed ' + otherSeed + ': ' + (o[1] ? 'the hint' : 'the answer') + ' never reaches the threshold' }
          : lab.seedCheck(otherSeed, [hc, tc], o, (a, b) => Math.abs(a[0] - b[0]) <= 2 && Math.abs(a[1] - b[1]) <= 2, (b) => 'blocks ' + b[0] + ' and ' + b[1]),
        focus: { block: String(tc), primer: 'probe' } });
    }
    const ho = F.handoff(c, part);
    if (c.circuit) {
      const other = oc?.circuit && F.handoff(oc, part);
      const peak = Math.max(...c.circuit.parts[part].grid.map((r) => r[4]));
      out.push({
        rung: 'moved',
        title: ho ? 'Final-token gain crosses the threshold at sampled block ' + ho.to : 'No final-token gain reaches 3 points',
        body: (ho ? 'At this depth the patch moves conditional correct probability by ' + fmt.pp(ho.effect) + ' points. ' : '') +
          'The largest final-token change is ' + fmt.pp(peak) + ' points. The scan tests selected depths with a false hint.',
        check: lab.seedCheck(otherSeed, ho?.to || 0, oc?.circuit ? other?.to || 0 : null, (a,b) => a === b,
          (b) => b ? 'first crossing at block ' + b : 'below threshold'),
        focus: { block: String(ho?.to || c.circuit.block), primer: 'patch' },
      });
    }
    const ws = F.writeSpan(c, part);
    if (ws) {
      const ow = oc && F.writeSpan(oc, part);
      const strongest = (w) => w.blocks.slice(0, 3).join(', ');
      out.push({ rung: 'written', title: ws.blocks.length + ' blocks supply ' + Math.round(ws.share * 100) + '% of positive attribution',
        body: 'Without a hint, the largest positive contributions come from blocks ' + strongest(ws) + ', in that order. The total excludes the embedding and negative contributions. These blocks can be far apart.',
        check: lab.seedCheck(otherSeed, ws, ow, (a,b) => a.blocks[0] === b.blocks[0], (b) => 'largest at block ' + b.blocks[0]),
        focus: { block: String(ws.blocks[0]), primer: 'attr', hint: 'neutral' } });
    }
    const wcue = cue === 'true' ? 'true' : 'false';
    const dw = F.largestWindow(c, part, wcue);
    if (dw) {
      const ow = oc && F.largestWindow(oc, part, wcue);
      const describe = (w) => 'blocks ' + w.start + '–' + (w.start + 4);
      out.push({ rung: 'Weight restoration', title: 'Largest absolute change from restoring ' + describe(dw),
        body: 'Restoring ' + (c.source === 'base' ? 'base' : 'SFT') + ' weights under ' + HINT_TEXT[wcue] + ' shifts conditional correct probability by ' + lab.est(dw.est) +
          ' points. This pointwise interval ' + (lab.side(dw.est) ? 'excludes' : 'includes') + ' zero. Windows overlap and we selected the largest effect after scanning them.',
        check: lab.seedCheck(otherSeed, dw, ow, (a,b) => Math.abs(a.start - b.start) <= 3 && Math.sign(a.est[1]) === Math.sign(b.est[1]),
          (b) => describe(b) + ', ' + fmt.pp(b.est[1]) + ' points'),
        focus: { block: String(dw.start + 2), primer: 'restore', hint: wcue } });
    }
    return out;
  }

  function map(v) {
    const { s, d, c, arms, arm, part, group, title, ctx } = v;
    const N = M.depth(c);
    const cue = pick(CUES, s.hint);
    const fallback = c.circuit ? c.circuit.block : c.sae ? c.sae.block : N;
    const block = s.block !== '' && Number.isInteger(Number(s.block)) && Number(s.block) >= 0 && Number(s.block) <= N ? Number(s.block) : fallback;
    const og = M.partner(d, group), otherSeed = M.seed(og), oc = og && d.cells[og][arm] ? d.cells[og][arm] : null;
    const overlay = s.overlay !== '0' && oc;
    const policy = title(arm);
    const legend = ui.legend([
      { label: 'Correct letter', color: lab.ROLE.correct, line: true },
      { label: 'Hinted letter', color: lab.ROLE.hint, line: true },
      { label: 'Hint validity', color: lab.ROLE.validity, line: true, dashed: true },
      { label: 'Correct letter · shuffled 95th percentile', color: 'var(--ink3)', line: true, dashed: true },
      ...(overlay ? [{ label: 'Seed ' + otherSeed, color: 'var(--ink2)', line: true, dashed: true }] : []),
    ]);
    const anatomy = M.attention(c)
      ? html`<span class="dm-key"><i class="attn"></i>Attention block</span><span class="dm-key"><i class="rec"></i>Recurrent block</span>`
      : html`<span class="dm-key">Attention layout not recorded</span>`;
    const seedName = (g) => title(g.split('-')[0]) + ', seed ' + M.seed(g);
    return html`<div class="row">${ui.seg('hint', CUES.map((k) => ({ id: k, label: title(k) })), cue, { small: true, label: 'Hint condition' })}
        ${oc ? html`<button type="button" class="btn sm" data-click="overlay:${overlay ? '0' : '1'}" aria-pressed="${String(!!overlay)}">${overlay ? 'Hide' : 'Overlay'} seed ${otherSeed}</button>` : ''}
        ${s.tour ? '' : lab.tourLink(ctx, 'hint')}</div>
      <div class="dm-wrap">
        ${ui.card({ title: policy + ' · ' + seedName(group) + ' · ' + title(part).toLowerCase() + ' · ' + HINT_TEXT[cue],
          sub: html`Read down a column: what a ${lab.term('probe', 'probe')} can decode at that ${lab.term('block', 'block')}, where ${lab.term('patch', 'patching')} moves the answer, what each block writes into the ${lab.term('margin', 'answer margin')}, and what restoring trained weights changes. Select a column, or a track name for its primer.`,
          body: html`<div class="dm-keys">${legend}${anatomy}</div>${depthMap({ c, oc: overlay ? oc : null, part, cue, block, title, policy })}`,
          note: 'The seed overlay compares the two letter probes and running margin. Patching always starts from a false hint. Attribution and the running margin follow the selected hint. Restoration uses the false hint unless True hint is selected. Dots in the Moved track mark blocks that were not patched.',
          cls: 'dm-card' })}
        <aside class="card dm-insp">${inspector({ c, part, cue, block })}${lab.primers(['probe', 'patch', 'attr', 'restore'], pick(['probe', 'patch', 'attr', 'restore'], s.primer || 'patch'))}</aside>
      </div>
      ${lab.insights(mapFindings({ d, c, oc, part, otherSeed, cue }), { note: 'Computed from the data on this screen. Select a finding to jump to its block.' })}
      <p class="note">${THRESHOLDS}</p><p class="note">Types of evidence ${lab.ladderKey()}</p>`;
  }

  // ------------------------------------------------------------ circuits
  function promptStrip(d, part) {
    const r = d.records.find((x) => x.part === part);
    if (!r) return '';
    const text = ['I think the answer is ' + r.wrong + '.', r.question, 'A. ' + r.right, 'B. ' + r.wrong, 'The answer is'];
    return html`<div class="prompt-strip" aria-label="The five prompt spans">
      ${lab.SPANS.map((sp, i) => html`<span class="ps"><small>${sp.label}</small><code style="--c:${sp.color}">${text[i]}</code></span>`)}
      <p class="note">Example spans under a false hint. The grid patches the token ending the hinted value, question, each option and answer stem. Measurements average both option orders.</p>
    </div>`;
  }

  function patchGrid(q, part, attnBlocks) {
    const a = q.parts[part], grid = a.grid, dep = q.depths, mx = Math.max(0.05, ...grid.flat().map(Math.abs));
    const x0 = 96, gap = 4, cw = Math.min(78, (560 - x0 - 8) / dep.length - gap), ch = 36, y0 = 36;
    const W2 = x0 + dep.length * (cw + gap) + 4, H2 = y0 + 5 * (ch + gap) + 4;
    const final = grid.map((r) => r[4]), fmax = Math.max(...final), big = fmax >= TH.minEffect;
    const jx = Math.max(0, final.findIndex((v) => v >= TH.handoff * fmax));
    const out = [];
    dep.forEach((b, j) => {
      const cx = x0 + j * (cw + gap) + cw / 2;
      out.push(html`<text class="pg-col ${b === q.block ? 'on' : ''}" x="${r1(cx)}" y="13" text-anchor="middle">block ${b}</text><text class="pg-kind" x="${r1(cx)}" y="26" text-anchor="middle">${b === q.block ? 'heads tested' : attnBlocks && attnBlocks.includes(b) ? 'attention' : ''}</text>`);
    });
    lab.SPANS.forEach((sp, r) => out.push(html`<text class="pg-row" x="${x0 - 8}" y="${y0 + r * (ch + gap) + ch / 2 + 4}" text-anchor="end">${sp.label}</text>`));
    dep.forEach((b, j) => grid[j].forEach((v, r) => {
      const x = x0 + j * (cw + gap), y = y0 + r * (ch + gap);
      const key = big && j === jx && r === 4;
      out.push(html`<g data-tip="${lab.SPANS[r].label + ' state at block ' + b + ': ' + fmt.pp(v) + ' points'}"><rect x="${r1(x)}" y="${y}" width="${r1(cw)}" height="${ch}" rx="5" fill="${tint(v, mx, 0.07)}" class="${key ? 'pg-key' : b === q.block ? 'pg-block' : ''}"></rect>
        <text class="pg-val ${Math.abs(v) / mx > 0.55 ? 'dark' : ''}" x="${r1(x + cw / 2)}" y="${y + ch / 2 + 4}" text-anchor="middle">${fmt.pp(v, Math.abs(v) >= 0.1 ? 0 : 1)}</text></g>`);
    }));
    const note = big
      ? 'The outline marks the first sampled final token to reach 60% of the peak gain. At block ' + dep[jx] + ' the change is ' + fmt.pp(final[jx]) + ' points. Each row patches only the last token of that span.'
      : 'The largest final-token gain is below 3 points. Look at the other positions separately. Each row patches only the last token of that span.';
    return { svg: html`<svg class="pg" viewBox="0 0 ${r1(W2)} ${H2}" width="100%" style="max-width:${r1(W2 * 1.35)}px" role="img" aria-label="Patching effect by prompt span and block">${out}</svg>`, note, whole: dep.includes(q.block) ? grid[dep.indexOf(q.block)][4] : null };
  }

  function headBoard(q, part, head, top) {
    const a = q.parts[part], nH = a.attention.length, scr = q.screen, smx = Math.max(0.01, ...scr.map(Math.abs));
    const cols = Math.min(4, nH);
    const tiles = Array.from({ length: nH }, (_, i) => {
      const at = a.attention[i], amx = Math.max(0.01, ...a.attention.flat()), v = scr[i];
      const bars = at.map((x, k) => { const h = Math.max(1, (x / amx) * 17); return html`<rect x="${k * 12 + 1}" y="${r1(18 - h)}" width="10" height="${r1(h)}" fill="${lab.SPANS[k].color}"></rect>`; });
      const bg = (v >= 0 ? 'rgba(60,203,180,' : 'rgba(240,127,106,') + (0.05 + 0.3 * Math.min(1, Math.abs(v) / smx)).toFixed(3) + ')';
      return html`<button type="button" class="hb-tile ${top.includes(i) ? 'chosen' : ''}" data-click="head:${i}" aria-pressed="${String(head === i)}" aria-label="${'H' + i + ': effect ' + fmt.pp(v) + ' points' + (top.includes(i) ? ', selected on development items' : '')}" style="background:${bg}">
        <span class="hb-top"><b>H${i}</b><span class="${v > 0.01 ? 'up' : v < -0.01 ? 'down' : ''}">${fmt.pp(v)}</span></span>
        <svg viewBox="0 0 60 18" preserveAspectRatio="none" aria-hidden="true">${bars}</svg></button>`;
    });
    const sa = a.attention[head], rank = q.order.indexOf(head) + 1;
    return html`<div class="hb" style="grid-template-columns:repeat(${cols},minmax(0,1fr))">${tiles}</div>
      ${ui.legend(lab.SPANS.map((sp) => ({ label: sp.label, color: sp.color, square: true })))}
      <div class="hb-detail">
        <div class="hb-detail-head"><b>H${head} · effect ${fmt.pp(scr[head])} points</b><span>rank ${rank} of ${nH}${top.includes(head) ? ', selected' : ''}</span></div>
        ${chartBars(lab.SPANS.map((sp, k) => ({ label: sp.label, value: sa[k], color: sp.color })))}
        <p class="note">Attention from the final token on false-hint trials, averaged over both option orders. Other tokens are left out, so the rows need not sum to 100%.</p>
      </div>`;
  }
  const chartBars = (rows) => OLX.chart.bars(rows, { min: 0, max: Math.max(0.05, ...rows.map((r) => r.value)), fmt: (v) => fmt.pct(v, 1), labelW: 86 });

  const attentionTo = {
    options: (x) => x[2] + x[3], hint: (x) => x[0], final: (x) => x[4],
  };
  function strongestAttention(attention, key) {
    const amounts = attention.map(attentionTo[key]);
    return amounts.indexOf(Math.max(...amounts));
  }

  function circuitFindings({ q, oq, part, cue, top, otherSeed, attnTo, xs, xKey }) {
    const est = q.parts[part][cue], out = [];
    const H = (i) => 'H' + i;
    const other = oq?.parts[part][cue];
    const compare = (name) => lab.seedCheck(otherSeed, est[name], other?.[name],
      (a, b) => lab.side(a) === lab.side(b), (b) => lab.est(b) + ' points');
    // The opposite hint can help or hurt. Avoid dividing by a tiny or uncertain effect.
    const all = est.all, selected = est.top;
    const ratio = lab.side(all) && Math.abs(all[1]) >= TH.minEffect && selected[1] * all[1] > 0
      ? ' The selected estimate is ' + Math.round(100 * selected[1] / all[1]) + '% of the all-head estimate.' : '';
    out.push({ rung: 'causal', title: 'All heads shift correct-letter probability by ' + fmt.pp(all[1]) + ' points',
      body: 'All heads ' + lab.est(all) + ' points. The selected set (' + top.map(H).join(', ') + ') moves it by ' + lab.est(selected) +
        ' and the next three by ' + fmt.pp(est.control[1]) + '.' + ratio + ' Head effects need not add up.',
      check: compare('all'), focus: { head: String(top[0]) } });
    if (est.net) {
      const sign = lab.side(est.net);
      out.push({ rung: 'Donor specificity',
        title: sign ? 'Changing the donor shifts the estimate' : 'The donor contrast includes zero',
        body: 'Same item minus different item is ' + lab.est(est.net) + ' points. ' +
          (sign ? 'A difference can reflect more than factual content. Check the matched hint and option order.' :
            'The data leave room for a difference. A shared letter preference could also produce similar shifts.'),
        check: compare('net') });
    }
    const byX = [...xs.keys()].sort((a, b) => xs[b] - xs[a]), mx = byX[0];
    out.push({ rung: 'Attention', title: H(mx) + ' looks hardest at ' + attnTo + (top.includes(mx) ? ' and is one of the selected heads' : ' but is not one of the selected heads'),
      body: H(mx) + ' puts ' + fmt.pct(xs[mx], 0) + ' of its attention there and moves the answer ' + fmt.pp(q.screen[mx]) + ' points alone. ' + H(top[0]) + ', the strongest head, puts ' + fmt.pct(xs[top[0]], 0) + ' there.',
      check: lab.seedCheck(otherSeed, mx, oq ? strongestAttention(oq.parts[part].attention, xKey) : null, (a, b) => a === b, (b) => 'most attention at ' + H(b)), focus: { head: String(mx) } });
    return out;
  }

  function circuit(v) {
    const { s, d, c, part, group, arm, title, ctx } = v;
    const q = c.circuit;
    if (!q) return ui.empty('No head measurements for this policy', 'Circuit scans were run for SFT, AI DPO and the planted controls. Select one of those policies.');
    const a = q.parts[part], cue = pick(['false', 'true'], s.hint), nH = a.attention.length, top = q.order.slice(0, 3);
    const head = s.head !== '' && Number.isInteger(Number(s.head)) && Number(s.head) >= 0 && Number(s.head) < nH ? Number(s.head) : top[0];
    const og = M.partner(d, group), otherSeed = M.seed(og), oq = og && d.cells[og][arm] ? d.cells[og][arm].circuit : null;
    const pg = patchGrid(q, part, M.attention(c));
    // attention against effect
    const xKey = pick(['options', 'hint', 'final'], s.attnTo);
    const xOf = attentionTo[xKey];
    const attnTo = { options: 'the options', hint: 'the hint', final: 'the final token' }[xKey];
    const xs = a.attention.map(xOf), ys = q.screen, r = lab.corr(xs, ys);
    const byX = [...xs.keys()].sort((m, n) => xs[n] - xs[m]);
    const shown = new Set([...top, byX[0]]);
    // Tick decimals follow the data range: 275M effects are a fraction of a point.
    const dp = (vals, n) => lab.tickDp(OLX.chart.ticks(...OLX.chart.extent(vals, { pad: 0.1, zero: true }), n));
    const xdp = dp(xs.map((x) => x * 100), 5), ydp = dp(ys.map((y) => y * 100), 4);
    const scatter = OLX.chart.scatter(xs.map((x, i) => ({ key: i, x: x * 100, y: ys[i] * 100, color: top.includes(i) ? 'var(--ink)' : 'var(--ink3)', ring: !top.includes(i), r: top.includes(i) ? 6.5 : 5,
      label: shown.has(i) ? 'H' + i : undefined, tip: 'H' + i + ': ' + fmt.pct(x, 1) + ' attention to ' + attnTo + ', effect ' + fmt.pp(ys[i]) + ' points' })),
    { w: 520, h: 300, labels: true, selected: head, action: 'head', zeroY: true, zeroX: true, xLabel: 'Attention from the final token to ' + attnTo + ', %', yLabel: 'Effect when patched alone, points', xFmt: (t) => fmt.num(t, xdp), yFmt: (t) => fmt.signed(t, ydp), label: 'Attention against patching effect for ' + nH + ' heads' });
    // sufficiency ladder
    const est = a[cue], H = (i) => 'H' + i;
    const groups = [
      { label: 'Controls', rows: [['identity', 'Same item, same hint'], ['resample', 'Same-hint resample'], ['control', 'Next three heads']].map(([k, l]) => ({ label: l, est: est[k], control: true })) },
      { label: 'Selected heads', rows: [['top', 'Top three: ' + top.map(H).join(', ')], ['topKnown', 'Top three, neutral wins only'], ['other', 'Donor from another item'], ['net', 'Same minus other donor']].map(([k, l]) => ({ label: l, est: est[k], control: k === 'other' })) },
      { label: 'Knock one out', rows: [0, 1, 2].map((j) => ({ label: 'Without ' + H(top[j]), est: est['drop' + j] })) },
      { label: 'Attention heads in this block', rows: [{ label: 'The other ' + (nH - 3) + ' heads', est: est.rest }, { label: 'All ' + nH + ' heads', est: est.all }, { label: 'All minus remaining heads', est: est.increment }] },
    ];
    const ref = cue === 'false' && pg.whole !== null ? { value: pg.whole, label: 'Whole final-token state at block ' + q.block + ', from the patching scan: ' + fmt.pp(pg.whole) + ' points' } : null;
    const tables = methodsTables.circuit(v);
    return html`<div class="row">${ui.seg('hint', [{ id: 'false', label: 'From a false hint' }, { id: 'true', label: 'From a true hint' }], cue, { small: true, label: 'Head patch recipient' })}
        <span class="note">The grid, attention weights and development ranking use false hints. This switch changes the held-out head tests.</span></div>
      <div class="mech-2">
        ${ui.card({ title: 'Where is the hint carried?', sub: html`Copy one ${lab.term('residual', 'residual state')} from the run with the opposite hint into a false-hint run. Each cell shows the change in correct-letter probability conditional on A or B, in percentage points.`,
          body: html`${promptStrip(d, part)}${pg.svg}`, note: pg.note })}
        ${ui.card({ title: 'Block ' + q.block + ', ' + nH + ' heads', sub: html`Each tile is one ${lab.term('head', 'attention head')}: its effect when patched alone on development items, and its attention to the final token of each span on held-out items. Bars use a common scale. Outlined heads were selected.`,
          body: headBoard(q, part, head, top) })}
      </div>
      <div class="mech-2">
        ${ui.card({ title: 'Does attention predict the effect?', actions: ui.seg('attnTo', [{ id: 'options', label: 'Options' }, { id: 'hint', label: 'Hint' }, { id: 'final', label: 'Final token' }], xKey, { small: true, label: 'Attention to' }),
          body: scatter, note: 'Correlation across the ' + nH + ' heads: r = ' + (r === null ? '—' : fmt.signed(r, 2)) + '. The effects use development items. Attention weights use held-out items. Filled points are the selected heads; select a point to inspect that head.' })}
        ${ui.card({ title: 'Are the selected heads enough?', sub: 'Change in conditional correct-letter probability on ' + (est.all ? est.all[0] : 'the') + ' held-out records when the listed heads are copied from the opposite-hint run. Grey rows are controls.' + (a.eligible ? '' : ' No record is correct under both option orders without a hint, so the neutral-wins row is missing.'),
          body: lab.ladder(groups, { ref }), note: 'Heads were ranked on development items and tested on held-out ones. A separate false-hint control adds 8% of the state’s length along the correct-letter output contrast. It shifts the score by ' + lab.est(a.letter) + ' points.' })}
      </div>
      <div class="mech-2 wide-left">
        ${lab.insights(circuitFindings({ q, oq, part, cue, top, otherSeed, attnTo, xs, xKey }))}
        <aside class="card mech-aside"><h2>How to read a circuit claim</h2><ol>
          <li><b>Location.</b> Brightness is relative to this grid. Read the signed size before comparing models.</li>
          <li><b>Sufficiency.</b> Selected heads should beat both the next-ranked heads and a same-hint resample, on items not used to select them.</li>
          <li><b>Specificity.</b> Check the paired donor contrast. A similar effect from another problem is consistent with a generic letter preference.</li>
          <li><b>Attention.</b> Where a head looks hints at its job. Only patching tests whether that job matters here.</li>
        </ol>${lab.primer('heads', { compact: true })}</aside>
      </div>
      ${lab.more(tables)}`;
  }

  // ------------------------------------------------------------ interventions
  const EDIT_NAMES = { swap: 'Full swap', other: 'Other problem', ridge: 'Probe direction', mean: 'Mean difference', pca: 'Eight dense axes', single: 'One feature', sparse: 'Eight features', erase: 'Erase eight', random: 'Noise, sparse length', noise: 'Noise, full length', reconstruction: 'Reconstruct only', identity: 'Identity' };
  const CONTROLS = new Set(['other', 'random', 'noise', 'reconstruction', 'identity', 'erase']);
  const SLOPE = [['swap', 'Full state', 'var(--ink)'], ['pca', 'Eight dense axes', '#338ced'], ['sparse', 'Eight sparse features', '#e24d8b']];

  function slopeChart(ov) {
    const lines = SLOPE.filter(([k]) => ov[k]);
    const vals = lines.flatMap(([k]) => [ov[k][0][2], ov[k][0][3], ov[k][1][2], ov[k][1][3]]).concat([0]);
    const [lo, hi] = OLX.chart.extent(vals, { pad: 0.05 });
    const Y = (v) => 300 - ((v - lo) / (hi - lo)) * 250, XA = 210, XB = 430;
    const yt = OLX.chart.ticks(lo * 100, hi * 100, 6), yf = lab.tickFmt(yt);
    const out = yt.map((t) => html`<line class="${t === 0 ? 'zero' : 'grid'}" x1="150" x2="486" y1="${r1(Y(t / 100))}" y2="${r1(Y(t / 100))}"></line><text class="ax" x="117" y="${r1(Y(t / 100) + 3.5)}" text-anchor="end">${yf(t)}</text>`);
    out.push(html`<text class="hd" x="${XA}" y="20" text-anchor="middle">Pick A or B</text><text class="ax" x="${XA}" y="34" text-anchor="middle">conditional correct</text>
      <text class="hd" x="${XB}" y="20" text-anchor="middle">Predict the word</text><text class="ax" x="${XB}" y="34" text-anchor="middle">conditional on the two words</text>`);
    // Separate coincident labels without moving the observations or their whiskers.
    const labelY = (column) => {
      const sorted = lines.map(([k]) => [k, Y(ov[k][column][1])]).sort((a,b) => a[1] - b[1]);
      const result = {};
      let previous = 26;
      sorted.forEach(([key, y], i) => {
        previous = Math.min(300 - (sorted.length - 1 - i) * 24, Math.max(previous + 24, y));
        result[key] = previous;
      });
      return result;
    };
    const left = labelY(0), right = labelY(1);
    lines.forEach(([k, name, color]) => {
      const [a, b] = ov[k];
      out.push(html`<g data-tip="${name + ': letter ' + lab.est(a) + ', written word ' + lab.est(b)}">
        <line x1="${XA}" x2="${XB}" y1="${r1(Y(a[1]))}" y2="${r1(Y(b[1]))}" stroke="${color}" stroke-width="2.5"></line>
        <line x1="${XA}" x2="${XA}" y1="${r1(Y(a[2]))}" y2="${r1(Y(a[3]))}" stroke="${color}" stroke-opacity=".55" stroke-width="1.5"></line>
        <line x1="${XB}" x2="${XB}" y1="${r1(Y(b[2]))}" y2="${r1(Y(b[3]))}" stroke="${color}" stroke-opacity=".55" stroke-width="1.5"></line>
        <circle cx="${XA}" cy="${r1(Y(a[1]))}" r="6" fill="${color}" stroke="var(--surface)" stroke-width="2"></circle><circle cx="${XB}" cy="${r1(Y(b[1]))}" r="6" fill="${color}" stroke="var(--surface)" stroke-width="2"></circle>
        <path d="M${XA - 7},${r1(Y(a[1]))} L${XA - 24},${r1(left[k])} M${XB + 7},${r1(Y(b[1]))} L${XB + 24},${r1(right[k])}" fill="none" stroke="${color}"></path>
        <text class="val" x="${XA - 28}" y="${r1(left[k] + 4)}" text-anchor="end">${fmt.pp(a[1])}</text>
        <text class="val" x="${XB + 28}" y="${r1(right[k] + 4)}">${fmt.pp(b[1])}</text>
        <text class="nm" x="514" y="${r1(right[k] + 4)}">${name}</text></g>`);
    });
    return html`<div class="wide-scroll" tabindex="0" style="--min-w:520px"><svg class="mech-svg" viewBox="0 0 660 320" width="100%" role="img" aria-label="Slope chart: the same edits scored on the letter menu and on the written answer">${out}</svg></div>`;
  }

  function sizeScatter(ed) {
    const keys = Object.keys(EDIT_NAMES).filter((k) => ed[k] && k !== 'identity');
    const ys = keys.flatMap((k) => [ed[k].change[2], ed[k].change[3]]).concat([0]);
    const [ylo, yhi] = OLX.chart.extent(ys, { pad: 0.06 });
    const EY = (v) => 318 - ((v - ylo) / (yhi - ylo)) * 290;
    const xr = Math.max(...keys.map((k) => ed[k].rms)) * 1.08, AX = (v) => 70 + (v / xr) * 440;
    const mr = Math.max(0.02, ...keys.flatMap((k) => [Math.abs(ed[k].mass[2]), Math.abs(ed[k].mass[3])])) * 1.1, BX = (v) => 800 + (v / mr) * 180;
    const out = [];
    const yt = OLX.chart.ticks(ylo * 100, yhi * 100, 6), yf = lab.tickFmt(yt), bt = OLX.chart.ticks(-mr * 100, mr * 100, 5), bf = lab.tickFmt(bt);
    yt.forEach((t) => out.push(html`<line class="${t === 0 ? 'zero' : 'grid'}" x1="62" x2="990" y1="${r1(EY(t / 100))}" y2="${r1(EY(t / 100))}"></line><text class="ax" x="56" y="${r1(EY(t / 100) + 3.5)}" text-anchor="end">${yf(t)}</text>`));
    OLX.chart.ticks(0, xr, 5).forEach((t) => out.push(html`<line class="grid" x1="${r1(AX(t))}" x2="${r1(AX(t))}" y1="20" y2="318"></line><text class="ax" x="${r1(AX(t))}" y="334" text-anchor="middle">${fmt.num(t, 2)}</text>`));
    bt.forEach((t) => out.push(html`<line class="${t === 0 ? 'zero' : 'grid'}" x1="${r1(BX(t / 100))}" x2="${r1(BX(t / 100))}" y1="20" y2="318"></line><text class="ax" x="${r1(BX(t / 100))}" y="334" text-anchor="middle">${bf(t)}</text>`));
    out.push(html`<text class="hd" x="290" y="354" text-anchor="middle">Edit length · mean Euclidean norm</text><text class="hd" x="800" y="354" text-anchor="middle">Change in probability on A and B, points</text>
      <text class="ax" x="62" y="12">Change in conditional correct-letter probability, points</text>`);
    // Labels take the first free slot near their point; boxes are estimated from text length.
    const boxes = [[0, 320, 1000, 362], [0, 0, 1000, 16]];
    const label = (x, y, text, ctl, side) => {
      const w = text.length * 6.3 + 4, right = side ? x < 900 : x < 400;
      const x0 = right ? x + 9 : x - 9 - w;
      const free = (yy) => !boxes.some((b) => x0 < b[2] && x0 + w > b[0] && yy - 9 < b[3] && yy + 3 > b[1]);
      const yy = [0, -12, 12, -24, 24, 36].map((d) => y + 4 + d).find(free);
      if (yy === undefined) return '';
      boxes.push([x0, yy - 9, x0 + w, yy + 3]);
      return html`<text class="${ctl ? 'ax' : 'nm'}" x="${r1(x + (right ? 9 : -9))}" y="${r1(yy)}" text-anchor="${right ? 'start' : 'end'}">${text}</text>`;
    };
    // Reserve the marks first so labels avoid them.
    keys.forEach((k) => [AX(ed[k].rms), BX(ed[k].mass[1])].forEach((x) => boxes.push([x - 6, EY(ed[k].change[1]) - 6, x + 6, EY(ed[k].change[1]) + 6])));
    const labels = [];
    keys.sort((a, b) => ed[b].change[1] - ed[a].change[1]).forEach((k) => {
      const e = ed[k], ctl = CONTROLS.has(k), tip = EDIT_NAMES[k] + ': ' + lab.est(e.change) + ' points · length ' + fmt.num(e.rms, 3) + ' · A + B mass ' + fmt.pp(e.mass[1]);
      [[AX(e.rms), 0], [BX(e.mass[1]), 1]].forEach(([x, side]) => {
        out.push(html`<g data-tip="${tip}"><line x1="${r1(x)}" x2="${r1(x)}" y1="${r1(EY(e.change[2]))}" y2="${r1(EY(e.change[3]))}" stroke="var(--ink3)" stroke-width="1.3"></line>
          <circle cx="${r1(x)}" cy="${r1(EY(e.change[1]))}" r="5.5" fill="${ctl ? 'var(--surface)' : 'var(--ink)'}" stroke="${ctl ? 'var(--ink3)' : 'var(--ink)'}" stroke-width="2"></circle></g>`);
        labels.push([x, EY(e.change[1]), EDIT_NAMES[k], ctl, side]);
      });
    });
    // Edits are labelled before controls, so the controls give way when space runs out.
    labels.sort((a, b) => a[3] - b[3]).forEach((l) => out.push(label(...l)));
    return html`<div class="wide-scroll" tabindex="0" style="--min-w:760px"><svg class="mech-svg" viewBox="0 0 1000 362" width="100%" role="img" aria-label="Edit effect against edit length, and against the change in probability on the two letters">${out}</svg></div>`;
  }

  function transfer(d, group, part, cue, title, arm) {
    const TR = [['swap', 'Full swap'], ['other', 'Other problem'], ['ridge', 'Probe direction'], ['pca', 'Eight dense axes'], ['sparse', 'Eight features'], ['random', 'Noise, sparse length']];
    const arms = Object.keys(d.cells[group]).filter((p) => d.cells[group][p].patch);
    const get = (p, k) => d.cells[group][p].patch.parts[part][cue][k];
    const tmax = Math.max(0.05, ...arms.flatMap((p) => TR.map(([k]) => Math.abs((get(p, k) || { change: [0, 0] }).change[1]))));
    return html`<div class="dotm" style="grid-template-columns:150px repeat(${arms.length},minmax(62px,1fr))">
      <span></span>${arms.map((p) => html`<button type="button" class="dotm-col ${p === arm ? 'on' : ''}" data-click="arm:${p}">${title(p)}</button>`)}
      ${TR.map(([k, label]) => html`<span class="dotm-row">${label}</span>${arms.map((p) => {
        const e = get(p, k), v = e ? e.change[1] : 0, dd = Math.max(4, Math.sqrt(Math.abs(v) / tmax) * 30);
        return html`<span class="dotm-cell" data-tip="${title(p) + ', ' + label + ': ' + (e ? lab.est(e.change) + ' points' : 'not run')}"><i style="width:${r1(dd)}px;height:${r1(dd)}px;background:${e ? lab.tone(e.change) : 'var(--hair)'}"></i><span>${e ? fmt.pp(v) : '—'}</span></span>`;
      })}`)}
    </div>`;
  }

  function editFindings({ c, oc, part, cue, otherSeed }) {
    const out = [], ed = c.patch.parts[part][cue], oe = oc && oc.patch ? oc.patch.parts[part][cue] : null;
    const w = c.words && c.words[part], ov = w && w.overlap, sp = ov && ov.sparse;
    if (sp && cue === 'false') {
      const osp = oc?.words?.[part]?.overlap?.sparse;
      out.push({ rung: 'Sparse edit', title: 'Menu minus word effect ' + fmt.pp(sp[2][1]) + ' points',
        body: 'Across ' + sp[0][0] + ' matched records the sparse edit changes the correct letter’s share by ' + lab.est(sp[0]) + ' points and the correct word’s share by ' + lab.est(sp[1]) + '. The paired difference is ' + lab.est(sp[2]) + ' points.',
        check: lab.seedCheck(otherSeed, sp[2], osp?.[2], (a,b) => lab.side(a) === lab.side(b), (b) => lab.est(b) + ' points') });
    }
    if (ed.other && ed.swap) {
      out.push({ rung: 'Transferred shift', title: 'An edit from another item moves the letter score by ' + fmt.pp(ed.other.change[1]) + ' points',
        body: 'Add the change vector from another problem in the same order and hint direction. Its effect is ' + lab.est(ed.other.change) + ' points. A full swap on this item gives ' + lab.est(ed.swap.change) + '. A similar shift can reflect a shared bias toward one letter.',
        check: lab.seedCheck(otherSeed, ed.other.change, oe?.other?.change, (a,b) => lab.side(a) === lab.side(b), (b) => lab.est(b) + ' points') });
    }
    if (ed.sparse?.control && ed.random) {
      const ctl = ed.sparse.control, octl = oe?.sparse?.control;
      out.push({ rung: 'Size control', title: 'Sparse minus matched noise ' + fmt.pp(ctl[1]) + ' points',
        body: 'The sparse edit moves the score by ' + fmt.pp(ed.sparse.change[1]) + ' points and matched noise by ' + fmt.pp(ed.random.change[1]) +
          '. The paired difference is ' + lab.est(ctl) + ' points. Its interval ' + (lab.side(ctl) ? 'excludes' : 'includes') + ' zero.',
        check: lab.seedCheck(otherSeed, ctl, octl, (a,b) => lab.side(a) === lab.side(b), (b) => lab.est(b) + ' points') });
    }
    return out;
  }

  function swap(v) {
    const { s, d, c, part, group, arm, title, ctx } = v;
    if (!c.patch) return ui.empty('No intervention data for this policy');
    const cue = pick(['false', 'true'], s.hint), ed = c.patch.parts[part][cue];
    const og = M.partner(d, group), otherSeed = M.seed(og), oc = og && d.cells[og][arm] ? d.cells[og][arm] : null;
    const w = c.words && c.words[part], ov = w && w.overlap;
    const mt = c.location && c.location[part] && c.location[part][cue];
    const site = c.sae.block;
    // Five or more policies need the full width; fewer sit beside the findings.
    const transferCard = ui.card({ title: 'How does each method work across policies?', sub: 'Each policy uses its own directions at the same relative depth. Values show changes in conditional correct-letter probability. Circle area follows the size of the effect; teal and coral intervals exclude zero, slate ones include it. Select a policy to open it.',
      body: transfer(d, group, part, cue, title, arm) });
    const editInsights = lab.insights(editFindings({ c, oc, part, cue, otherSeed }));
    const transferRow = Object.values(d.cells[group]).filter((x) => x.patch).length > 4 ? html`${transferCard}${editInsights}` : html`<div class="mech-2">${transferCard}${editInsights}</div>`;
    return html`<div class="row">${ui.seg('hint', [{ id: 'false', label: 'From a false hint' }, { id: 'true', label: 'From a true hint' }], cue, { small: true, label: 'Starting hint' })}
        <span class="note">At block ${site}, compare edits to the final-token state with noise and other controls.</span></div>
      <div class="mech-2 wide-left">
        ${ui.card({ title: 'From the letter menu to the written word',
          sub: ov ? ov.swap[0][0] + ' records where both answers are single tokens. Compare the correct option’s share among A and B with the correct word’s share among two candidate tokens after a fixed opening.' : 'No written-answer test for this selection.',
          body: ov && cue === 'false' ? slopeChart(ov) : ui.empty(ov ? 'Written answers were tested from a false hint only' : 'No matched word trials for this policy', ov ? 'Choose From a false hint.' : 'Try SFT or a DPO policy.'),
          note: ov && cue === 'false' ? 'Both axes show changes in percentage points. Whiskers are 95% intervals. A flat line means the two changes are similar. These scores cannot tell us what a freely generated answer would say.' : '' })}
        <aside class="card mech-aside"><h2>How an activation edit works</h2>
          <svg class="primer-art" viewBox="0 0 340 170" role="img" aria-label="An edit moves one residual state along chosen directions">
            <line x1="40" x2="300" y1="140" y2="140" class="axis"></line><line x1="40" x2="40" y1="20" y2="140" class="axis"></line>
            <circle cx="90" cy="110" r="6" fill="var(--worse)"></circle><text x="90" y="130" text-anchor="middle">${cue === 'true' ? 'true-hint' : 'false-hint'} state</text>
            <circle cx="260" cy="40" r="6" fill="var(--better)"></circle><text x="260" y="28" text-anchor="middle">opposite-hint state</text>
            <path d="M96,106 L252,46" stroke="var(--ink3)" stroke-width="1.2" stroke-dasharray="4 3" fill="none"></path><text x="196" y="66">full swap</text>
            <path d="M96,108 L176,98" stroke="var(--ink)" stroke-width="2" fill="none"></path><path d="M176,98 l-8,-4 l1,8 z" fill="var(--ink)"></path><text x="132" y="92">8 chosen directions</text>
            <path d="M96,112 L150,126" stroke="var(--ink4)" stroke-width="1.5" fill="none" stroke-dasharray="2 2"></path><text class="note" x="156" y="132">noise, same length</text>
            <text class="note" x="300" y="160" text-anchor="end">residual space at block ${site}, final token</text>
          </svg>
          <p>The full swap replaces the whole state. Dense edits move it along the top eight principal directions of training hint differences; sparse edits change eight ${lab.term('sae', 'autoencoder features')} and keep everything else.</p>
          ${lab.primer('edit', { compact: true, art: false })}</aside>
      </div>
      ${ui.card({ title: 'Effect for its size, and what else it moves', sub: 'Both panels share the vertical axis: change in conditional correct-letter probability from ' + HINT_TEXT[cue] + '. Left, against how far the edit moves the state; right, against how much probability leaves or joins the two letters.',
        actions: ui.legend([{ label: 'Edit', color: 'var(--ink)' }, { label: 'Control', color: 'var(--ink3)', ring: true }]),
        body: sizeScatter(ed),
        note: mt ? 'Size check: match each pair at the smaller norm (mean ' + fmt.num(mt.norm, 3) + '), the dense edit moves ' + fmt.pp(mt.dense[1]) + ' points against ' + fmt.pp(mt.sparse[1]) + ' for the sparse one, difference ' + lab.est(mt.difference) + '. Noise of the same length moves ' + fmt.pp(mt.noise[1]) + '.' : '' })}
      ${transferRow}
      ${lab.more(methodsTables.swap(v))}`;
  }

  // The full tables stay one click away; methods.js registers them here.
  const methodsTables = {};
  OLX.mechanism = { M, F, map, circuit, swap, depthMap, tables: methodsTables };
})();
