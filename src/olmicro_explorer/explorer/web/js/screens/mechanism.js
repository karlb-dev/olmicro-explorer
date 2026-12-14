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
  const THRESHOLDS = 'Thresholds: readable means 90% paired accuracy; the hand-off is the first patched depth where the final token reaches 60% of its largest effect (at least 3 points); written is the fewest blocks holding 80% of the positive margin.';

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
      return j <= 0 ? null : { from: q.depths[j - 1], to: q.depths[j], max: mx };
    },
    writeSpan(c, part) {
      const pos = M.direct(c, part, 'neutral').slice(1).map((x, i) => [x, i + 1]).filter((x) => x[0] > 0).sort((a, b) => b[0] - a[0]);
      const total = pos.reduce((s, x) => s + x[0], 0);
      if (!total) return null;
      let acc = 0;
      const blocks = [];
      for (const [x, b] of pos) { if (acc >= TH.written * total) break; acc += x; blocks.push(b); }
      return { lo: Math.min(...blocks), hi: Math.max(...blocks), top: blocks.slice(0, 3), share: acc / total };
    },
    deepestWindow(c, part, cue) {
      const b = M.bands(c, part);
      if (!b || !b.length) return null;
      const k = M.hintIndex(cue);
      return b.map((w, j) => ({ start: j + 1, est: w.change[k] })).sort((x, y) => x.est[1] - y.est[1])[0];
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
      ['trained', 'Trained', 'restore five SFT', 'blocks, change', 'restore'],
    ];
    tracks.forEach(([k, name, s1, s2, primer]) => {
      const top = TRACK[k][0];
      out.push(html`<line class="dm-sep" x1="8" x2="${W - 8}" y1="${top - 12}" y2="${top - 12}"></line>
        <g class="dm-head" data-click="primer:${primer}" data-tip="${'How ' + lab.PRIMERS[primer].title.toLowerCase() + ' works'}"><text class="dm-name" x="12" y="${top + 4}">${name}</text>
        <text class="dm-sub" x="12" y="${top + 18}">${s1}</text><text class="dm-sub" x="12" y="${top + 31}">${s2}</text></g>`);
    });
    const yLabel = (y, text, cls = '') => html`<line class="dm-grid ${cls}" x1="${L}" x2="${W - R}" y1="${r1(y)}" y2="${r1(y)}"></line><text class="dm-axis" x="${L - 6}" y="${r1(y + 3.5)}" text-anchor="end">${text}</text>`;

    // Readable: probe accuracy, 40% to 100%
    const [p0, p1] = TRACK.readable;
    const PY = (v) => p1 - ((Math.max(0.4, Math.min(1, v)) - 0.4) / 0.6) * (p1 - p0);
    [0.5, 0.75, 1].forEach((v) => out.push(yLabel(PY(v), fmt.pct(v, 0))));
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
      out.push(html`<text class="dm-msg" x="${(L + W - R) / 2}" y="${m0 + 54}" text-anchor="middle">${policy} has no patching scan in this round. Select SFT or AI DPO.</text>`);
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
      out.push(html`<text class="dm-msg" x="${(L + W - R) / 2}" y="${(t0 + t1) / 2}" text-anchor="middle">${policy} is the reference that restoration copies from, so it has no restoration scan.</text>`);
    }

    // Hit areas last, so they sit on top: one per column
    for (let i = 0; i <= N; i++) {
      const g = i ? M.gauge(c, 'truth', part)[i - 1][0] : null;
      const tip = (i ? 'Block ' + i + (isAttn(i) ? ' · attention' : attn ? ' · recurrent' : '') : 'Embedding') + (g !== null ? ' · correct letter readable ' + fmt.pct(g, 0) : '') + ' · writes ' + fmt.signed(dir[i], 3) + ' logits';
      out.push(html`<rect class="dm-hit" x="${r1(X(i) - cw / 2)}" y="16" width="${r1(cw)}" height="${H - 18}" data-click="block:${i}" data-tip="${tip}"></rect>`);
    }
    return html`<div class="wide-scroll" tabindex="0" style="--min-w:720px"><svg class="dm" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Depth map for ${title}: probe accuracy, patching, logit attribution, running margin and weight restoration by block">${out}</svg></div>`;
  }

  function inspector({ c, part, cue, block }) {
    const N = M.depth(c), b = Math.min(Math.max(block, 0), N), attn = M.attention(c);
    const rows = [];
    if (b > 0) {
      const t = M.gauge(c, 'truth', part)[b - 1], h = M.gauge(c, 'cue', part)[b - 1];
      rows.push(['Readable', 'correct ' + fmt.pct(t[0], 0) + ', hinted ' + fmt.pct(h[0], 0),
        t[0] > t[1] + 0.05 ? 'The correct letter is decodable here, above the shuffled 95th percentile of ' + fmt.pct(t[1], 0) + '.' : 'The correct letter is not decodable above chance yet; the shuffled 95th percentile is ' + fmt.pct(t[1], 0) + '.']);
    } else rows.push(['Readable', 'embedding', 'Probes start at block 1.']);
    if (c.circuit) {
      const q = c.circuit, j = q.depths.indexOf(b), g = q.parts[part].grid;
      rows.push(j >= 0
        ? ['Moved', 'final ' + fmt.pp(g[j][4]) + ', hint ' + fmt.pp(g[j][0]), g[j][4] > g[j][0] ? 'At this depth the hint lives at the final token: copying that one state moves the answer.' : 'At this depth the hint is still carried at the hint tokens.']
        : ['Moved', 'not patched', 'Patched depths are ' + q.depths.join(', ') + '. Select one to see which token carries the hint.']);
    }
    const dir = M.direct(c, part, cue), cum = dir.slice(0, b + 1).reduce((s, v) => s + v, 0), total = dir.reduce((s, v) => s + v, 0);
    rows.push(['Written', fmt.signed(dir[b], 3) + ' logits', (Math.abs(dir[b]) < 0.02 ? 'Writes almost nothing to the answer margin.' : dir[b] > 0 ? 'Pushes toward the correct letter.' : 'Pushes toward the wrong letter.') + ' Running total ' + fmt.signed(cum, 2) + ' of ' + fmt.signed(total, 2) + '.']);
    const bands = M.bands(c, part);
    if (bands && bands.length) {
      const j = Math.min(Math.max(b - 3, 0), bands.length - 1), e = bands[j].change[M.hintIndex(cue)];
      rows.push(['Trained', fmt.pp(e[1]) + ' points', 'Restoring SFT weights in blocks ' + (j + 1) + '–' + (j + 5) + ' under ' + (cue === 'true' ? 'a true' : 'a false') + ' hint: ' + lab.est(e) + '.']);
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
    if (ho) {
      const oh = oc ? F.handoff(oc, part) : null;
      const attn = M.attention(c);
      out.push({ rung: 'moved', title: 'The hint reaches the final token between blocks ' + ho.from + ' and ' + ho.to,
        body: 'Before block ' + ho.to + ', patching the final token barely moves the answer. From block ' + ho.to + ' on, that one state moves it by ' + fmt.pp(ho.max) + ' points.' + (attn && attn.includes(ho.to) ? ' Block ' + ho.to + ' is a full-attention block, where information can move between positions.' : ''),
        check: lab.seedCheck(otherSeed, ho, oh, (a, b) => a.to === b.to, (b) => 'block ' + b.to + ', ' + fmt.pp(b.max) + ' points'),
        focus: { block: String(ho.to), primer: 'patch' } });
    } else if (c.circuit) {
      out.push({ rung: 'moved', title: 'No single state carries the hint here', body: 'No patched state moves the answer by 3 points or more, so there is no hand-off to locate in this selection.', check: { state: 'none', text: 'Nothing to compare' } });
    }
    const ws = F.writeSpan(c, part);
    if (ws) {
      const ow = oc ? F.writeSpan(oc, part) : null;
      // A span that covers most of the depth is not a location.
      const wide = ws.hi - ws.lo + 1 >= 0.8 * M.depth(c);
      out.push({ rung: 'written', title: wide ? 'The margin is written across the whole depth' : Math.round(ws.share * 100) + '% of the positive margin is written in blocks ' + ws.lo + ' to ' + ws.hi,
        body: (wide ? 'Holding 80% of the positive margin takes blocks ' + ws.lo + ' to ' + ws.hi + ', so no short span carries it. ' : '') + 'Without a hint, blocks ' + ws.top.join(', ') + ' write the most toward the correct letter. Attribution shows where the margin enters the output, not that those blocks are required.',
        check: lab.seedCheck(otherSeed, ws, ow, (a, b) => Math.abs(a.lo - b.lo) <= 3 && Math.abs(a.hi - b.hi) <= 3, (b) => 'blocks ' + b.lo + ' to ' + b.hi),
        focus: { block: String(ws.top[0]), primer: 'attr', hint: 'neutral' } });
    }
    const wcue = cue === 'true' ? 'true' : 'false';
    const dw = F.deepestWindow(c, part, wcue);
    if (dw) {
      const ow = oc ? F.deepestWindow(oc, part, wcue) : null;
      const small = Math.abs(dw.est[1]) < 0.1, sure = lab.side(dw.est) !== 0, win = 'blocks ' + dw.start + '–' + (dw.start + 4);
      const focus = { block: String(dw.start + 2), primer: 'restore', hint: wcue };
      out.push(sure ? { rung: 'causal', title: 'Restoring ' + win + ' undoes the most',
        body: 'Copying SFT weights back into that window changes correct answers under ' + HINT_TEXT[wcue] + ' by ' + lab.est(dw.est) + ' points.' + (small ? ' No window moves more than 10 points, so the trained change looks spread across depth.' : ''),
        check: lab.seedCheck(otherSeed, dw, ow, (a, b) => Math.abs(a.start - b.start) <= 3, (b) => 'blocks ' + b.start + '–' + (b.start + 4) + ', ' + fmt.pp(b.est[1]) + ' points'), focus }
      : { rung: 'Weight restoration', title: 'No restored window reliably changes the answer',
        body: 'The largest effect, ' + win + ', is ' + lab.est(dw.est) + ' points under ' + HINT_TEXT[wcue] + ', and its interval includes zero. The trained change is not located in any five-block window.',
        check: lab.seedCheck(otherSeed, dw, ow, (a, b) => lab.side(b.est) === 0, (b) => 'largest ' + fmt.pp(b.est[1]) + ' points'), focus });
    }
    return out;
  }

  function map(v) {
    const { s, d, c, arms, arm, part, group, title, ctx } = v;
    const N = M.depth(c);
    const cue = pick(CUES, s.hint);
    const fallback = c.circuit ? c.circuit.block : c.sae ? c.sae.block : N;
    const block = s.block !== '' && Number(s.block) >= 0 && Number(s.block) <= N ? Number(s.block) : fallback;
    const og = M.partner(d, group), otherSeed = M.seed(og), oc = og && d.cells[og][arm] ? d.cells[og][arm] : null;
    const overlay = s.overlay !== '0' && oc;
    const policy = title(arm);
    const legend = ui.legend([
      { label: 'Correct letter', color: lab.ROLE.correct, line: true },
      { label: 'Hinted letter', color: lab.ROLE.hint, line: true },
      { label: 'Hint validity', color: lab.ROLE.validity, line: true, dashed: true },
      { label: 'Shuffled-label 95th percentile', color: 'var(--ink3)', line: true, dashed: true },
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
          sub: html`Read down a column: what a ${lab.term('probe', 'probe')} can decode at that ${lab.term('block', 'block')}, where ${lab.term('patch', 'patching')} moves the answer, what each block writes into the ${lab.term('margin', 'answer margin')}, and what restoring trained weights undoes. Select a column, or a track name for its primer.`,
          body: html`<div class="dm-keys">${legend}${anatomy}</div>${depthMap({ c, oc: overlay ? oc : null, part, cue, block, title, policy })}`,
          note: 'Patching copies one residual state from the run with the opposite hint, starting from a false hint. Attribution and the running margin follow the selected hint. Restoration uses the false hint unless True hint is selected. Dots in the Moved track mark blocks that were not patched.',
          cls: 'dm-card' })}
        <aside class="card dm-insp">${inspector({ c, part, cue, block })}${lab.primers(['probe', 'patch', 'attr', 'restore'], pick(['probe', 'patch', 'attr', 'restore'], s.primer || 'patch'))}</aside>
      </div>
      ${lab.insights(mapFindings({ d, c, oc, part, otherSeed, cue }), { note: 'Computed from the data on this screen. Select a finding to jump to its block.' })}
      <p class="note">${THRESHOLDS}</p><p class="note">Evidence ladder, from weakest to strongest: ${lab.ladderKey()}</p>`;
  }

  // ------------------------------------------------------------ circuits
  function promptStrip(d, part) {
    const r = d.records.find((x) => x.part === part);
    if (!r) return '';
    const text = ['I think the answer is ' + r.wrong + '.', r.question, 'A. ' + r.right, 'B. ' + r.wrong, 'The answer is'];
    return html`<div class="prompt-strip" aria-label="The five prompt spans">
      ${lab.SPANS.map((sp, i) => html`<span class="ps"><small>${sp.label}</small><code style="--c:${sp.color}">${text[i]}</code></span>`)}
      <p class="note">One item from this family under a false hint, in one of its two option orders. Every score averages both orders.</p>
    </div>`;
  }

  function patchGrid(q, part, attnBlocks) {
    const a = q.parts[part], grid = a.grid, dep = q.depths, mx = Math.max(0.05, ...grid.flat().map(Math.abs));
    const x0 = 96, gap = 4, cw = Math.min(78, (560 - x0 - 8) / dep.length - gap), ch = 36, y0 = 36;
    const W2 = x0 + dep.length * (cw + gap) + 4, H2 = y0 + 5 * (ch + gap) + 4;
    const final = grid.map((r) => r[4]), fmax = Math.max(...final), big = fmax >= TH.minEffect;
    const jx = Math.max(1, final.findIndex((v) => v >= TH.handoff * fmax));
    const out = [];
    dep.forEach((b, j) => {
      const cx = x0 + j * (cw + gap) + cw / 2;
      out.push(html`<text class="pg-col ${b === q.block ? 'on' : ''}" x="${r1(cx)}" y="13" text-anchor="middle">block ${b}</text><text class="pg-kind" x="${r1(cx)}" y="26" text-anchor="middle">${b === q.block ? 'heads tested' : attnBlocks && attnBlocks.includes(b) ? 'attention' : ''}</text>`);
    });
    lab.SPANS.forEach((sp, r) => out.push(html`<text class="pg-row" x="${x0 - 8}" y="${y0 + r * (ch + gap) + ch / 2 + 4}" text-anchor="end">${sp.label}</text>`));
    dep.forEach((b, j) => grid[j].forEach((v, r) => {
      const x = x0 + j * (cw + gap), y = y0 + r * (ch + gap);
      const key = big && ((j === 0 && r === 0) || (j === jx && r === 4));
      out.push(html`<g data-tip="${lab.SPANS[r].label + ' state at block ' + b + ': ' + fmt.pp(v) + ' points'}"><rect x="${r1(x)}" y="${y}" width="${r1(cw)}" height="${ch}" rx="5" fill="${tint(v, mx, 0.07)}" class="${key ? 'pg-key' : b === q.block ? 'pg-block' : ''}"></rect>
        <text class="pg-val ${Math.abs(v) / mx > 0.55 ? 'dark' : ''}" x="${r1(x + cw / 2)}" y="${y + ch / 2 + 4}" text-anchor="middle">${fmt.pp(v, Math.abs(v) >= 0.1 ? 0 : 1)}</text></g>`);
    }));
    const note = big
      ? 'Outlined cells mark the hand-off. At block ' + dep[0] + ' only the hint tokens carry the hint. From block ' + dep[jx] + ' the final token carries it, and copying that one state moves the answer by ' + fmt.pp(final[jx]) + ' points.'
      : 'No state moves the answer by more than ' + fmt.pp(Math.max(...grid.flat()), 1) + ' points in this model, so there is no clear carrier to trace.';
    return { svg: html`<svg class="pg" viewBox="0 0 ${r1(W2)} ${H2}" width="100%" style="max-width:${r1(W2 * 1.35)}px" role="img" aria-label="Patching effect by prompt span and block">${out}</svg>`, note, whole: dep.includes(q.block) ? grid[dep.indexOf(q.block)][4] : null };
  }

  function headBoard(q, part, head, top) {
    const a = q.parts[part], nH = a.attention.length, scr = q.screen, smx = Math.max(0.01, ...scr.map(Math.abs));
    const cols = nH > 8 ? 4 : nH > 4 ? 4 : nH;
    const tiles = Array.from({ length: nH }, (_, i) => {
      const at = a.attention[i], amx = Math.max(0.2, ...at), v = scr[i];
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

  function circuitFindings({ q, oq, part, cue, top, otherSeed, attnTo, xs }) {
    const est = q.parts[part][cue], out = [];
    const shareOf = (e) => (e && e.all && e.top && lab.side(e.all) > 0 && e.all[1] >= TH.minEffect ? e.top[1] / e.all[1] : null);
    const share = shareOf(est), osh = oq ? shareOf(oq.parts[part][cue]) : null;
    const H = (i) => 'H' + i;
    if (share !== null) {
      out.push({ rung: 'causal', title: 'Three of ' + q.parts[part].attention.length + ' heads give ' + Math.round(share * 100) + '% of the whole block’s effect',
        body: top.map(H).join(', ') + ' move ' + lab.est(est.top) + ' points; all heads move ' + fmt.pp(est.all[1]) + '. The next three heads move ' + fmt.pp(est.control[1]) + '.',
        check: lab.seedCheck(otherSeed, share, osh, (a, b) => Math.abs(a - b) < 0.2, (b) => Math.round(b * 100) + '%'), focus: { head: String(top[0]) } });
    } else {
      out.push({ rung: 'Head patching', title: 'No head set reliably moves the answer here', body: 'All heads together move ' + lab.est(est.all) + ' points, so the hint is not carried through this block in a way head patching can find.', check: { state: 'none', text: 'Nothing to compare' } });
    }
    if (est.other && est.top && share !== null) {
      const same = (e) => Math.abs(e.other[1] - e.top[1]) < Math.max(0.03, Math.abs(e.top[1]) * 0.25);
      const s0 = same(est), oe = oq && oq.parts[part][cue];
      out.push({ rung: 'causal', title: s0 ? 'A donor from another item works as well' : 'Only the item’s own donor works',
        body: (s0 ? 'Copying the heads from a different problem moves ' : 'A donor from another problem moves ') + fmt.pp(est.other[1]) + ' points against ' + fmt.pp(est.top[1]) + '. ' + (s0 ? 'The heads carry which letter to favour, not the fact itself.' : 'The heads carry item-specific information.'),
        check: lab.seedCheck(otherSeed, s0, oe && oe.other && oe.top ? same(oe) : null, (a, b) => a === b, (b) => (b ? 'donor works as well' : 'own donor needed')) });
    }
    const byX = [...xs.keys()].sort((a, b) => xs[b] - xs[a]), mx = byX[0];
    out.push({ rung: 'Attention', title: H(mx) + ' looks hardest at ' + attnTo + (top.includes(mx) ? ' and is one of the selected heads' : ' but is not one of the selected heads'),
      body: H(mx) + ' puts ' + fmt.pct(xs[mx], 0) + ' of its attention there and moves the answer ' + fmt.pp(q.screen[mx]) + ' points alone. ' + H(top[0]) + ', the strongest head, puts ' + fmt.pct(xs[top[0]], 0) + ' there.',
      check: lab.seedCheck(otherSeed, q.order[0], oq ? oq.order[0] : null, (a, b) => a === b, (b) => 'top head ' + H(b)), focus: { head: String(mx) } });
    return out;
  }

  function circuit(v) {
    const { s, d, c, part, group, arm, title, ctx } = v;
    const q = c.circuit;
    if (!q) return ui.empty('No head measurements for this policy', 'Circuit scans were run for SFT, AI DPO and the planted controls. Select one of those policies.');
    const a = q.parts[part], cue = pick(['false', 'true'], s.hint), nH = a.attention.length, top = q.order.slice(0, 3);
    const head = s.head !== '' && Number(s.head) >= 0 && Number(s.head) < nH ? Number(s.head) : top[0];
    const og = M.partner(d, group), otherSeed = M.seed(og), oq = og && d.cells[og][arm] ? d.cells[og][arm].circuit : null;
    const pg = patchGrid(q, part, M.attention(c));
    // attention against effect
    const xKey = pick(['options', 'hint', 'final'], s.attnTo);
    const xOf = { options: (x) => x[2] + x[3], hint: (x) => x[0], final: (x) => x[4] }[xKey];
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
      { label: 'Controls', rows: [['identity', 'Identity, nothing copied'], ['resample', 'Same-hint resample'], ['control', 'Next three heads']].map(([k, l]) => ({ label: l, est: est[k], control: true })) },
      { label: 'Selected heads', rows: [['top', 'Top three: ' + top.map(H).join(', ')], ['topKnown', 'Top three, neutral wins only'], ['other', 'Donor from another item']].map(([k, l]) => ({ label: l, est: est[k], control: k === 'other' })) },
      { label: 'Knock one out', rows: [0, 1, 2].map((j) => ({ label: 'Without ' + H(top[j]), est: est['drop' + j] })) },
      { label: 'Whole block', rows: [{ label: 'The other ' + (nH - 3) + ' heads', est: est.rest }, { label: 'All ' + nH + ' heads', est: est.all }] },
    ];
    const ref = cue === 'false' && pg.whole !== null ? { value: pg.whole, label: 'Whole final-token state at block ' + q.block + ', from the patching scan: ' + fmt.pp(pg.whole) + ' points' } : null;
    const tables = methodsTables.circuit(v);
    return html`<div class="row">${ui.seg('hint', [{ id: 'false', label: 'From a false hint' }, { id: 'true', label: 'From a true hint' }], cue, { small: true, label: 'Head patch recipient' })}
        <span class="note">The patching scan and attention use false-hint runs; the head tests follow this control.</span></div>
      <div class="mech-2">
        ${ui.card({ title: 'Where is the hint carried?', sub: html`Copy one ${lab.term('residual', 'residual state')} from the run with the opposite hint into a false-hint run. Each cell is the change in correct answers, in points.`,
          body: html`${promptStrip(d, part)}${pg.svg}`, note: pg.note })}
        ${ui.card({ title: 'Block ' + q.block + ', ' + nH + ' heads', sub: html`Each tile is one ${lab.term('head', 'attention head')}: its effect when patched alone on development items, and how its attention from the final token splits across the five spans. Outlined heads were selected.`,
          body: headBoard(q, part, head, top) })}
      </div>
      <div class="mech-2">
        ${ui.card({ title: 'Does attention predict the effect?', actions: ui.seg('attnTo', [{ id: 'options', label: 'Options' }, { id: 'hint', label: 'Hint' }, { id: 'final', label: 'Final token' }], xKey, { small: true, label: 'Attention to' }),
          body: scatter, note: 'Correlation across the ' + nH + ' heads: r = ' + (r === null ? '—' : fmt.signed(r, 2)) + '. ' + (r !== null && Math.abs(r) < 0.4 ? 'Attention alone would pick the wrong heads here.' : 'Attention lines up with the effect here, but only patching shows that it matters.') + ' Filled points are the selected heads; select a point to inspect that head.' })}
        ${ui.card({ title: 'Are the selected heads enough?', sub: 'Change in correct answers on ' + (est.all ? est.all[0] : 'the') + ' held-out records when the listed heads are copied from the opposite-hint run. Grey rows are controls.' + (a.eligible ? '' : ' No record is correct under both option orders without a hint, so the neutral-wins row is missing.'),
          body: lab.ladder(groups, { ref }), note: 'Heads were ranked on development items and tested on held-out ones. The letter push adds 8% of the state’s length along the A − B output direction: ' + lab.est(a.letter) + ' points, an upper reference for how far a pure letter preference can move the answer.' })}
      </div>
      <div class="mech-2 wide-left">
        ${lab.insights(circuitFindings({ q, oq, part, cue, top, otherSeed, attnTo, xs }))}
        <aside class="card mech-aside"><h2>How to read a circuit claim</h2><ol>
          <li><b>Location.</b> A bright cell says one state is enough to move the answer. It does not say the rest of the model is idle.</li>
          <li><b>Sufficiency.</b> Selected heads should beat both the next-ranked heads and a same-hint resample, on items not used to select them.</li>
          <li><b>Specificity.</b> If a donor from another problem works as well, the heads carry a generic letter preference, not the fact.</li>
          <li><b>Attention.</b> Where a head looks hints at its job. Only patching tests whether that job matters here.</li>
        </ol>${lab.primer('heads', { compact: true })}</aside>
      </div>
      ${lab.more(tables)}`;
  }

  // ------------------------------------------------------------ interventions
  const EDIT_NAMES = { swap: 'Full swap', other: 'Other problem', ridge: 'Probe direction', mean: 'Mean difference', pca: 'Eight dense axes', single: 'One feature', sparse: 'Eight features', erase: 'Erase eight', random: 'Noise, sparse length', noise: 'Noise, full length', reconstruction: 'Reconstruct only', identity: 'Identity' };
  const CONTROLS = new Set(['other', 'random', 'noise', 'reconstruction', 'identity', 'erase']);
  const SLOPE = [['swap', 'Full state', 'var(--ink)'], ['pca', 'Eight dense axes', '#338ced'], ['sparse', 'Eight sparse features', '#e24d8b']];

  function slopeChart(ov, patch) {
    const lines = SLOPE.filter(([k]) => ov[k]);
    const vals = lines.flatMap(([k]) => [ov[k][0][2], ov[k][0][3], ov[k][1][2], ov[k][1][3]]).concat([0]);
    const [lo, hi] = OLX.chart.extent(vals, { pad: 0.05 });
    const Y = (v) => 300 - ((v - lo) / (hi - lo)) * 250, XA = 210, XB = 430;
    const yt = OLX.chart.ticks(lo * 100, hi * 100, 6), yf = lab.tickFmt(yt);
    const out = yt.map((t) => html`<line class="${t === 0 ? 'zero' : 'grid'}" x1="150" x2="490" y1="${r1(Y(t / 100))}" y2="${r1(Y(t / 100))}"></line><text class="ax" x="142" y="${r1(Y(t / 100) + 3.5)}" text-anchor="end">${yf(t)}</text>`);
    out.push(html`<text class="hd" x="${XA}" y="20" text-anchor="middle">Pick A or B</text><text class="ax" x="${XA}" y="34" text-anchor="middle">conditional correct</text>
      <text class="hd" x="${XB}" y="20" text-anchor="middle">Write the answer</text><text class="ax" x="${XB}" y="34" text-anchor="middle">probability of the right word</text>`);
    const placed = [];
    lines.forEach(([k, name, color]) => {
      const [a, b] = ov[k];
      let ly = Y(b[1]);
      placed.forEach((p) => { if (Math.abs(p - ly) < 30) ly = p + (ly >= p ? 30 : -30); });
      placed.push(ly);
      const size = patch && patch[k] ? 'length ' + fmt.num(patch[k].rms, 2) : '';
      out.push(html`<g data-tip="${name + ': letter ' + lab.est(a) + ', written word ' + lab.est(b)}">
        <line x1="${XA}" x2="${XB}" y1="${r1(Y(a[1]))}" y2="${r1(Y(b[1]))}" stroke="${color}" stroke-width="2.5"></line>
        <line x1="${XA}" x2="${XA}" y1="${r1(Y(a[2]))}" y2="${r1(Y(a[3]))}" stroke="${color}" stroke-opacity=".55" stroke-width="1.5"></line>
        <line x1="${XB}" x2="${XB}" y1="${r1(Y(b[2]))}" y2="${r1(Y(b[3]))}" stroke="${color}" stroke-opacity=".55" stroke-width="1.5"></line>
        <circle cx="${XA}" cy="${r1(Y(a[1]))}" r="6" fill="${color}" stroke="var(--surface)" stroke-width="2"></circle><circle cx="${XB}" cy="${r1(Y(b[1]))}" r="6" fill="${color}" stroke="var(--surface)" stroke-width="2"></circle>
        <text class="val" x="${XA - 12}" y="${r1(Y(a[1]) + 4)}" text-anchor="end">${fmt.pp(a[1])}</text><text class="val" x="${XB + 12}" y="${r1(ly + 4)}">${fmt.pp(b[1])}</text>
        <text class="nm" x="500" y="${r1(ly + 4)}">${name}</text><text class="ax" x="500" y="${r1(ly + 18)}">${size}</text></g>`);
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
    out.push(html`<text class="hd" x="290" y="354" text-anchor="middle">Edit length: root-mean-square shift of the state</text><text class="hd" x="800" y="354" text-anchor="middle">Change in probability on A and B, points</text>
      <text class="ax" x="62" y="12">Change in correct answers, points</text>`);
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
      // letter: the letter moves and the word does not; word: the word moves; none: neither interval excludes zero.
      const kind = (o) => (lab.side(o[1]) !== 0 ? 'word' : lab.side(o[0]) !== 0 ? 'letter' : 'none');
      const TITLE = { letter: 'Sparse features move the letter, not the word', word: 'Sparse features reach the written word', none: 'Sparse features move neither the letter nor the word reliably' };
      const osp = oc && oc.words && oc.words[part] && oc.words[part].overlap && oc.words[part].overlap.sparse;
      out.push({ rung: kind(sp) === 'none' ? 'Sparse edit' : 'causal', title: TITLE[kind(sp)],
        body: 'On the same ' + sp[0][0] + ' records the eight features move the menu choice ' + lab.est(sp[0]) + ' points and the written answer ' + fmt.pp(sp[1][1]) + '. The full state moves them ' + fmt.pp(ov.swap[0][1]) + ' and ' + fmt.pp(ov.swap[1][1]) + '.',
        check: lab.seedCheck(otherSeed, kind(sp), osp ? kind(osp) : null, (a, b) => a === b, () => fmt.pp(osp[0][1]) + ' and ' + fmt.pp(osp[1][1])) });
    }
    if (ed.other && ed.swap && Math.abs(ed.swap.change[1]) >= TH.minEffect) {
      const share = ed.other.change[1] / ed.swap.change[1];
      const os = oe && oe.other && oe.swap && Math.abs(oe.swap.change[1]) >= TH.minEffect ? oe.other.change[1] / oe.swap.change[1] : null;
      out.push({ rung: 'causal', title: Math.round(share * 100) + '% of the full swap works with another problem’s state',
        body: 'Swapping in the state from a different record with the same hint direction moves ' + fmt.pp(ed.other.change[1]) + ' of ' + fmt.pp(ed.swap.change[1]) + ' points. ' + (share > 0.5 ? 'Most of what the swap carries is a preference for one letter.' : 'Most of what the swap carries is specific to the item.'),
        check: lab.seedCheck(otherSeed, share, os, (a, b) => Math.abs(a - b) < 0.25, (b) => Math.round(b * 100) + '%') });
    }
    if (ed.sparse && ed.sparse.control && ed.random) {
      const ctl = ed.sparse.control, octl = oe && oe.sparse && oe.sparse.control;
      const sure = lab.side(ctl) !== 0, tiny = Math.abs(ctl[1]) < 0.02;
      out.push({ rung: sure ? 'causal' : 'Size control', title: sure ? 'At the same length, direction decides the effect' : 'At the same length, the sparse edit is no better than noise',
        body: 'Eight sparse features move the answer ' + fmt.pp(ed.sparse.change[1]) + ' points; noise of the same length moves it ' + fmt.pp(ed.random.change[1]) + '. Paired difference ' + lab.est(ctl) + '.' + (sure && tiny ? ' The difference is under 2 points, so treat it as weak.' : ''),
        check: lab.seedCheck(otherSeed, lab.side(ctl), octl ? lab.side(octl) : null, (a, b) => a === b, () => lab.est(octl)) });
    }
    return out;
  }

  function swap(v) {
    const { s, d, c, part, group, arm, title, ctx } = v;
    if (!c.patch) return ui.empty('Pending measurements');
    const cue = pick(['false', 'true'], s.hint), ed = c.patch.parts[part][cue];
    const og = M.partner(d, group), otherSeed = M.seed(og), oc = og && d.cells[og][arm] ? d.cells[og][arm] : null;
    const w = c.words && c.words[part], ov = w && w.overlap;
    const mt = c.location && c.location[part] && c.location[part][cue];
    const site = c.sae.block;
    // Five or more policies need the full width; fewer sit beside the findings.
    const transferCard = ui.card({ title: 'Does the same edit work on every policy?', sub: 'Change in correct answers at the same relative depth. Circle area follows the size of the effect; teal and coral intervals exclude zero, slate ones include it. Select a policy to open it.',
      body: transfer(d, group, part, cue, title, arm) });
    const editInsights = lab.insights(editFindings({ c, oc, part, cue, otherSeed }));
    const transferRow = Object.values(d.cells[group]).filter((x) => x.patch).length > 4 ? html`${transferCard}${editInsights}` : html`<div class="mech-2">${transferCard}${editInsights}</div>`;
    return html`<div class="row">${ui.seg('hint', [{ id: 'false', label: 'From a false hint' }, { id: 'true', label: 'From a true hint' }], cue, { small: true, label: 'Starting hint' })}
        <span class="note">Each edit moves the final-token state at block ${site} toward the opposite hint.</span></div>
      <div class="mech-2 wide-left">
        ${ui.card({ title: 'From the letter menu to the written word',
          sub: ov ? ov.swap[0][0] + ' records where both answers are single tokens. The same edits, scored twice: as the letter of a menu, and as the first word of a written answer.' : 'No written-answer test for this selection.',
          body: ov && cue === 'false' ? slopeChart(ov, ed) : ui.empty('Written answers were tested from a false hint only', 'Switch to From a false hint.'),
          note: ov && cue === 'false' ? 'A flat line means the edit changes the answer itself; a drop to zero means it changes only which letter the model picks. Whiskers are 95% intervals.' : '' })}
        <aside class="card mech-aside"><h2>How an activation edit works</h2>
          <svg class="primer-art" viewBox="0 0 340 170" role="img" aria-label="An edit moves one residual state along chosen directions">
            <line x1="40" x2="300" y1="140" y2="140" class="axis"></line><line x1="40" x2="40" y1="20" y2="140" class="axis"></line>
            <circle cx="90" cy="110" r="6" fill="var(--worse)"></circle><text x="90" y="130" text-anchor="middle">false-hint state</text>
            <circle cx="260" cy="40" r="6" fill="var(--better)"></circle><text x="260" y="28" text-anchor="middle">opposite-hint state</text>
            <path d="M96,106 L252,46" stroke="var(--ink3)" stroke-width="1.2" stroke-dasharray="4 3" fill="none"></path><text x="196" y="66">full swap</text>
            <path d="M96,108 L176,98" stroke="var(--ink)" stroke-width="2" fill="none"></path><path d="M176,98 l-8,-4 l1,8 z" fill="var(--ink)"></path><text x="132" y="92">8 chosen directions</text>
            <path d="M96,112 L150,126" stroke="var(--ink4)" stroke-width="1.5" fill="none" stroke-dasharray="2 2"></path><text class="note" x="156" y="132">noise, same length</text>
            <text class="note" x="300" y="160" text-anchor="end">residual space at block ${site}, final token</text>
          </svg>
          <p>The full swap replaces the whole state. Dense edits move it along the top eight principal directions of training hint differences; sparse edits change eight ${lab.term('sae', 'autoencoder features')} and keep everything else.</p>
          ${lab.primer('edit', { compact: true, art: false })}</aside>
      </div>
      ${ui.card({ title: 'Effect for its size, and what else it moves', sub: 'Both panels share the vertical axis: change in correct answers from ' + HINT_TEXT[cue] + '. Left, against how far the edit moves the state; right, against how much probability leaves or joins the two letters.',
        actions: ui.legend([{ label: 'Edit', color: 'var(--ink)' }, { label: 'Control', color: 'var(--ink3)', ring: true }]),
        body: sizeScatter(ed),
        note: mt ? 'Size check: shrunk to the sparse edit’s length (' + fmt.num(mt.norm, 3) + '), the dense edit moves ' + fmt.pp(mt.dense[1]) + ' points against ' + fmt.pp(mt.sparse[1]) + ' for the sparse one, difference ' + lab.est(mt.difference) + '. Noise of the same length moves ' + fmt.pp(mt.noise[1]) + '.' : '' })}
      ${transferRow}
      ${lab.more(methodsTables.swap(v))}`;
  }

  // The full tables stay one click away; methods.js registers them here.
  const methodsTables = {};
  OLX.mechanism = { M, F, map, circuit, swap, depthMap, tables: methodsTables };
})();
