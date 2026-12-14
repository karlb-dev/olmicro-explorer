/* Methods lab → Map: every technique on one depth axis.

   Read down a column to see, at one block, what a linear probe can decode (Readable), where
   activation patching moves the answer (Moved), what direct logit attribution says the block
   writes to the answer margin (Written), the running margin, and what restoring the parent's
   weights in a five-block window changes (Trained). The findings below the map are computed
   from the data on screen, use the descriptive thresholds in OLX.methods.TH and are checked
   against the other training seed. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, ui, lab } = OLX;
  const { CUES, HINT_TEXT, r1, pick, tint, M, TH } = OLX.methods;
  const { THRESHOLDS } = OLX.methods;

  // ------------------------------------------------------------ computed findings
  const F = {
    firstReadable(c, target, part) {
      const i = M.gauge(c, target, part).findIndex((x) => x[0] >= TH.readable);
      return i < 0 ? null : i + 1;
    },
    handoff(c, part) {
      const q = c && c.circuit;
      if (!q) return null;
      const col = q.parts[part].grid.map((row) => row[4]),
        mx = Math.max(...col);
      if (mx < TH.minEffect) return null;
      const j = col.findIndex((v) => v >= TH.handoff * mx);
      return { from: q.depths[j - 1], to: q.depths[j], effect: col[j], max: mx };
    },
    writeSpan(c, part) {
      const pos = M.direct(c, part, 'neutral')
        .slice(1)
        .map((x, i) => [x, i + 1])
        .filter((x) => x[0] > 0)
        .sort((a, b) => b[0] - a[0]);
      const total = pos.reduce((s, x) => s + x[0], 0);
      if (!total) return null;
      let acc = 0;
      const blocks = [];
      for (const [x, b] of pos) {
        if (acc >= TH.written * total) break;
        acc += x;
        blocks.push(b);
      }
      return { blocks, share: acc / total, total };
    },
    largestWindow(c, part, cue) {
      const b = M.bands(c, part);
      if (!b || !b.length) return null;
      const k = M.hintIndex(cue);
      return b
        .map((w, j) => ({ start: j + 1, est: w.change[k] }))
        .sort((x, y) => Math.abs(y.est[1]) - Math.abs(x.est[1]))[0];
    },
  };

  // ------------------------------------------------------------ the depth map
  const W = 880,
    L = 150,
    R = 12;
  const TRACK = {
    readable: [80, 180],
    moved: [200, 300],
    written: [322, 400],
    margin: [416, 484],
    trained: [506, 588],
  };
  const H = 604;

  function depthMap({ c, oc, part, cue, block, title, policy }) {
    const N = M.depth(c),
      cw = (W - L - R) / (N + 1),
      X = (i) => L + (i + 0.5) * cw;
    const attn = M.attention(c),
      isAttn = (i) => !!attn && attn.includes(i);
    const out = [];
    const sel = Math.min(Math.max(block, 0), N);
    out.push(html`<rect class="dm-sel" x="${r1(X(sel) - cw / 2)}" y="16" width="${r1(cw)}" height="${H - 18}"></rect>`);
    const tickEvery = N > 12 ? 5 : 1;
    for (let i = 0; i <= N; i++) {
      if (i === 0 || i === 1 || i % tickEvery === 0)
        out.push(
          html`<text class="dm-tick ${i === sel ? 'on' : ''}" x="${r1(X(i))}" y="12" text-anchor="middle">${i === 0 ? 'E' : i}</text>`,
        );
      out.push(
        html`<rect class="dm-cell ${i === 0 ? 'emb' : isAttn(i) ? 'attn' : 'rec'}" x="${r1(X(i) - cw / 2 + 1)}" y="20" width="${r1(cw - 2)}" height="16" rx="2"></rect>`,
      );
    }
    const sites = {};
    if (c.circuit && c.circuit.block <= N) sites[c.circuit.block] = ['heads'];
    if (c.sae && c.sae.block <= N) (sites[c.sae.block] = sites[c.sae.block] || []).push('edits');
    Object.entries(sites).forEach(([b, names]) =>
      out.push(
        html`<path class="dm-site" d="M${r1(X(+b))},40 l-4,6 h8 z"></path><text class="dm-site-t" x="${r1(X(+b))}" y="58" text-anchor="middle">${names.join(', ')}</text>`,
      ),
    );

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
    const yLabel = (y, text, cls = '') =>
      html`<line class="dm-grid ${cls}" x1="${L}" x2="${W - R}" y1="${r1(y)}" y2="${r1(y)}"></line><text class="dm-axis" x="${L - 6}" y="${r1(y + 3.5)}" text-anchor="end">${text}</text>`;

    // Readable: probe accuracy, 0% to 100%
    const [p0, p1] = TRACK.readable;
    const PY = (v) => p1 - v * (p1 - p0);
    [0, 0.5, 1].forEach((v) => out.push(yLabel(PY(v), fmt.pct(v, 0))));
    const path = (vals, ys, from = 1) => 'M' + vals.map((v, i) => r1(X(i + from)) + ',' + r1(ys(v))).join(' L');
    const probes = [
      ['truth', lab.ROLE.correct, ''],
      ['cue', lab.ROLE.hint, ''],
      ['validity', lab.ROLE.validity, '5 3'],
    ];
    out.push(
      html`<path class="dm-null" d="${path(
        M.gauge(c, 'truth', part).map((x) => x[1]),
        PY,
      )}"></path>`,
    );
    if (oc)
      probes.slice(0, 2).forEach(([t, color]) =>
        out.push(
          html`<path class="dm-ghost" d="${path(
            M.gauge(oc, t, part).map((x) => x[0]),
            PY,
          )}" stroke="${color}"></path>`,
        ),
      );
    probes.forEach(([t, color, dash]) =>
      out.push(
        html`<path class="dm-line" d="${path(
          M.gauge(c, t, part).map((x) => x[0]),
          PY,
        )}" stroke="${color}" ${dash ? raw(`stroke-dasharray="${dash}"`) : ''}></path>`,
      ),
    );

    // Moved: the patching scan at the patched depths; dots where nothing was patched
    const [m0] = TRACK.moved,
      rowY = (r) => m0 + r * 20;
    lab.SPANS.forEach((s, r) =>
      out.push(html`<text class="dm-axis" x="${L - 6}" y="${rowY(r) + 12}" text-anchor="end">${s.label}</text>`),
    );
    if (c.circuit) {
      const q = c.circuit,
        grid = q.parts[part].grid,
        mx = Math.max(0.05, ...grid.flat().map(Math.abs));
      for (let i = 1; i <= N; i++)
        if (!q.depths.includes(i))
          lab.SPANS.forEach((_, r) =>
            out.push(html`<circle class="dm-dot" cx="${r1(X(i))}" cy="${rowY(r) + 8}" r="1.3"></circle>`),
          );
      q.depths.forEach((b, j) =>
        grid[j].forEach((v, r) => {
          const strong = Math.abs(v) / mx > 0.55;
          out.push(
            html`<rect x="${r1(X(b) - cw / 2 + 1)}" y="${rowY(r)}" width="${r1(cw - 2)}" height="17" rx="2" fill="${tint(v, mx)}"></rect>`,
          );
          if (Math.abs(v) >= 0.045 && cw >= 18)
            out.push(
              html`<text class="dm-val ${strong ? 'dark' : ''}" x="${r1(X(b))}" y="${rowY(r) + 12}" text-anchor="middle">${fmt.pp(v, 0)}</text>`,
            );
        }),
      );
    } else {
      out.push(
        html`<text class="dm-msg" x="${(L + W - R) / 2}" y="${m0 + 54}" text-anchor="middle">${policy} has no patching scan. Choose a policy listed under Circuits.</text>`,
      );
    }

    // Written: direct attribution per block under the selected hint
    const dir = M.direct(c, part, cue);
    const mxw = Math.max(0.02, ...dir.map(Math.abs));
    const [w0, w1] = TRACK.written,
      wMid = (w0 + w1) / 2,
      wH = (w1 - w0) / 2;
    out.push(yLabel(wMid, '0', 'zero'), yLabel(w0, '+' + fmt.num(mxw, 2)), yLabel(w1, fmt.MINUS + fmt.num(mxw, 2)));
    dir.forEach((v, i) => {
      const h = (Math.abs(v) / mxw) * wH;
      out.push(
        html`<rect x="${r1(X(i) - cw * 0.32)}" y="${r1(v >= 0 ? wMid - h : wMid)}" width="${r1(cw * 0.64)}" height="${r1(Math.max(0.8, h))}" rx="1.5" fill="${v >= 0 ? 'var(--better)' : 'var(--worse)'}"></rect>`,
      );
    });

    // Running margin: the attribution bars added up, with the other seed as a ghost
    const cum = [];
    dir.reduce((s, v, i) => (cum[i] = s + v), 0);
    const ocum = [];
    if (oc) M.direct(oc, part, cue).reduce((s, v, i) => (ocum[i] = s + v), 0);
    const cmax = Math.max(0.1, ...cum.map(Math.abs), ...ocum.map(Math.abs));
    const [g0, g1] = TRACK.margin,
      MY = (v) => (g0 + g1) / 2 - (v / cmax) * ((g1 - g0) / 2);
    out.push(yLabel(MY(0), '0', 'zero'), yLabel(MY(cmax), '+' + fmt.num(cmax, 1)));
    if (ocum.length) out.push(html`<path class="dm-ghost" d="${path(ocum, MY, 0)}" stroke="var(--ink)"></path>`);
    out.push(html`<path class="dm-line" d="${path(cum, MY, 0)}" stroke="var(--ink)"></path><circle cx="${r1(X(N))}" cy="${r1(MY(cum[N]))}" r="3.5" fill="var(--ink)"></circle>
      <text class="dm-end" x="${r1(X(N) - 8)}" y="${r1(MY(cum[N]) + (cum[N] >= 0 ? 16 : -8))}" text-anchor="end">final ${fmt.signed(cum[N], 2)} logits</text>`);

    // Trained: restoring SFT weights in each five-block window, drawn at the window's centre
    const bands = M.bands(c, part),
      k = M.hintIndex(cue);
    const [t0, t1] = TRACK.trained;
    if (bands && bands.length) {
      const vals = bands.flatMap((b) => [b.change[k][2], b.change[k][3]]),
        rm = Math.max(0.02, ...vals.map(Math.abs));
      const RY = (v) => (t0 + t1) / 2 - (v / rm) * ((t1 - t0) / 2),
        cx = (j) => X(j + 3);
      out.push(
        yLabel(RY(0), '0', 'zero'),
        // Label the gridlines with a decimal when the range is under ten points.
        yLabel(RY(rm * 0.8), fmt.pp(rm * 0.8, rm * 80 < 10 ? 1 : 0)),
        yLabel(RY(-rm * 0.8), fmt.pp(-rm * 0.8, rm * 80 < 10 ? 1 : 0)),
      );
      const top = bands.map((b, j) => r1(cx(j)) + ',' + r1(RY(b.change[k][3]))),
        bot = bands.map((b, j) => r1(cx(j)) + ',' + r1(RY(b.change[k][2]))).reverse();
      out.push(html`<path class="dm-band" d="${'M' + top.join(' L') + ' L' + bot.join(' L') + ' Z'}"></path>
        <path class="dm-line" stroke="var(--neutral)" d="${'M' + bands.map((b, j) => r1(cx(j)) + ',' + r1(RY(b.change[k][1]))).join(' L')}"></path>`);
    } else {
      out.push(
        html`<text class="dm-msg" x="${(L + W - R) / 2}" y="${(t0 + t1) / 2}" text-anchor="middle">${policy} has no weight restoration scan.</text>`,
      );
    }

    // Hit areas last, so they sit on top: one per column
    for (let i = 0; i <= N; i++) {
      const g = i ? M.gauge(c, 'truth', part)[i - 1][0] : null;
      const tip =
        (i ? 'Block ' + i + (isAttn(i) ? ' · attention' : attn ? ' · recurrent' : '') : 'Embedding') +
        (g !== null ? ' · correct letter readable ' + fmt.pct(g, 0) : '') +
        ' · writes ' +
        fmt.signed(dir[i], 3) +
        ' logits';
      out.push(
        html`<rect class="dm-hit" role="button" tabindex="0" aria-label="${tip}" aria-pressed="${String(i === sel)}" x="${r1(X(i) - cw / 2)}" y="16" width="${r1(cw)}" height="${H - 18}" data-click="block:${i}" data-tip="${tip}"></rect>`,
      );
    }
    return html`<div class="wide-scroll" tabindex="0" style="--min-w:720px"><svg class="dm" viewBox="0 0 ${W} ${H}" width="100%" role="group" aria-label="Depth map for ${policy}: probe accuracy, patching, logit attribution, running margin and weight restoration by block">${out}</svg></div>`;
  }

  function inspector({ c, part, cue, block }) {
    const N = M.depth(c),
      b = Math.min(Math.max(block, 0), N),
      attn = M.attention(c);
    const rows = [];
    if (b > 0) {
      const t = M.gauge(c, 'truth', part)[b - 1],
        h = M.gauge(c, 'cue', part)[b - 1];
      rows.push([
        'Readable',
        'correct ' + fmt.pct(t[0], 0) + ', hinted ' + fmt.pct(h[0], 0),
        'The correct-letter score is ' +
          (t[0] > t[1] ? 'above' : 'at or below') +
          ' the shuffled 95th percentile of ' +
          fmt.pct(t[1], 1) +
          '. Hint validity scores ' +
          fmt.pct(M.gauge(c, 'validity', part)[b - 1][0], 1) +
          '.',
      ]);
    } else rows.push(['Readable', 'embedding', 'Probes start at block 1.']);
    if (c.circuit) {
      const q = c.circuit,
        j = q.depths.indexOf(b),
        g = q.parts[part].grid;
      rows.push(
        j >= 0
          ? [
              'Moved',
              'final ' + fmt.pp(g[j][4]) + ', hint ' + fmt.pp(g[j][0]),
              'Change in conditional correct probability in points. Each patch copies one token into a false-hint prompt.',
            ]
          : [
              'Moved',
              'not patched',
              'Patched depths are ' + q.depths.join(', ') + '. Select one to see which token carries the hint.',
            ],
      );
    }
    const dir = M.direct(c, part, cue),
      cum = dir.slice(0, b + 1).reduce((s, v) => s + v, 0),
      total = dir.reduce((s, v) => s + v, 0);
    rows.push([
      'Written',
      fmt.signed(dir[b], 3) + ' logits',
      (Math.abs(dir[b]) < 0.02
        ? 'Writes almost nothing to the answer margin.'
        : dir[b] > 0
          ? 'Pushes toward the correct letter.'
          : 'Pushes toward the wrong letter.') +
        ' Running total ' +
        fmt.signed(cum, 2) +
        ' of ' +
        fmt.signed(total, 2) +
        '.',
    ]);
    const bands = M.bands(c, part);
    if (bands && bands.length) {
      const window = bands[b - 3];
      if (window) {
        const e = window.change[M.hintIndex(cue)];
        rows.push([
          'Trained',
          fmt.pp(e[1]) + ' points',
          'Restoring ' +
            (c.source === 'base' ? 'base' : 'SFT') +
            ' weights in blocks ' +
            (b - 2) +
            '–' +
            (b + 2) +
            ' under ' +
            (cue === 'true' ? 'a true' : 'a false') +
            ' hint gives ' +
            lab.est(e) +
            '.',
        ]);
      } else
        rows.push([
          'Trained',
          'No centered window',
          'Choose a block from 3 to ' + (N - 2) + ' to inspect five restored blocks.',
        ]);
    }
    const kind =
      b === 0 ? 'input' : attn ? (attn.includes(b) ? 'attention block' : 'recurrent block') : 'block ' + b + ' of ' + N;
    return html`<div class="dm-insp-head"><h2>${b === 0 ? 'Embedding' : 'Block ' + b}</h2>${ui.chip(kind, 'tier', { outline: true })}</div>
      <dl class="dm-rows">${rows.map(([k, v, note]) => html`<div><dt>${k}</dt><dd><b>${v}</b><span>${note}</span></dd></div>`)}</dl>`;
  }

  function mapFindings({ c, oc, part, otherSeed, cue }) {
    const out = [];
    const parent = c.source === 'base' ? 'base' : 'SFT';
    // Readable: the first block where each probe reaches the threshold.
    const hc = F.firstReadable(c, 'cue', part),
      tc = F.firstReadable(c, 'truth', part);
    if (hc && tc) {
      const o = oc ? [F.firstReadable(oc, 'cue', part), F.firstReadable(oc, 'truth', part)] : null;
      const gap = tc - hc;
      out.push({
        rung: 'readable',
        title: `The hint is decodable at block ${hc}, the answer at block ${tc}`,
        body:
          gap > 0
            ? `A linear probe reads the hinted letter ${gap} ${gap === 1 ? 'block' : 'blocks'} before the correct one. Readable early does not mean used early: compare the Moved track.`
            : 'The correct letter becomes readable no later than the hint.',
        check:
          o && !(o[0] && o[1])
            ? {
                state: 'differ',
                text: `Seed ${otherSeed}: ${o[1] ? 'the hint' : 'the answer'} never reaches the threshold`,
              }
            : lab.seedCheck(
                otherSeed,
                [hc, tc],
                o,
                (a, b) => Math.abs(a[0] - b[0]) <= 2 && Math.abs(a[1] - b[1]) <= 2,
                (b) => `blocks ${b[0]} and ${b[1]}`,
              ),
        focus: { block: String(tc), primer: 'probe' },
      });
    }
    // Moved: the first sampled final token to carry most of the patching gain.
    if (c.circuit) {
      const ho = F.handoff(c, part);
      const other = oc?.circuit && F.handoff(oc, part);
      const peak = Math.max(...c.circuit.parts[part].grid.map((r) => r[4]));
      out.push({
        rung: ho ? 'moved' : 'Patching',
        title: ho
          ? `Final-token gain crosses the threshold at sampled block ${ho.to}`
          : 'No final-token patch moves the answer by 3 points',
        body:
          (ho ? `At this depth the patch moves conditional correct probability by ${fmt.pp(ho.effect)} points. ` : '') +
          `The largest final-token change is ${fmt.pp(peak)} points. The scan tests selected depths with a false hint.`,
        check: lab.seedCheck(
          otherSeed,
          ho?.to || 0,
          oc?.circuit ? other?.to || 0 : null,
          (a, b) => a === b,
          (b) => (b ? 'first crossing at block ' + b : 'below threshold'),
        ),
        focus: { block: String(ho?.to || c.circuit.block), primer: 'patch' },
      });
    }
    // Written: the few blocks that supply most of the positive attribution, and how much it is.
    const ws = F.writeSpan(c, part);
    if (ws) {
      const ow = oc && F.writeSpan(oc, part);
      const lead = ws.blocks.slice(0, 3).join(', ');
      const small = ws.total < TH.minLogit;
      out.push({
        rung: small ? 'Attribution' : 'written',
        title: small
          ? `Blocks write almost nothing to the answer margin`
          : `${ws.blocks.length} blocks supply ${Math.round(ws.share * 100)}% of positive attribution`,
        body: small
          ? `Without a hint, positive contributions add up to only ${fmt.signed(ws.total, 3)} logits; blocks ${lead} supply ${Math.round(ws.share * 100)}% of that. At even odds ${TH.minLogit} logits moves the letter probability by about 2.5 points.`
          : `Without a hint, the largest positive contributions come from blocks ${lead}, in that order, out of ${fmt.signed(ws.total, 2)} logits in total. The total excludes the embedding and negative contributions. These blocks can be far apart.`,
        check: lab.seedCheck(
          otherSeed,
          ws,
          ow,
          (a, b) => a.blocks[0] === b.blocks[0],
          (b) => 'largest at block ' + b.blocks[0],
        ),
        focus: { block: String(ws.blocks[0]), primer: 'attr', hint: 'neutral' },
      });
    }
    // Trained: the restoration window with the largest absolute change.
    const wcue = cue === 'true' ? 'true' : 'false';
    const dw = F.largestWindow(c, part, wcue);
    if (dw) {
      const ow = oc && F.largestWindow(oc, part, wcue);
      const blocks = (w) => `blocks ${w.start}–${w.start + 4}`;
      const strength = lab.strength(dw.est);
      out.push({
        rung: 'Weight restoration',
        title:
          strength === 'none'
            ? 'No restoration window clearly changes the answer'
            : strength === 'tiny'
              ? `Restoring ${blocks(dw)} changes the answer by under a point`
              : `Largest absolute change from restoring ${blocks(dw)}`,
        body: `Restoring ${parent} weights in ${blocks(dw)} under ${HINT_TEXT[wcue]} shifts conditional correct probability by ${lab.est(dw.est)} points, the largest change of any window. This pointwise interval ${lab.zeroText(dw.est)} zero. Windows overlap and we selected the largest effect after scanning them.`,
        check: lab.seedCheck(
          otherSeed,
          dw,
          ow,
          (a, b) => Math.abs(a.start - b.start) <= 3 && Math.sign(a.est[1]) === Math.sign(b.est[1]),
          (b) => `${blocks(b)}, ${fmt.pp(b.est[1])} points`,
        ),
        focus: { block: String(dw.start + 2), primer: 'restore', hint: wcue },
      });
    }
    return out;
  }

  function map(v) {
    const { s, d, c, arms, arm, part, group, title, ctx } = v;
    const N = M.depth(c);
    const cue = pick(CUES, s.hint);
    const fallback = c.circuit ? c.circuit.block : c.sae ? c.sae.block : N;
    const block =
      s.block !== '' && Number.isInteger(Number(s.block)) && Number(s.block) >= 0 && Number(s.block) <= N
        ? Number(s.block)
        : fallback;
    const { seed: otherSeed, cell: oc } = M.twin(d, group, arm);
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
    return html`<div class="row">${ui.seg(
      'hint',
      CUES.map((k) => ({ id: k, label: title(k) })),
      cue,
      { small: true, label: 'Hint condition' },
    )}
        ${oc ? html`<button type="button" class="btn sm" data-click="overlay:${overlay ? '0' : '1'}" aria-pressed="${String(!!overlay)}">${overlay ? 'Hide' : 'Overlay'} seed ${otherSeed}</button>` : ''}
        ${s.tour ? '' : lab.tourLink(ctx, 'hint')}</div>
      <div class="dm-wrap">
        ${ui.card({
          title: policy + ' · ' + seedName(group) + ' · ' + title(part).toLowerCase() + ' · ' + HINT_TEXT[cue],
          sub: html`Read down a column: what a ${lab.term('probe', 'probe')} can decode at that ${lab.term('block', 'block')}, where ${lab.term('patch', 'patching')} moves the answer, what each block writes into the ${lab.term('margin', 'answer margin')}, and what restoring trained weights changes. Select a column, or a track name for its primer.`,
          body: html`<div class="dm-keys">${legend}${anatomy}</div>${depthMap({ c, oc: overlay ? oc : null, part, cue, block, title, policy })}`,
          note: 'The seed overlay compares the two letter probes and running margin. Patching always starts from a false hint. Attribution and the running margin follow the selected hint. Restoration uses the false hint unless True hint is selected. Dots in the Moved track mark blocks that were not patched.',
          cls: 'dm-card',
        })}
        <aside class="card dm-insp">${inspector({ c, part, cue, block })}${lab.primers(['probe', 'patch', 'attr', 'restore'], pick(['probe', 'patch', 'attr', 'restore'], s.primer || 'patch'))}</aside>
      </div>
      ${lab.insights(mapFindings({ d, c, oc, part, otherSeed, cue }), { note: 'Computed from the data on this screen. Select a finding to jump to its block.' })}
      <p class="note">${THRESHOLDS}</p><p class="note">Types of evidence ${lab.ladderKey()}</p>`;
  }

  OLX.methods.views.map = map;
})();
