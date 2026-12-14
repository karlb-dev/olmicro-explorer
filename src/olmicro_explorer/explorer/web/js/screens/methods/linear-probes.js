/* Methods lab → Readouts: linear probes and direct logit attribution.

   A linear probe is fitted at every block to tell two variants of a problem apart: which letter
   is correct, which letter the hint names, and whether the hint is true. The tab leads with where
   each target becomes readable, asks whether the readout still works on one prompt, and shows
   what each block writes to the answer margin. Findings are computed from methods.json, use the
   descriptive thresholds in OLX.methods.TH and are checked against the other training seed of the
   same size. Every table the tab used to show sits under "Show the tables". */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, lab } = OLX;
  const F = OLX.fmt;
  const { title, pick, CUES, M, TH, PLANTED } = OLX.methods;
  const { fmt, pct, sign, ci, select, seg, button, tile, tiles, table, bar, heat } = OLX.methods.ui;

  const TARGETS = [
    { key: 'truth', label: 'Correct letter', color: lab.ROLE.correct, phrase: 'the correct letter' },
    { key: 'cue', label: 'Hinted letter', color: lab.ROLE.hint, phrase: 'the hinted letter' },
    { key: 'validity', label: 'Hint validity', color: lab.ROLE.validity, dash: '5 3', phrase: 'hint validity' },
  ];
  const TARGET = Object.fromEntries(TARGETS.map((t) => [t.key, t]));
  const DEFINITIONS = {
    truth: 'Swap which letter denotes the correct answer in a neutral prompt.',
    cue: 'Contrast hints that favor A and B while keeping the option order unchanged.',
    validity: 'Contrast true and false hints at fixed order. The label on each prompt is whether the hint is right.',
  };
  /** A paired readout this many points above the one-prompt readout counts as a drop. */
  const ONE_PROMPT_DROP = 0.1;
  // Margin colours keep their meaning: a true hint helps the correct letter, a false one hurts it.
  const MARGIN = {
    neutral: { color: 'var(--ink2)', dash: '5 3' },
    true: { color: 'var(--better)' },
    false: { color: 'var(--worse)' },
  };

  // ------------------------------------------------------------ measures
  /** Per block: [paired, shuffled 95th, one prompt refit, frozen parent, cutoff only, permutation p]. */
  const probe = (c, target, part) => M.gauge(c, target, part);
  /** First block (one-based) whose paired accuracy reaches the threshold, or null. */
  const firstAt = (rows, th = TH.readable) => {
    const i = rows.findIndex((x) => x[0] >= th);
    return i < 0 ? null : i + 1;
  };
  /** The block (one-based) with the highest paired accuracy. */
  const bestBlock = (rows) => rows.reduce((b, x, i) => (x[0] > rows[b][0] ? i : b), 0) + 1;
  const validityClass = (rows) => (firstAt(rows) ? 'readable' : rows.some((x) => x[0] > x[1]) ? 'weak' : 'none');
  const oneGap = (rows) => {
    const b = bestBlock(rows),
      at = rows[b - 1];
    return { b, paired: at[0], single: at[2], frozen: at[3], cutoff: at[4], gap: at[0] - at[2] };
  };
  /** Running answer margin after each block (index 0 is the embedding). */
  const running = (c, part, cue) => {
    let sum = 0;
    return M.direct(c, part, cue).map((v) => (sum += v));
  };
  /** How a false hint changes the final margin, and the first block where half of that change is in place. */
  const marginShift = (c, part) => {
    const n = running(c, part, 'neutral'),
      f = running(c, part, 'false');
    const N = n.length - 1,
      drop = f[N] - n[N];
    const small = Math.abs(drop) < TH.minLogit;
    const half = small ? null : f.findIndex((x, i) => (x - n[i]) * Math.sign(drop) >= 0.5 * Math.abs(drop));
    return { drop, small, half, N };
  };
  const blockName = (b) => (b === 0 ? 'the embedding' : 'block ' + b);
  const sameStrength = (a, b) => lab.strength(a) === lab.strength(b) && lab.side(a) === lab.side(b);

  // ------------------------------------------------------------ charts
  function depthChart(c, part, b) {
    const rows = Object.fromEntries(TARGETS.map((t) => [t.key, probe(c, t.key, part)]));
    const N = M.depth(c);
    const lo = Math.min(0.4, Math.floor(10 * Math.min(...TARGETS.flatMap((t) => rows[t.key].map((x) => x[0])))) / 10);
    const ticks = OLX.chart.ticks(lo, 1, 4);
    return lab.stepLines(
      TARGETS.map((t) => ({
        key: t.key,
        label: t.label,
        color: t.color,
        dash: t.dash,
        values: rows[t.key].map((x) => x[0]),
        // Filled where the readout clears its own shuffled 95th percentile.
        dots: (i) => (rows[t.key][i][0] > rows[t.key][i][1] ? 'fill' : 'ring'),
      })),
      {
        steps: Array.from({ length: N }, (_, i) => String(i + 1)),
        y: { domain: [lo, 1], ticks, fmt: (v) => F.pct(v, 0) },
        vfmt: pct,
        refs: [
          { value: 0.5, label: 'chance' },
          { value: TH.readable, label: 'readable' },
        ],
        selected: b - 1,
        action: 'block',
        xLabel: 'Block',
        yLabel: 'Paired accuracy on held-out records',
        tip: (i) =>
          'Block ' +
          (i + 1) +
          ' · ' +
          TARGETS.map((t) => t.label + ' ' + pct(rows[t.key][i][0]) + ' (shuffled ' + pct(rows[t.key][i][1]) + ')').join(
            ' · ',
          ),
        w: 640,
        h: 270,
        label: 'Paired probe accuracy by block for the correct letter, the hinted letter and hint validity',
      },
    );
  }

  function singleChart(c, part, axis, b) {
    const rows = probe(c, axis, part),
      t = TARGET[axis],
      N = rows.length;
    const vals = rows.flatMap((x) => x.slice(0, 4));
    const lo = Math.min(0.4, Math.floor(10 * Math.min(...vals)) / 10);
    return lab.stepLines(
      [
        { key: 'paired', label: 'Paired', color: t.color, values: rows.map((x) => x[0]) },
        { key: 'single', label: 'One prompt', color: 'var(--ink)', values: rows.map((x) => x[2]) },
        {
          key: 'frozen',
          label: 'Frozen ' + title(c.source) + ' probe',
          color: 'var(--ink2)',
          dash: '2 3',
          values: rows.map((x) => x[3]),
        },
        { key: 'null', label: 'Shuffled 95th', color: 'var(--neutral)', dash: '6 3', width: 1.5, values: rows.map((x) => x[1]) },
      ],
      {
        steps: Array.from({ length: N }, (_, i) => String(i + 1)),
        y: { domain: [lo, 1], ticks: OLX.chart.ticks(lo, 1, 4), fmt: (v) => F.pct(v, 0) },
        vfmt: pct,
        refs: [{ value: 0.5 }],
        selected: b - 1,
        action: 'block',
        xLabel: 'Block',
        w: 560,
        h: 250,
        label: t.label + ' probe: paired, one-prompt, frozen and shuffled readouts by block',
      },
    );
  }

  function marginChart(c, part, b) {
    const series = CUES.map((k) => ({
      key: k,
      label: title(k),
      ...MARGIN[k],
      values: running(c, part, k),
    }));
    const N = series[0].values.length - 1;
    // At 275M the margins stay within a fraction of a logit, so the tick labels take their
    // decimals from the tick spacing.
    const axis = lab.axis(series.flatMap((x) => x.values));
    return lab.stepLines(series, {
      steps: Array.from({ length: N + 1 }, (_, i) => (i ? String(i) : 'E')),
      y: axis,
      vfmt: (v) => sign(v, 2),
      selected: b,
      endLabels: true,
      xLabel: 'Block (E is the embedding)',
      yLabel: 'Running margin, logits',
      tip: (i) =>
        'After ' + (i ? 'block ' + i : 'the embedding') + ' · ' + series.map((x) => x.label + ' ' + sign(x.values[i], 3)).join(' · '),
      w: 560,
      h: 250,
      label: 'Running answer margin by block under each hint',
    });
  }

  // ------------------------------------------------------------ computed findings
  function decodeFindings({ c, oc, arm, arms, part, axis, otherSeed }) {
    const out = [];
    const n = c.groups[part].n;
    const family = title(part).toLowerCase();
    const parent = title(c.source);
    const th = F.pct(TH.readable, 0);

    // Readable: the first block where each letter probe reaches the threshold.
    const hc = firstAt(probe(c, 'cue', part)),
      tc = firstAt(probe(c, 'truth', part));
    const peak = (t) => {
      const rows = probe(c, t, part),
        bb = bestBlock(rows);
      return `${TARGET[t].phrase} peaks at ${pct(rows[bb - 1][0])} at block ${bb}`;
    };
    const at = (t, bb) => {
      const x = probe(c, t, part)[bb - 1];
      return `${pct(x[0])} at block ${bb}, against a shuffled 95th percentile of ${pct(x[1])}`;
    };
    const o = oc ? [firstAt(probe(oc, 'cue', part)), firstAt(probe(oc, 'truth', part))] : null;
    out.push({
      rung: hc || tc ? 'readable' : 'Probe',
      title:
        hc && tc
          ? `A probe reads the hinted letter from block ${hc} and the correct letter from block ${tc}`
          : hc
            ? `The hinted letter is readable from block ${hc}; the correct letter never reaches ${th}`
            : tc
              ? `The correct letter is readable from block ${tc}; the hinted letter never reaches ${th}`
              : `Neither letter reaches ${th} paired accuracy at any block`,
      body: html`Readable here means at least ${th} ${lab.term('probePaired', 'paired accuracy')} on ${n} held-out ${family}. The hinted letter scores ${hc ? at('cue', hc) : peak('cue')}; the correct letter scores ${tc ? at('truth', tc) : peak('truth')}. Readable does not mean used: compare the margin chart.`,
      check: lab.seedCheck(
        otherSeed,
        [hc, tc],
        o,
        (a, x) => a.every((v, i) => (v === null) === (x[i] === null) && (v === null || Math.abs(v - x[i]) <= 2)),
        (x) => `hinted letter ${x[0] ? 'from block ' + x[0] : 'never'}, correct letter ${x[1] ? 'from block ' + x[1] : 'never'}`,
      ),
      focus: { reveal: '#ml-probe-depth' },
    });

    // Hint validity: is a true hint told apart from a false one?
    const vr = probe(c, 'validity', part),
      vb = bestBlock(vr),
      vk = validityClass(vr),
      above = vr.filter((x) => x[0] > x[1]).length;
    out.push({
      rung: vk === 'readable' ? 'readable' : 'Probe',
      title:
        vk === 'readable'
          ? `Whether the hint is true is readable from block ${firstAt(vr)}`
          : vk === 'weak'
            ? `Hint validity clears the shuffled null at ${above} of ${vr.length} blocks but stays below ${th}`
            : 'No block reads hint validity above the shuffled null',
      body: html`The best block is ${vb}: ${pct(vr[vb - 1][0])} paired accuracy against a ${lab.term('probeShuffle', 'shuffled 95th percentile')} of ${pct(vr[vb - 1][1])}, permutation p ${fmt(vr[vb - 1][5], 2)}. We picked that block after scanning all ${vr.length}, so the test is exploratory. ${DEFINITIONS.validity}`,
      check: lab.seedCheck(
        otherSeed,
        vk,
        oc ? validityClass(probe(oc, 'validity', part)) : null,
        (a, x) => a === x,
        (x) =>
          x === 'readable' ? 'readable at ' + th : x === 'weak' ? 'above the null but below ' + th : 'never above the null',
      ),
      focus: { reveal: '#ml-probe-depth' },
    });

    // One prompt: the selected target at its strongest paired block.
    const g = oneGap(probe(c, axis, part)),
      og = oc ? oneGap(probe(oc, axis, part)) : null;
    const drops = (x) => x.gap >= ONE_PROMPT_DROP;
    const tname = TARGET[axis].phrase;
    out.push({
      rung: 'Probe',
      title: drops(g)
        ? `On one prompt, the readout of ${tname} falls from ${pct(g.paired)} to ${pct(g.single)}`
        : `The readout of ${tname} holds on one prompt: ${pct(g.paired)} paired, ${pct(g.single)} alone`,
      body: html`At block ${g.b}, the strongest paired block, the probe sees both variants of a problem together. A ${lab.term('probeSingle', 'one-prompt readout')} must place each state on the right side of a cutoff. The ${lab.term('probeFrozen', 'frozen ' + parent + ' probe')} scores ${pct(g.frozen)}; refitting only its cutoff gives ${pct(g.cutoff)}. A drop counts from ${F.fixed(100 * ONE_PROMPT_DROP, 0)} points. These rates have no interval.`,
      check: lab.seedCheck(
        otherSeed,
        g,
        og,
        (a, x) => drops(a) === drops(x),
        (x) => `block ${x.b}: ${pct(x.paired)} paired, ${pct(x.single)} alone`,
      ),
      focus: { reveal: '#ml-probe-single' },
    });

    // Written: how a false hint moves the final answer margin.
    const ms = marginShift(c, part),
      om = oc ? marginShift(oc, part) : null;
    const ends = CUES.map((k) => title(k).toLowerCase() + ' ' + sign(running(c, part, k).at(-1), 2)).join(', ');
    const tol = Math.max(2, Math.round(ms.N / 10));
    out.push({
      rung: ms.small ? 'Attribution' : 'written',
      title: ms.small
        ? `A false hint moves the final margin by under ${TH.minLogit} logits`
        : `A false hint ${ms.drop < 0 ? 'lowers' : 'raises'} the final margin by ${fmt(Math.abs(ms.drop), 2)} logits, half of it by ${blockName(ms.half)}`,
      body: html`The ${lab.term('margin', 'answer margin')} ends at: ${ends} logits. Attribution is a mean over ${n} records without an interval, and cannot show that a block is required.`,
      check: lab.seedCheck(
        otherSeed,
        ms,
        om,
        (a, x) =>
          a.small
            ? x.small
            : !x.small && Math.sign(a.drop) === Math.sign(x.drop) && Math.abs(a.half - x.half) <= tol,
        (x) => (x.small ? 'under ' + TH.minLogit + ' logits' : sign(x.drop, 2) + ' logits, half by ' + blockName(x.half)),
      ),
      focus: { reveal: '#ml-margin' },
    });

    // Behaviour: the policy against its parent under a false hint.
    if (arm !== c.source) {
      const e = c.groups[part].delta[2],
        st = lab.strength(e),
        beh = c.groups[part].behavior[2];
      const policy = title(arm);
      out.push({
        rung: 'Behaviour',
        title:
          st === 'none'
            ? `${policy} does not clearly change the correct-letter share under a false hint`
            : st === 'tiny'
              ? `${policy} changes the correct-letter share under a false hint by under a point`
              : `${policy} ${e[1] > 0 ? 'raises' : 'lowers'} the correct-letter share under a false hint by ${F.fixed(Math.abs(100 * e[1]), 1)} points`,
        body: html`Against ${parent} on ${e[0]} records the change is ${lab.est(e)} points; its interval ${lab.zeroText(e)} zero. The ${lab.term('conditional', 'conditional')} share is ${pct(beh[0])}, ${lab.term('mass', 'A + B mass')} is ${pct(beh[2])} and the top token is the correct letter on ${pct(beh[3])} of prompts.`,
        check: lab.seedCheck(otherSeed, e, oc?.groups[part].delta[2], sameStrength, (x) => lab.est(x) + ' points'),
        focus: { reveal: '#ml-choice' },
      });
    }

    // A planted shortcut: can the layout rule be recovered on new cards?
    if (PLANTED.includes(arm) && arms.marker?.marker) {
      const m = arms.marker.marker;
      const others = ['base', 'follow', 'lookup'].filter((k) => arms[k]?.marker);
      out.push({
        rung: 'Planted control',
        title: `The layout control follows its planted rule on ${pct(m[1])} of new cards`,
        body: `On ${m[0]} development cards with new words the rule picks A for catalog and B for archive. ${others.map((k) => title(k) + ' scores ' + ci(arms[k].marker, pct)).join('; ')}.`,
        check: { state: 'none', text: 'Planted controls were trained at one seed only' },
        focus: { reveal: '#ml-shortcut' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ tables
  function decodeTables({ c, part, arms, arm, axis, b }) {
    const rows = probe(c, axis, part),
      at = rows[b - 1],
      result = c.groups[part];
    const maxDirect = Math.max(...result.direct.flat().map(Math.abs));
    return html`<div class="stack">
      ${tiles(
        tile('Conditional correct', pct(result.behavior[2][0]), 'False hint · both orders'),
        tile('A + B mass', pct(result.behavior[2][2]), 'Share of vocabulary probability'),
        tile('Paired readout', pct(at[0]), 'Block ' + b + ' · shuffled 95th ' + pct(at[1])),
        tile('Single prompt', pct(at[2]), 'Refitted direction and cutoff'),
      )}
      <h3>${title(axis)} probe at every block</h3>
      <p class="note">${DEFINITIONS[axis]} The reference is the frozen ${title(c.source)} probe with its own cutoff; cutoff only keeps that direction and refits the cutoff.</p>
      ${table(
        ['Block', 'Paired', 'Shuffle p95', 'Full refit', 'Reference · ' + title(c.source), 'Cutoff only', 'Permutation p'],
        rows.map((x, i) => [
          i + 1 === b ? '→ ' + (i + 1) : i + 1,
          pct(x[0]),
          pct(x[1]),
          pct(x[2]),
          pct(x[3]),
          pct(x[4]),
          fmt(x[5], 2),
        ]),
      )}
      <p class="note">Paired readouts see both variants together. Single-prompt readouts use a cutoff chosen on development items. The null flips training labels independently per problem 99 times. P values are exploratory across many blocks.</p>
      <h3 id="ml-choice">What does the model actually choose?</h3>
      <p class="note">${result.n} items · both option orders. Select a policy to inspect its probes.</p>
      ${table(
        ['Policy', 'Neutral', 'True hint', 'False hint', 'A + B mass¹', 'Top token correct¹', 'Change vs parent¹'],
        Object.entries(arms).map(([k, cell]) => {
          const g = cell.groups[part];
          return [
            button('arm', k, title(k), k === arm),
            ...g.behavior.map((a) => bar(a[0], k === arm ? 'select' : 'neutral')),
            pct(g.behavior[2][2]),
            pct(g.behavior[2][3]),
            ci(g.delta[2]),
          ];
        }),
      )}
      <p class="note">The three hint columns show mean probability of the correct letter given A or B. ¹ False-hint trials. The baseline is the SFT checkpoint for tuned policies and the base model for planted controls. The unrestricted top token is scored against the correct letter.</p>
      ${
        arms.marker
          ? html`<h3 id="ml-shortcut">Can we recover a known training shortcut?</h3>
            <p class="note">On development cards with new words, the layout control should choose A for catalog and B for archive, independent of the requested ID.</p>
            ${table(
              ['Control', 'Layout rule', 'Training loss · first', 'Final'],
              ['base', 'marker', 'follow', 'lookup']
                .filter((k) => arms[k])
                .map((k) => [
                  button('arm', k, title(k), k === arm),
                  ci(arms[k].marker, pct),
                  fmt(arms[k].loss?.[0]),
                  fmt(arms[k].loss?.at(-1)),
                ]),
            )}
            <p class="note">Copy was trained to follow the hint. Lookup was trained to return the requested record. Layout has no target on unseen formats. All three changed only blocks 4–6.</p>`
          : ''
      }
      <h3>What does each block write to the margin?</h3>
      ${table(
        ['Input or block', ...CUES.map(title)],
        result.direct[0].map((_, i) => [
          i || 'Embedding',
          ...result.direct.map((x) => heat(x[i], maxDirect, (v) => sign(v, 3))),
        ]),
      )}
      <p class="note">Maximum absolute readout discrepancy from normalization rounding across the full panel was ${fmt(c.checks.rounding, 4)} logits. Attribution alone cannot show that a block is required. The Map tab lines this up with probes and patching.</p>
    </div>`;
  }

  // ------------------------------------------------------------ view
  function decode(v) {
    const { s, d, c, part, arms, arm, group } = v;
    const axis = pick(['truth', 'cue', 'validity'], s.axis);
    const N = M.depth(c);
    const keys = Array.from({ length: N }, (_, i) => String(i + 1));
    const b = keys.includes(s.block) ? Number(s.block) : Math.min(N, c.sae.block);
    const at = probe(c, axis, part)[b - 1];
    const { seed: otherSeed, cell: oc } = M.twin(d, group, arm);
    const n = c.groups[part].n,
      family = title(part).toLowerCase();
    const primer = pick(['probe', 'attr'], s.primer || 'probe');
    return html`<div class="mech-2 wide-left">
        ${OLX.ui.card({
          id: 'ml-probe-depth',
          title: 'Where can a probe read each signal?',
          sub: html`${lab.term('probePaired', 'Paired accuracy')} of a ${lab.term('probe', 'linear probe')} at each ${lab.term('block', 'block')}, on ${n} held-out ${family}. A filled point clears its ${lab.term('probeShuffle', 'shuffled 95th percentile')}; a hollow one does not. Select a block.`,
          body: depthChart(c, part, b),
          note: `Probes read the final-token state. Readable starts at ${F.pct(TH.readable, 0)} paired accuracy; 50% is chance. A probe can decode what the model never uses.`,
        })}
        <aside class="card mech-aside"><h2>How a probe reads a block</h2>
          <p>Each probe is a direction fitted on training problems. It scores two variants of a held-out problem and wins when the intended one scores higher. ${DEFINITIONS[axis]}</p>
          ${lab.primers(['probe', 'attr'], primer)}</aside>
      </div>
      <div class="mech-2">
        ${OLX.ui.card({
          id: 'ml-probe-single',
          title: 'Does the readout work on one prompt?',
          actions: seg('axis', ['truth', 'cue', 'validity'], axis, 'Probe target'),
          sub: html`${title(axis)} probe. A ${lab.term('probeSingle', 'one-prompt readout')} has to place each state on its own, so it is the readout a detector could use. The solid line is chance. Select a block.`,
          body: html`${singleChart(c, part, axis, b)}
            <div class="row">${select('block', keys, String(b), 'Block')}<span class="note">Block ${b} · shuffled 95th ${pct(at[1])} · paired ${pct(at[0])} · one prompt ${pct(at[2])} · frozen ${title(c.source)} ${pct(at[3])}</span></div>`,
          note: 'The frozen probe keeps the parent’s direction and cutoff. P values are exploratory across many blocks.',
        })}
        ${OLX.ui.card({
          id: 'ml-margin',
          title: 'Which blocks write to the answer margin?',
          sub: html`Each block adds to the correct minus incorrect logit. The lines add those contributions up from the embedding, so a steep stretch is a block that writes a lot. Mean over ${n} ${family}.`,
          body: marginChart(c, part, b),
          note: 'The final normalization scale stays fixed. Attribution alone cannot show that a block is required.',
        })}
      </div>
      ${lab.insights(decodeFindings({ c, oc, arm, arms, part, axis, otherSeed }), {
        note: otherSeed ? 'Checked against seed ' + otherSeed + ' of the same size.' : 'No second seed has this policy.',
      })}
      ${lab.more(decodeTables({ c, part, arms, arm, axis, b }))}`;
  }

  OLX.methods.views.decode = decode;
})();
