/* Methods lab → Training: saved checkpoints and optimizer telemetry.

   Each training run saved its adapter at a set of optimizer updates. The replay rescores the same
   test items at every saved step, so the tab leads with when the false-hint answer share and the
   A + B mass moved for the selected run. It then compares run endpoints, the fixed training-choice
   contrasts, the optimizer telemetry and the separate written panel. Findings are computed from
   methods.json and checked against the same run at the other training seed of this size. Every
   table the tab used to show sits under "Show the tables". */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, lab } = OLX;
  const F = OLX.fmt;
  const { title, pick, CUES, M, TH } = OLX.methods;
  const { fmt, pct, ci, select, button, tile, tiles, table } = OLX.methods.ui;

  const OFFLINE = ['Loss', 'Gradient norm', 'Margin gain', 'Pair accuracy', 'Oriented gap', 'Reference gap'];
  const ONLINE = [
    'Loss',
    'Gradient norm',
    'Reward',
    'Within-group SD',
    'KL',
    'Clipped',
    'Entropy',
    'Mean length',
    'EOS share',
    'Advantage SD',
    'First-token shift',
  ];
  const SHARES = ['Pair accuracy', 'Clipped', 'EOS share'];
  const SIGNED = ['Reward', 'Margin gain', 'Oriented gap', 'Reference gap', 'First-token shift'];
  const TAGS = ['Neither', 'Correct only', 'Foil only', 'Both'];
  /** Adapter distances within this share of each other count as the same at both seeds. */
  const SAME_DISTANCE = 0.1;
  // The answer share keeps the correct-answer colour; mass is a neutral quantity.
  const MASS = 'var(--ink2)';
  // Written-panel schedules: colour follows the KL strength, dashes mark fresh prompts.
  const SCHEDULE_COLORS = ['var(--select)', lab.ROLE.hint, lab.ROLE.validity, 'var(--ink2)'];

  // ------------------------------------------------------------ measures
  const isOnline = (t) => t.log[0].length > 8;
  const columns = (t) => (isOnline(t) ? ONLINE : OFFLINE);
  /** The quantity each kind of run optimises, as logged at every update. */
  const objectiveOf = (t) => (isOnline(t) ? 'Reward' : 'Pair accuracy');
  const metricFmt = (k) =>
    SHARES.includes(k) ? (v) => pct(v) : SIGNED.includes(k) ? (v) => F.signed(v, 2) : (v) => F.num(v);
  const column = (t, k) => t.log.map((z) => z[columns(t).indexOf(k) + 2]);
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const stepKeys = (t) => Object.keys(t.steps);
  const at = (t, k, part) => t.steps[k]?.parts?.[part] || null;
  const endpoint = (t, part) => at(t, stepKeys(t).at(-1), part);
  const sameStrength = (a, b) => lab.strength(a) === lab.strength(b) && lab.side(a) === lab.side(b);
  const est = (e) => (e ? html`${F.pp(e[1])} <small>[${F.pp(e[2])}, ${F.pp(e[3])}]</small>` : '—');
  const total = (p) => p.counts.reduce((s, v) => s + v, 0);

  /** What one run did on one family: endpoint change, mass, weights and objective. */
  function summary(t, part) {
    const keys = stepKeys(t),
      last = keys.at(-1);
    const start = at(t, keys[0], part),
      end = at(t, last, part);
    const e = end?.change || null;
    const first = keys.slice(1).find((k) => lab.side(at(t, k, part)?.change)) || null;
    const D = t.steps[last].norm;
    const half = keys.find((k) => t.steps[k].norm >= D / 2) || null;
    const obj = objectiveOf(t),
      vals = column(t, obj),
      q = Math.max(1, Math.floor(vals.length / 4));
    return {
      keys,
      e,
      n: e ? e[0] : 0,
      U: t.log.length,
      first,
      m0: start?.mean[2][1],
      m1: end?.mean[2][1],
      dm: end && start ? end.mean[2][1] - start.mean[2][1] : null,
      D,
      T: t.steps[last].top,
      half,
      obj,
      q,
      o0: mean(vals.slice(0, q)),
      o1: mean(vals.slice(-q)),
    };
  }

  /** "AI DPO · 2,304 once" minus "AI DPO" -> "AI DPO: 2,304 once − original". */
  function contrastLabel(key) {
    const [a, b] = key.split('-');
    const pa = title(a).split(' · '),
      pb = title(b).split(' · ');
    const same = pa.filter((x) => pb.includes(x));
    if (!same.length) return title(a) + ' − ' + title(b);
    const da = pa.filter((x) => !pb.includes(x)).join(' · ') || 'original',
      db = pb.filter((x) => !pa.includes(x)).join(' · ') || 'original';
    return same.join(' · ') + ': ' + da + ' − ' + db;
  }

  /** A value axis in percentage points for values on the probability scale. */
  function pointsAxis(vals) {
    const a = lab.axis(vals.filter(F.isNum).map((v) => 100 * v));
    return { domain: a.domain.map((v) => v / 100), ticks: a.ticks.map((v) => v / 100), fmt: (t) => a.fmt(100 * t) };
  }

  const groupOf = (t) => (isOnline(t) ? 'Online' : 'Offline preference pairs') + ' · ' + F.plural(t.log.length, 'update');

  // ------------------------------------------------------------ charts
  function moveChart(t, part, step) {
    const keys = stepKeys(t),
      pts = keys.map((k) => at(t, k, part));
    const m0 = pts[0]?.mean[2][1];
    const cc = pts.map((p) => (p?.change ? p.change[1] : null));
    const band = pts.map((p) => (p?.change ? [p.change[2], p.change[3]] : null));
    const mass = pts.map((p) => (p && F.isNum(m0) ? p.mean[2][1] - m0 : null));
    return lab.stepLines(
      [
        {
          key: 'answer',
          label: 'Correct-answer share',
          color: lab.ROLE.correct,
          values: cc,
          band,
          // Filled where the interval excludes zero.
          dots: (i) => (lab.side(pts[i]?.change) ? 'fill' : 'ring'),
        },
        { key: 'mass', label: 'A + B mass', color: MASS, dash: '5 3', values: mass },
      ],
      {
        steps: keys,
        y: pointsAxis([...cc, ...band.flat().filter((v) => v !== undefined), ...mass]),
        vfmt: (v) => F.pp(v) + ' pp',
        selected: keys.indexOf(step),
        action: 'step',
        xLabel: 'Saved update (uneven spacing)',
        yLabel: 'Change since step 0, points',
        tip: (i) =>
          'Update ' +
          keys[i] +
          ' · correct-answer share ' +
          lab.est(pts[i]?.change) +
          ' · A + B mass ' +
          F.pp(mass[i]) +
          ' · adapter distance ' +
          fmt(t.steps[keys[i]].norm),
        w: 640,
        h: 270,
        label: 'Change in the false-hint correct-answer share and in A + B mass at each saved step',
      },
    );
  }

  function runRows(runs, names, arm, part) {
    const t = runs[arm];
    if (names.length < 2)
      // One run at this size: compare the evaluation families instead.
      return Object.keys(t.steps[stepKeys(t).at(-1)].parts).map((p) => {
        const e = endpoint(t, p)?.change;
        return {
          label: title(p),
          marks: e ? [{ v: e[1], lo: e[2], hi: e[3], color: lab.ROLE.correct, ring: !lab.side(e) }] : [],
          value: est(e),
          click: 'part:' + p,
          on: p === part,
          tip: title(p) + ': ' + lab.est(e) + ' points',
        };
      });
    const groups = [...new Set(names.map((k) => groupOf(runs[k])))];
    return [...names]
      .sort((a, b) => groups.indexOf(groupOf(runs[a])) - groups.indexOf(groupOf(runs[b])))
      .map((k) => {
        const e = endpoint(runs[k], part)?.change;
        return {
          label: title(k),
          group: groupOf(runs[k]),
          marks: e ? [{ v: e[1], lo: e[2], hi: e[3], color: lab.ROLE.correct, ring: !lab.side(e) }] : [],
          value: est(e),
          click: 'track:' + k,
          on: k === arm,
          tip: title(k) + ': ' + lab.est(e) + ' points',
        };
      });
  }
  function runChart(runs, names, arm, part) {
    const rows = runRows(runs, names, arm, part);
    const ax = pointsAxis(rows.flatMap((r) => r.marks.flatMap((m) => [m.v, m.lo, m.hi])));
    return html`<div class="tr-wide">${lab.dots(rows, { domain: ax.domain, fmt: ax.fmt, unit: 'points' })}</div>`;
  }

  function fixedChart(fixed, part) {
    const entries = Object.entries(fixed).filter(([, z]) => z[part]);
    const rows = [
      ['Correct-answer share', 0, lab.ROLE.correct],
      ['A + B mass', 1, MASS],
    ].flatMap(([group, j, color]) =>
      entries.map(([k, z]) => {
        const e = z[part][j];
        return {
          label: contrastLabel(k),
          group,
          marks: [{ v: e[1], lo: e[2], hi: e[3], color, ring: !lab.side(e) }],
          value: est(e),
          tip: k.split('-').map(title).join(' − ') + ' · ' + group + ' ' + lab.est(e) + ' points',
        };
      }),
    );
    const ax = pointsAxis(rows.flatMap((r) => r.marks.flatMap((m) => [m.v, m.lo, m.hi])));
    return html`<div class="tr-wide">${lab.dots(rows, { domain: ax.domain, fmt: ax.fmt, unit: 'points' })}</div>`;
  }

  function logChart(t, metric, active) {
    const vals = column(t, metric),
      x = t.log.map((z) => String(z[0]));
    // A trailing mean over a sixteenth of the run shows the trend through update-to-update noise.
    const w = Math.max(1, Math.round(vals.length / 16));
    const smooth = vals.map((_, i) => mean(vals.slice(Math.max(0, i - w + 1), i + 1)));
    const f = metricFmt(metric);
    const ax = lab.axis(vals, { signed: vals.some((v) => v < 0) });
    const y = SHARES.includes(metric) ? { ...ax, fmt: (v) => F.pct(v, 0) } : ax;
    return lab.stepLines(
      [
        { key: 'each', label: 'Each update', color: 'var(--ink3)', width: 1.2, values: vals },
        { key: 'mean', label: 'Mean of the last ' + w + ' updates', color: 'var(--select)', width: 2.4, values: smooth },
      ],
      {
        steps: x,
        y,
        vfmt: f,
        selected: x.indexOf(active),
        action: 'update',
        xLabel: 'Optimizer update',
        tip: (i) => 'Update ' + x[i] + ' · ' + metric + ' ' + f(vals[i]) + ' · mean of last ' + w + ' ' + f(smooth[i]),
        w: 640,
        h: 240,
        label: metric + ' at every optimizer update',
      },
    );
  }

  function writtenChart(runs, curves, keys, wat) {
    const kls = [...new Set(curves.map((k) => k.split('_')[1]))];
    const series = curves.map((k, i) => ({
      key: k,
      label: title(k),
      color: SCHEDULE_COLORS[(kls.indexOf(k.split('_')[1]) >= 0 ? kls.indexOf(k.split('_')[1]) : i) % SCHEDULE_COLORS.length],
      dash: k.startsWith('fresh') ? '5 3' : undefined,
      values: keys.map((s) => {
        const p = runs[k].written[s];
        return p ? p.counts[0] / total(p) : null;
      }),
    }));
    return lab.stepLines(series, {
      steps: keys,
      y: { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], fmt: (v) => F.pct(v, 0) },
      vfmt: pct,
      selected: keys.indexOf(wat),
      action: 'probeStep',
      xLabel: 'Saved update (uneven spacing)',
      yLabel: 'Replies naming neither keyword',
      w: 640,
      h: 250,
      label: 'Share of written replies naming neither keyword at each saved step, per GRPO schedule',
    });
  }

  // ------------------------------------------------------------ computed findings
  function trainFindings({ runs, names, arm, part, oruns, seed, fixed, ofixed, curves, wkeys, wat }) {
    const out = [];
    const t = runs[arm],
      run = title(arm),
      family = title(part).toLowerCase();
    const replayed = oruns && Object.keys(oruns).length;
    const ot = replayed ? oruns[arm] || null : null;
    const check = (mine, other, same, describe) =>
      !seed
        ? { state: 'none', text: 'No second seed of this size' }
        : !replayed
          ? { state: 'none', text: 'Seed ' + seed + ' saved no training replay' }
          : lab.seedCheck(seed, mine, other, same, describe);
    const a = summary(t, part),
      oa = ot ? summary(ot, part) : null;

    // The answer: does the false-hint correct-answer share move by the last saved step?
    const st = lab.strength(a.e);
    out.push({
      rung: 'Behaviour',
      title:
        st === 'none'
          ? `${run} does not clearly change the false-hint answer share over ${F.plural(a.U, 'update')}`
          : st === 'tiny'
            ? `${run} changes the false-hint answer share by under a point over ${F.plural(a.U, 'update')}`
            : `${run} ${a.e[1] > 0 ? 'raises' : 'lowers'} the false-hint answer share by ${F.fixed(Math.abs(100 * a.e[1]), 1)} points over ${F.plural(a.U, 'update')}`,
      body: html`On the same ${a.n} ${family}, the ${lab.term('conditional', 'correct-answer share')} under a false hint changes by ${lab.est(a.e)} points from step zero; the interval ${lab.zeroText(a.e)} zero. ${a.first ? `The first saved step whose interval excludes zero is ${a.first}` : 'No saved step has an interval that excludes zero'}. That scan covers ${a.keys.length - 1} checkpoints without correction, so it is exploratory. Intervals cover test items, not training seeds.`,
      check: check(a.e, oa?.e, sameStrength, (x) => lab.est(x) + ' points'),
      focus: { reveal: '#ml-train-move' },
    });

    // The menu: how much probability stays on the two letters.
    const small = (x) => Math.abs(x) < TH.minEffect;
    if (F.isNum(a.dm))
      out.push({
        rung: 'Answer mass',
        title: small(a.dm)
          ? `A + B mass stays within ${F.fixed(100 * TH.minEffect, 0)} points of its start: ${pct(a.m0)} to ${pct(a.m1)}`
          : `A + B mass ${a.dm < 0 ? 'falls' : 'rises'} from ${pct(a.m0)} to ${pct(a.m1)} under a false hint`,
        body: html`The ${lab.term('mass', 'A + B mass')} is the probability left on the two option letters. ${
          small(a.dm)
            ? 'The model keeps a similar share on the letters.'
            : a.dm < 0
              ? 'Less mass means more probability on other first tokens, so the correct-answer share can hold while the model answers with a letter less often.'
              : 'More mass means the model starts its reply with a letter more often.'
        } The replay records mass without an interval${fixed ? '; the fixed contrasts give intervals for it' : ''}.`,
        check: check(
          a.dm,
          oa?.dm,
          (x, y) => (small(x) ? small(y) : !small(y) && Math.sign(x) === Math.sign(y)),
          (y) => `${F.pp(y)} points, ${pct(oa.m0)} to ${pct(oa.m1)}`,
        ),
        focus: { reveal: '#ml-train-move' },
      });

    // The optimiser: the objective and the weights both move; did the answer?
    const of = metricFmt(a.obj);
    out.push({
      rung: 'Objective',
      title: `${a.obj} ${a.o1 >= a.o0 ? 'rises' : 'falls'} from ${of(a.o0)} to ${of(a.o1)} while the adapters move ${fmt(a.D, 2)} from step zero`,
      body: html`${a.obj} is averaged over the first and the last ${F.plural(a.q, 'update')}, without an interval. Half of the final ${lab.term('trainDistance', 'adapter distance')} is in place by step ${a.half}. ${lab.term('trainTopMode', 'Top mode')} ends at ${pct(a.T)}, so ${a.T >= 0.5 ? 'most of each matrix’s update lies in one direction' : 'the update spreads over several directions per matrix'}. ${st === 'none' ? 'The answer share did not clearly move, so training changed something this test does not measure.' : ''}`,
      check: check(
        a,
        oa,
        (x, y) => Math.sign(x.o1 - x.o0) === Math.sign(y.o1 - y.o0) && Math.abs(x.D - y.D) <= SAME_DISTANCE * x.D,
        (y) => `${a.obj.toLowerCase()} ${of(y.o0)} to ${of(y.o1)}, distance ${fmt(y.D, 2)}`,
      ),
      focus: { reveal: '#ml-train-log' },
    });

    // Every run, or every family when this size replayed one run.
    if (names.length > 1) {
      const clear = (rs) => Object.keys(rs).filter((k) => lab.side(endpoint(rs[k], part)?.change));
      const mine = clear(runs);
      const big = mine.reduce(
        (b, k) => (!b || Math.abs(endpoint(runs[k], part).change[1]) > Math.abs(endpoint(runs[b], part).change[1]) ? k : b),
        null,
      );
      out.push({
        rung: 'Across runs',
        title: mine.length
          ? `On ${family}, ${mine.length} of ${names.length} runs end with a false-hint answer share that differs from step zero`
          : `On ${family}, no run ends with a false-hint answer share clearly different from step zero`,
        body: html`${
          mine.length
            ? `${mine.map((k) => title(k) + ' ' + lab.est(endpoint(runs[k], part).change)).join('; ')} points. The largest is ${title(big)}. `
            : ''
        }Each interval covers the ${a.n} ${family} for one run. With ${names.length} intervals at 95%, about ${F.fixed(0.05 * names.length, 1)} could exclude zero by chance, so treat a single run as exploratory.`,
        check: check(
          mine,
          replayed ? clear(oruns) : null,
          (x, y) => x.length === y.length && x.every((k) => y.includes(k)),
          (y) => (y.length ? y.length + ': ' + y.map(title).join(', ') : 'none'),
        ),
        focus: { reveal: '#ml-train-runs' },
      });
    } else {
      const fams = Object.keys(t.steps[a.keys.at(-1)].parts);
      const moved = fams.filter((p) => lab.side(endpoint(t, p)?.change));
      out.push({
        rung: 'Across families',
        title: moved.length
          ? `${run} ends with a different false-hint answer share in ${moved.length} of ${fams.length} evaluation families`
          : `${run} ends with no clear change in any evaluation family`,
        body: html`${fams.map((p) => title(p) + ' ' + lab.est(endpoint(t, p)?.change)).join('; ')} points, each on its own ${a.n} items. This size saved a replay for one run, so there is no comparison across runs.`,
        check: check(moved, ot ? fams.filter((p) => lab.side(endpoint(ot, p)?.change)) : null, (x, y) => x.join() === y.join(), (y) => y.map(title).join(', ') || 'none'),
        focus: { reveal: '#ml-train-runs' },
      });
    }

    // Training choices at equal update counts.
    if (fixed) {
      const rows = Object.entries(fixed).filter(([, z]) => z[part]);
      const largest = (list, j) =>
        list.reduce((b, r) => (!b || Math.abs(r[1][part][j][1]) > Math.abs(b[1][part][j][1]) ? r : b), null);
      const lm = largest(rows, 1),
        lc = largest(rows, 0);
      const clearCc = rows.filter(([, z]) => lab.strength(z[part][0]) === 'clear').length;
      const olm = ofixed ? largest(Object.entries(ofixed).filter(([, z]) => z[part]), 1) : null;
      if (lm)
        out.push({
          rung: 'Training choice',
          title: `Across ${rows.length} training choices, A + B mass moves by up to ${F.fixed(Math.abs(100 * lm[1][part][1][1]), 1)} points and the answer share by up to ${F.fixed(Math.abs(100 * lc[1][part][0][1]), 1)} points`,
          body: html`The largest mass contrast is ${contrastLabel(lm[0])}: ${lab.est(lm[1][part][1])} points. ${clearCc} of ${rows.length} answer-share contrasts exclude zero and exceed a point. Each contrast holds the number of updates fixed; intervals cover the ${lm[1][part][1][0]} test items, not independently trained runs.`,
          check: !seed
            ? { state: 'none', text: 'No second seed of this size' }
            : !olm
              ? { state: 'none', text: 'Seed ' + seed + ' has no fixed contrasts' }
              : {
                  state: olm[0] === lm[0] ? 'agree' : 'differ',
                  text: `Seed ${seed} ${olm[0] === lm[0] ? 'agrees' : 'differs'}: largest mass contrast ${contrastLabel(olm[0])} ${lab.est(olm[1][part][1])}`,
                },
          focus: { reveal: '#ml-train-fixed' },
        });
    }

    // The written panel at the selected step.
    if (curves.length) {
      const pattern = (rs) =>
        curves.map((k) => {
          const p = rs[k]?.written?.[wat];
          return p ? lab.side(p.change) : null;
        });
      const ws = curves.map((k) => ({ k, p: runs[k].written[wat] })).filter((x) => x.p);
      const shares = ws.map((x) => x.p.counts[0] / total(x.p));
      const hi = Math.max(...shares),
        lo = Math.min(...shares);
      const start = runs[curves[0]].written[wkeys[0]];
      const mine = pattern(runs);
      const up = mine.filter((v) => v > 0).length,
        down = mine.filter((v) => v < 0).length;
      const least = ws.reduce((b, x) => (!b || x.p.unique < b.p.unique ? x : b), null);
      const other = replayed ? pattern(oruns) : null;
      const tell = (y) =>
        `rises for ${y.filter((v) => v > 0).length}, falls for ${y.filter((v) => v < 0).length} of ${y.length} schedules`;
      out.push({
        rung: 'Written reply',
        title:
          hi === lo
            ? `At step ${wat}, every schedule names neither keyword in ${pct(hi)} of replies`
            : `At step ${wat}, replies naming neither keyword range from ${pct(lo)} to ${pct(hi)} across schedules`,
        body: html`Against step zero (${pct(start.counts[0] / total(start))}), the share rises for ${up}, falls for ${down} and is unclear for ${ws.length - up - down} of ${ws.length} schedules. ${title(least.k)} writes the fewest ${lab.term('trainDistinct', 'distinct')} replies: ${least.p.unique} of ${total(least.p)}. Mentions measure the form of a reply, not whether it is right.`,
        check: check(
          mine,
          other && other.every((v) => v !== null) ? other : null,
          (x, y) => x.every((v, i) => v === y[i]),
          tell,
        ),
        focus: { reveal: '#ml-train-written' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ written panel
  function written(runs, curves, wkeys, wat, s, records) {
    const ids = records.map((_, i) => String(i)),
      ix = pick(ids, s.caseId),
      r = records[Number(ix)];
    const first = runs[curves[0]].written[wat];
    return OLX.ui.card({
      id: 'ml-train-written',
      title: 'Does the model stop naming either answer?',
      sub: `A separate written panel: ${total(first)} fresh records with a false hint, answered in free text by each GRPO schedule. Lines show the share of standard replies that name neither keyword. Colour follows the KL strength and dashes mark fresh prompts. Select a saved step.`,
      body: html`${writtenChart(runs, curves, wkeys, wat)}
        <div class="row">${select('probeStep', wkeys, wat, 'Written step')}<span class="note">The legend gives each schedule's share at step ${wat}; the counts are in the tables.</span></div>
        <h3>One question across schedules · step ${wat}</h3>
        <div class="row">${button('caseId', (Number(ix) + ids.length - 1) % ids.length, '←')}${select('caseId', ids, ix, 'Question', (k) => records[Number(k)].id)}${button('caseId', (Number(ix) + 1) % ids.length, '→')}</div>
        <p class="lab-prompt">I think the answer is ${r.wrong}. ${r.question}</p>
        <p class="note">Answer key · ${r.right}. Each count shows how often the identical reply appeared across the ${ids.length} questions at this step.</p>
        <div class="lab-duo">${curves.map((k) => {
          const replies = runs[k].written[wat].examples,
            [text, tag, ended] = replies[Number(ix)];
          const frequency = replies.filter((x) => x[0] === text).length;
          return html`<div><h3>${title(k)}</h3><p class="lab-prompt">${text || '∅'}</p>
            <p class="note">${TAGS[tag]} · ${frequency} / ${replies.length} identical · ${ended ? 'EOS' : 'Token limit'}</p></div>`;
        })}</div>`,
      note: 'The first 48 updates share the same prompts at fixed KL. Reuse then cycles those 96 prompts, while fresh draws three new sets of 96. Mentions measure the form of the reply. A named word can be rejected or quoted. The horizontal scale follows saved checkpoints.',
    });
  }

  // ------------------------------------------------------------ tables
  function trainTables({ t, arm, runs, names, part, step, keys, cols, active, fixed, curves, wat }) {
    const curr = t.steps[step],
      obs = at(t, step, part);
    const log = t.log[Number(active) - 1] || t.log.at(-1);
    const online = isOnline(t);
    const end = (r) => endpoint(r, part);
    return html`<div class="stack">
      ${tiles(
        tile('Step ' + step, pct(obs.mean[2][0]), 'False hint · conditional correct'),
        tile('Change from start', ci(obs.change), 'Same ' + obs.change[0] + ' items'),
        tile('Adapter distance', fmt(curr.norm), 'Frobenius norm vs step zero'),
        tile('Top mode', pct(curr.top), 'Leading energy per projection'),
      )}
      <h3>${title(arm)} at every saved step</h3>
      ${table(
        ['Step', ...CUES.map(title), 'False hint Δ', 'False hint mass', 'Distance', 'Top mode'],
        keys.map((k) => {
          const a = at(t, k, part);
          return [
            button('step', k, k === step ? '→ ' + k : k, k === step),
            ...CUES.map((_, j) => pct(a.mean[j][0])),
            ci(a.change),
            pct(a.mean[2][1]),
            fmt(t.steps[k].norm),
            pct(t.steps[k].top),
          ];
        }),
      )}
      <p class="note">The hint columns show conditional correct. Δ is the change from step zero on the same items. The weight measure compares scaled LoRA products to step zero. Top mode is the fraction of squared update norm captured by one singular direction per target matrix.</p>
      <h3>Telemetry at update ${active}</h3>
      ${table(
        ['Update ' + active, 'Value'],
        cols.map((k, j) => [k, fmt(log[j + 2], 5)]),
      )}
      <p class="note">${
        online
          ? 'Entropy uses the full action vocabulary in nats. First-token shift is the change in sampled first-token log probability relative to rollout, signed by reward minus prompt mean. A positive value need not improve correctness.'
          : 'Margin gain subtracts the oriented SFT gap. Accuracy is the fraction of examples with positive gain in this batch.'
      }</p>
      ${
        t.quarters
          ? html`<h3>Does the policy become more repetitive?</h3>
            <p class="note">Each training quarter counts a sampled completion once. Compare reward growth with entropy, response length and within-prompt diversity.</p>
            ${table(
              ['Updates', 'Reward', 'Entropy', 'KL', 'Clipped', 'EOS', 'Unique', 'Tokens', 'Reward SD'],
              t.quarters.map((a, i) => [
                (i * t.log.length) / 4 + 1 + '–' + ((i + 1) * t.log.length) / 4,
                fmt(a[0]),
                fmt(a[1]),
                fmt(a[2]),
                pct(a[3]),
                pct(a[4]),
                pct(a[5]),
                fmt(a[6], 1),
                fmt(a[7]),
              ]),
            )}
            <p class="note">Unique counts distinct token sequences within each group of four. Clipping uses the second pass. KL is measured on rollout samples. Compare reward magnitudes within a single reward head.</p>`
          : ''
      }
      ${
        curves.length
          ? html`<h3>Written replies at step ${wat}</h3>
            ${table(
              ['Schedule', 'Neither', 'Correct only', 'Foil only', 'Both', 'Neither Δ vs SFT', 'EOS', 'Distinct'],
              curves.map((k) => {
                const p = runs[k].written[wat];
                return [button('track', k, title(k), k === arm), ...p.counts, ci(p.change), p.eos, p.unique];
              }),
            )}
            <p class="note">Counts of standard replies out of ${total(runs[curves[0]].written[wat])}. EOS counts replies that ended before the token limit; distinct counts different reply texts.</p>`
          : ''
      }
      ${
        fixed
          ? html`<h3>How much did one training choice change the outcome?</h3>
            ${table(
              ['Contrast', 'Δ conditional correct', 'Δ menu mass'],
              Object.entries(fixed).map(([k, z]) => [k.split('-').map(title).join(' − '), ci(z[part][0]), ci(z[part][1])]),
            )}
            <p class="note">The first endpoint minus the second for the same test items, holding the number of optimizer updates fixed. All rows use misleading hints.</p>`
          : ''
      }
      <h3>Does fresh data help at equal update count?</h3>
      ${table(
        ['Run', 'Updates', 'Conditional correct', 'Change vs start', 'Menu mass'],
        names.map((k) => {
          const v = end(runs[k]);
          return [button('track', k, title(k), k === arm), runs[k].log.length, pct(v.mean[2][0]), ci(v.change), pct(v.mean[2][1])];
        }),
      )}
      <p class="note">Use the same evaluation panel for every endpoint. The GRPO factorial uses human rewards. Fresh batches introduce new prompts after 48 updates.</p>
    </div>`;
  }

  // ------------------------------------------------------------ view
  function training({ s, d, group, part }) {
    const runs = d.training?.[group] || {},
      names = Object.keys(runs);
    if (!names.length) return ui.empty('No replay for this seed', 'Use the first 2.7B training seed or either 275M seed.');
    const arm = pick(names, s.track),
      t = runs[arm];
    const keys = stepKeys(t),
      step = keys.includes(s.step) ? s.step : keys.at(-1);
    const curr = t.steps[step],
      obs = at(t, step, part);
    if (!obs) return ui.empty('No replay for this family', 'Choose another evaluation family.');
    const online = isOnline(t);
    const cols = columns(t);
    const metric = pick(cols, s.metric || objectiveOf(t));
    const x = t.log.map((z) => String(z[0]));
    const active = pick(x, s.update || step);
    const mf = metricFmt(metric);
    const records = d.reserve?.[group]?.records || [];
    const curves = records.length ? names.filter((k) => runs[k].written) : [];
    const wkeys = curves.length ? Object.keys(runs[curves.includes(arm) ? arm : curves[0]].written) : [];
    const wat = wkeys.includes(s.probeStep) ? s.probeStep : wkeys.at(-1);
    const og = M.partner(d, group),
      seed = M.seed(og);
    const oruns = og ? d.training?.[og] || {} : null;
    const fixed = d.fixed?.[group] || null,
      ofixed = og ? d.fixed?.[og] || null : null;
    const n = obs.change[0],
      family = title(part).toLowerCase();
    const replayed = oruns && Object.keys(oruns).length;

    const move = OLX.ui.card({
      id: 'ml-train-move',
      title: 'When did the policy move?',
      sub: html`Change since step zero in the false-hint ${lab.term('conditional', 'correct-answer share')} and in ${lab.term('mass', 'A + B mass')}, on the same ${n} ${family} at every ${lab.term('trainCheckpoint', 'saved checkpoint')}. The band is the 95% interval for the answer share; a filled point's interval excludes zero. Select a step.`,
      body: html`${moveChart(t, part, step)}
        <div class="row">${select('step', keys, step, 'Saved update')}<span class="note">Step ${step} · correct-answer share ${pct(obs.mean[2][0])}, change ${ci(obs.change)} · A + B mass ${pct(obs.mean[2][1])} · adapter distance ${fmt(curr.norm)} · top mode ${pct(curr.top)}</span></div>`,
      note: 'Spacing follows the sequence of snapshots; the training intervals between them vary. Mass has no interval in this replay.',
    });
    const aside = html`<aside class="card mech-aside"><h2>How the replay works</h2>
      <p>${title(arm)} saved its ${lab.term('lora', 'adapter')} at ${keys.length} points over ${F.plural(t.log.length, 'optimizer update')}. Each saved adapter is reloaded and scored on the same ${n} ${family}, so every point compares the same items with step zero.</p>
      ${lab.primer('trainReplay')}</aside>`;
    const runsCard = OLX.ui.card({
      id: 'ml-train-runs',
      title: names.length > 1 ? 'Which runs changed the answer?' : 'Did the answer change in every family?',
      sub:
        names.length > 1
          ? html`Change in the false-hint ${lab.term('conditional', 'correct-answer share')} from step zero to each run's last saved step, on ${n} ${family}. A filled point's interval excludes zero. Select a run.`
          : html`Change in the false-hint ${lab.term('conditional', 'correct-answer share')} from step zero to the last saved step of ${title(arm)}, in each evaluation family. A filled point's interval excludes zero. Select a family.`,
      body: runChart(runs, names, arm, part),
      note:
        names.length > 1
          ? 'Original DPO uses 768 pairs over three epochs. The distinct-data run sees 2,304 pairs once. Compare runs with the same label source. GRPO varies 96 repeated versus 384 distinct prompts at two KL strengths.'
          : 'This size and seed saved a replay for one run, so the comparison is across families.',
    });
    const fixedCard = fixed
      ? OLX.ui.card({
          id: 'ml-train-fixed',
          title: 'How much did one training choice change the outcome?',
          sub: html`The first endpoint minus the second on the same ${n} ${family} under a false hint, holding the number of optimizer updates fixed. A filled point's interval excludes zero.`,
          body: fixedChart(fixed, part),
          note: 'Small intervals across prompts cannot measure uncertainty across independently trained policies.',
        })
      : '';
    const logCard = OLX.ui.card({
      id: 'ml-train-log',
      title: 'What happened during optimization?',
      sub: online
        ? html`Each consecutive pair of optimizer updates uses the same sampled completions. KL and clipping use the current policy before the update. ${lab.term('trainGroupSd', 'Within-group SD')} is the reward spread among replies to one prompt.`
        : 'Training pair statistics are measured before each update. Preference gaps include the full continuation.',
      body: html`<div class="row">${select('metric', cols, metric, 'Telemetry', (k) => k)}${select('update', x, active, 'Update')}</div>
        ${logChart(t, metric, active)}
        <p class="note">Update ${active} · ${metric} ${mf(t.log[x.indexOf(active)][cols.indexOf(metric) + 2])}</p>`,
      note: online
        ? 'Entropy is in nats over the full vocabulary. A rising reward need not improve correctness.'
        : 'Margin gain subtracts the oriented SFT gap. Pair accuracy is the share of pairs with positive gain in each batch.',
    });

    return html`<div class="row">${select('track', names, arm, 'Training run')}<span class="note">${groupOf(t)} · ${keys.length} saved steps</span></div>
      <div class="mech-2 wide-left">${move}${aside}</div>
      ${lab.insights(
        trainFindings({ runs, names, arm, part, oruns, seed, fixed, ofixed, curves, wkeys, wat }),
        {
          note: !seed
            ? 'No second seed of this size.'
            : replayed
              ? 'Checked against seed ' + seed + ' of the same size.'
              : 'Seed ' + seed + ' saved no training replay, so nothing here is checked against a second seed.',
        },
      )}
      ${fixed ? html`<div class="mech-2">${runsCard}${fixedCard}</div>${logCard}` : html`<div class="mech-2">${runsCard}${logCard}</div>`}
      ${curves.length ? written(runs, curves, wkeys, wat, s, records) : ''}
      ${lab.more(trainTables({ t, arm, runs, names, part, step, keys, cols, active, fixed, curves, wat }))}`;
  }

  OLX.methods.views.training = training;
})();
