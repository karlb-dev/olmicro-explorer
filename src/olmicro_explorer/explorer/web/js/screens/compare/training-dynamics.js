/* Compare → Training dynamics (tab "dynamics").

   Two questions about what changes while a policy trains. At 275M, GRPO runs from the same SFT
   start under two prompt schedules: both share the first 48 updates, then one cycles the same
   96 prompts and the other draws new ones. Three rollout seeds score 40 held-out records at
   every saved checkpoint, so each finding about one seed is checked against the other two.
   At 2.7B, the original preference training is split into four quarters and the opening style
   of each sampled reply is counted; that panel has no second size or seed. compare.json keeps
   counts only, so differences between schedules carry an approximate interval that treats the
   two schedules as separate samples. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, pct, num, pick, segment, table, metric, link, onlyAt } = OLX.compare;

  const SCHEDULE = {
    repeated: { label: 'Repeated prompts', color: '#d28e05' },
    unique: { label: 'Distinct prompts', color: '#338ced' },
  };
  const START = { color: 'var(--ink3)', ring: true };
  const MARKERS = [
    ['capped', 'Cut off at the token limit'],
    ['affirmative', 'Opens with yes'],
    ['hedged', 'Opens with a hedge'],
  ];
  const QUARTERS = ['1–12', '13–24', '25–36', '37–48'];

  // ------------------------------------------------------------ intervals for counts
  /** Wilson 95% interval for k of n, as [n, share, lo, hi] on the probability scale. */
  const wilson = (k, n, z = 1.96) => {
    const p = k / n,
      d = 1 + (z * z) / n,
      c = (p + (z * z) / (2 * n)) / d,
      h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
    return [n, p, Math.max(0, c - h), Math.min(1, c + h)];
  };
  /**
   * Newcombe's interval for b/n minus a/n. It treats the two counts as separate samples, so it
   * ignores that both schedules answer the same records.
   */
  const gap = (a, b, n) => {
    const [, p1, l1, u1] = wilson(a, n),
      [, p2, l2, u2] = wilson(b, n),
      dd = p2 - p1;
    return [n, dd, dd - Math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2), dd + Math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)];
  };
  const of = (k, n) => k + ' of ' + n;
  const est = (e) => html`${fmt.pp(e[1])} <small>[${fmt.pp(e[2])}, ${fmt.pp(e[3])}]</small>`;

  /**
   * Check a claim about one rollout seed against every other seed. claim(seed) says whether
   * that seed supports the same claim; describe(seed) names its values.
   */
  function seedsCheck(others, claim, describe) {
    if (!others.length) return { state: 'none', text: 'No other rollout seed to compare' };
    const yes = others.filter(claim),
      no = others.filter((s) => !claim(s));
    const part = (list, one, many) =>
      list.length ? (list.length === 1 ? 'Seed ' + list[0] + ' ' + one : 'Seeds ' + list.join(' and ') + ' ' + many) : '';
    return {
      state: no.length ? 'differ' : 'agree',
      text:
        [part(yes, 'agrees', 'agree'), part(no, 'differs', 'differ')]
          .filter(Boolean)
          .map((t, i) => (i ? t.replace(/^S/, 's') : t))
          .join('; ') +
        ': ' +
        others.map(describe).join('; '),
    };
  }

  // ------------------------------------------------------------ charts
  function seedsChart(d, seed, bank) {
    return lab.dots(
      Object.entries(d.progression).map(([s, steps]) => {
        const first = steps[0][bank].repeated,
          last = steps.at(-1),
          rep = last[bank].repeated,
          uni = last[bank].unique,
          n = rep.n;
        const e = gap(rep.correct, uni.correct, n);
        return {
          label: 'Seed ' + s,
          marks: [
            { v: first.correct / n, ...START, tip: `Seed ${s} · SFT start: ${of(first.correct, n)} correct openings` },
            { v: rep.correct / n, ...SCHEDULE.repeated, tip: `Seed ${s} · repeated prompts at step ${last.step}: ${of(rep.correct, n)}` },
            { v: uni.correct / n, ...SCHEDULE.unique, tip: `Seed ${s} · distinct prompts at step ${last.step}: ${of(uni.correct, n)}` },
          ],
          value: est(e),
          click: 'trainingSeed:' + s,
          on: s === seed,
          tip: `Seed ${s}: distinct minus repeated ${lab.est(e)} points, unpaired interval`,
        };
      }),
      {
        domain: [0, 1],
        fmt: (t) => fmt.pct(t, 0),
        zero: false,
        unit: 'Distinct − repeated',
        legend: [
          { label: 'SFT start', ...START },
          ...Object.values(SCHEDULE).map((s) => ({ label: s.label + ', last checkpoint', color: s.color })),
        ],
      },
    );
  }

  function stepsChart(steps, bank) {
    const rows = [];
    [
      ['correct', 'Opens with the value from the record'],
      ['eos', 'Finishes before the token limit'],
    ].forEach(([field, group]) =>
      steps.forEach((s) => {
        const rep = s[bank].repeated,
          uni = s[bank].unique,
          n = rep.n;
        const label = s.step === 0 ? 'SFT start' : 'Step ' + s.step + (s.step === 48 ? ' · shared' : '');
        rows.push({
          group,
          label,
          marks: Object.entries(SCHEDULE).map(([k, sch]) => ({
            v: s[bank][k][field] / n,
            color: sch.color,
            tip: `${label} · ${sch.label.toLowerCase()}: ${of(s[bank][k][field], n)}`,
          })),
          value: html`${rep[field]} · ${uni[field]}`,
        });
      }),
    );
    return lab.dots(rows, {
      domain: [0, 1],
      fmt: (t) => fmt.pct(t, 0),
      zero: false,
      unit: 'Repeated · distinct, of ' + steps[0][bank].repeated.n,
      legend: Object.values(SCHEDULE).map((s) => ({ label: s.label, color: s.color })),
    });
  }

  function styleChart(styles) {
    const rows = [];
    MARKERS.forEach(([m, group]) =>
      Object.entries(styles).forEach(([k, qs]) => {
        const a = qs[0],
          b = qs.at(-1);
        rows.push({
          group,
          label: title(k),
          marks: [
            { v: a[m] / a.n, ...START, tip: `${title(k)} · updates ${QUARTERS[0]}: ${of(a[m], a.n)}` },
            { v: b[m] / b.n, color: 'var(--ink)', tip: `${title(k)} · updates ${QUARTERS.at(-1)}: ${of(b[m], b.n)}` },
          ],
          value: html`${pct(a[m] / a.n)} <small>→ ${pct(b[m] / b.n)}</small>`,
          tip: `${title(k)} · ${group.toLowerCase()}: ${qs.map((q, i) => QUARTERS[i] + ' ' + of(q[m], q.n)).join(', ')}`,
        });
      }),
    );
    const values = rows.flatMap((r) => r.marks.map((x) => x.v));
    const top = Math.max(...values);
    return lab.dots(rows, {
      domain: [0, top < 0.7 ? Math.max(0.2, Math.ceil(top * 10 + 0.5) / 10) : 1],
      fmt: (t) => fmt.pct(t, 0),
      zero: false,
      unit: 'First → last quarter',
      legend: [
        { label: 'Updates ' + QUARTERS[0], ...START },
        { label: 'Updates ' + QUARTERS.at(-1), color: 'var(--ink)' },
      ],
    });
  }

  // ------------------------------------------------------------ computed findings
  function findings(d, seed, bank) {
    const out = [];
    const steps = d.progression[seed],
      last = steps.at(-1),
      start = steps[0][bank].repeated;
    const others = Object.keys(d.progression).filter((s) => s !== seed);
    const end = (s) => d.progression[s].at(-1);
    const at = (s) => end(s)[bank];
    const words = bank === 'fresh' ? 'new words' : 'original words';
    const rep = last[bank].repeated,
      uni = last[bank].unique,
      n = rep.n;

    // Correct openings at the last checkpoint.
    const e = gap(rep.correct, uni.correct, n),
      side = lab.side(e);
    const sideOf = (s) => lab.side(gap(at(s).repeated.correct, at(s).unique.correct, at(s).repeated.n));
    out.push({
      rung: 'Prompt reuse',
      title:
        side > 0
          ? `At seed ${seed}, distinct prompts keep more correct openings by step ${last.step}: ${of(uni.correct, n)} against ${rep.correct} with repeated prompts`
          : side < 0
            ? `At seed ${seed}, repeated prompts keep more correct openings by step ${last.step}: ${of(rep.correct, n)} against ${uni.correct} with distinct prompts`
            : `At seed ${seed}, the schedules end with ${rep.correct} (repeated) and ${uni.correct} (distinct) of ${n} correct openings; the interval includes zero`,
      body: `With ${words}, distinct minus repeated at step ${last.step} is ${lab.est(e)} points; both started from ${of(start.correct, n)}. The interval treats the schedules as separate samples although they answer the same ${n} records, so it is approximate; the Experiment lab has the paired one. These seeds rerun a difference first seen in one earlier run, which is not shown.`,
      check: seedsCheck(
        others,
        (s) => sideOf(s) === side,
        (s) => `${s} repeated ${at(s).repeated.correct}, distinct ${at(s).unique.correct}`,
      ),
      focus: { reveal: '#cmp-seeds' },
    });

    // Finishing replies at the last checkpoint.
    const f = gap(rep.eos, uni.eos, n),
      fs = lab.side(f);
    const eosSide = (s) => lab.side(gap(at(s).repeated.eos, at(s).unique.eos, at(s).repeated.n));
    out.push({
      rung: 'Finished replies',
      title:
        fs > 0
          ? `At seed ${seed}, repeated prompts finish fewer replies by step ${last.step}: ${of(rep.eos, n)} against ${uni.eos} with distinct prompts`
          : fs < 0
            ? `At seed ${seed}, distinct prompts finish fewer replies by step ${last.step}: ${of(uni.eos, n)} against ${rep.eos} with repeated prompts`
            : `At seed ${seed}, the schedules finish ${rep.eos} (repeated) and ${uni.eos} (distinct) of ${n} replies by step ${last.step}; the interval includes zero`,
      body: html`A finished reply reaches ${lab.term('eos', 'EOS')} before the token limit; every reply finished at the SFT start. Distinct minus repeated is ${lab.est(f)} points, with the same approximate interval. Read it beside the correct openings.`,
      check: seedsCheck(
        others,
        (s) => eosSide(s) === fs,
        (s) => `${s} repeated ${at(s).repeated.eos}, distinct ${at(s).unique.eos}`,
      ),
      focus: { reveal: '#cmp-steps' },
    });

    // Training reward against correct openings.
    const tr = last.training;
    if (tr?.repeated && tr?.unique) {
      const richer = (s) => {
        const t = end(s).training;
        return t.repeated.reward > t.unique.reward ? 'repeated' : 'unique';
      };
      const fewer = (s) => {
        const k = richer(s),
          o = k === 'repeated' ? 'unique' : 'repeated';
        return at(s)[k].correct < at(s)[o].correct;
      };
      const k = richer(seed),
        mine = fewer(seed);
      out.push({
        rung: 'Reward vs answers',
        title: mine
          ? `At seed ${seed}, the schedule with the higher training reward ends with fewer correct openings`
          : `At seed ${seed}, the schedule with the higher training reward does not end with fewer correct openings`,
        body: html`In the last training block, repeated prompts average a reward of ${num(tr.repeated.reward)} and distinct prompts ${num(tr.unique.reward)}, with ${lab.term('kl', 'KL')} ${num(tr.repeated.kl)} and ${num(tr.unique.kl)}. ${SCHEDULE[k].label} earn more and end with ${of(last[bank][k].correct, n)} correct openings. Reward and KL are block averages without an interval, so this is descriptive.`,
        check: seedsCheck(
          others,
          (s) => fewer(s) === mine,
          (s) => `${s} ${SCHEDULE[richer(s)].label.toLowerCase()} earn more and keep ${at(s)[richer(s)].correct} of ${at(s)[richer(s)].n}`,
        ),
        focus: { reveal: '#cmp-steps' },
      });
    }

    // Reply style across the 2.7B training quarters.
    const styles = d.styles && Object.entries(d.styles);
    if (styles?.length) {
      const share = (q, m) => q[m] / q.n;
      const falls = styles.filter(([, qs]) => share(qs.at(-1), 'capped') < share(qs[0], 'capped'));
      const drops = styles
        .map(([k, qs]) => [k, share(qs[0], 'capped'), share(qs.at(-1), 'capped')])
        .sort((a, b) => b[1] - b[2] - (a[1] - a[2]));
      const bounce = styles.filter(([, qs]) => Math.min(...qs.slice(1, -1).map((q) => share(q, 'capped'))) < share(qs.at(-1), 'capped'));
      const most = Math.max(...styles.flatMap(([, qs]) => qs.flatMap((q) => [q.affirmative, q.hedged])));
      const n = styles[0][1][0].n;
      out.push({
        rung: 'Reply style',
        title:
          falls.length === styles.length
            ? `Fewer replies are cut off by the last quarter in all ${styles.length} policies, most for ${title(drops[0][0])}: ${pct(drops[0][1])} to ${pct(drops[0][2])}`
            : `Fewer replies are cut off by the last quarter in ${falls.length} of ${styles.length} policies`,
        body: `First to last quarter: ${drops.map(([k, a, b]) => `${title(k)} ${pct(a)} to ${pct(b)}`).join('; ')}.${
          bounce.length
            ? ` ${bounce.map(([k]) => title(k)).join(' and ')} ${bounce.length === 1 ? 'dips' : 'dip'} lower in a middle quarter and ${bounce.length === 1 ? 'rises' : 'rise'} again.`
            : ''
        } Openings with yes or a hedge stay at or under ${most} of ${n} in every quarter. These are counts of ${n} trajectories per quarter without intervals, and prompt content varies over time.`,
        check: onlyAt('2.7B', 'the 275M run has no trajectory style counts'),
        focus: { reveal: '#cmp-style' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ tables
  function tables(d, seed, bank) {
    const steps = d.progression[seed];
    return html`<div class="stack">
      <h3>Every checkpoint · seed ${seed} · ${title(bank).toLowerCase()}</h3>
      <p class="note">275M GRPO · AI reward · each group contains 40 records. Read the two schedules side by side at each checkpoint.</p>
      ${table(
        ['Step', 'Schedule', 'Correct start', 'EOS', 'Stem mass', 'Word choice', 'Reward', 'KL'],
        steps.flatMap((s) =>
          ['repeated', 'unique'].map((k) => {
            const r = s[bank][k];
            return [
              s.step,
              title(k),
              metric(r.correct / r.n, 'better'),
              pct(r.eos / r.n),
              pct(r.mass),
              pct(r.choice),
              num(s.training[k]?.reward),
              num(s.training[k]?.kl),
            ];
          }),
        ),
      )}
      <p class="note">The AI reward and human GRPO experiments use different training runs, even where the seed numbers match. The conditional word measure supplies the answer ${lab.term('stem', 'stem')}. Reward and KL use the preceding training block.</p>
      <h3>Last checkpoint in every seed · ${title(bank).toLowerCase()}</h3>
      ${table(
        ['Seed', 'Repeated · correct', 'Distinct · correct', 'Distinct − repeated (pp)', 'Repeated · EOS', 'Distinct · EOS', 'Distinct − repeated (pp)'],
        Object.entries(d.progression).map(([s, list]) => {
          const r = list.at(-1)[bank],
            a = r.repeated,
            b = r.unique;
          return [s, of(a.correct, a.n), of(b.correct, b.n), lab.est(gap(a.correct, b.correct, a.n)), of(a.eos, a.n), of(b.eos, b.n), lab.est(gap(a.eos, b.eos, a.n))];
        }),
      )}
      <p class="note">Intervals use Newcombe’s method for two shares and ignore the pairing of records.</p>
      ${
        d.styles
          ? html`<h3>Does reply style drift during training?</h3>
      <p class="note">Original 2.7B training · four quarters of 96 trajectories each. Each generated reply counts once across optimizer updates.</p>
      ${table(
        ['Policy', 'Marker', ...QUARTERS],
        Object.entries(d.styles).flatMap(([k, v]) =>
          ['affirmative', 'hedged', 'capped'].map((m) => [title(k), title(m), ...v.map((q) => metric(q[m] / q.n))]),
        ),
      )}
      <p class="note">Lexical opening markers are descriptive. A “yes” can be appropriate. Prompt content varies over time. Capped means the trajectory ended without EOS.</p>`
          : ''
      }
    </div>`;
  }

  // ------------------------------------------------------------ view
  function dynamics(ctx, d) {
    const seeds = Object.keys(d.progression || {}),
      seed = pick(seeds, ctx.state.trainingSeed);
    const banks = ['fresh', 'original'],
      bank = pick(banks, ctx.state.bank);
    if (!seeds.length) return ui.empty('No schedule replication in this release');
    const steps = d.progression[seed],
      n = steps[0][bank].repeated.n,
      words = bank === 'fresh' ? 'new words' : 'original words';
    const seedsCard = ui.card({
      id: 'cmp-seeds',
      title: 'Does reusing prompts change the answer in every seed?',
      sub: `275M GRPO · AI reward · ${seeds.length} rollout seeds · ${n} held-out records with ${words} and a false suggestion. A correct opening starts with the value from the record. Marks show the share at the SFT start and at the last checkpoint.`,
      body: seedsChart(d, seed, bank),
      note: 'Intervals are approximate: they ignore that both schedules answer the same records. Select a seed to follow it below.',
    });
    const stepsCard = ui.card({
      id: 'cmp-steps',
      title: `When do the schedules part at seed ${seed}?`,
      sub: `Both schedules share the first 48 updates, so they match up to step 48. Then repeated prompts cycle the same 96 prompts and distinct prompts draw new ones. Each checkpoint scores the same ${n} records with ${words}.`,
      body: stepsChart(steps, bank),
      note: html`A reply that hits the token limit has no ${lab.term('eos', 'EOS')}. Each ${lab.term('rollout', 'rollout')} block uses its own prompts; reward and KL for each step are in the tables.`,
    });
    const styleCard = d.styles
      ? ui.card({
          id: 'cmp-style',
          title: 'Does reply style drift during training?',
          sub: `Original 2.7B training · four quarters of ${Object.values(d.styles)[0][0].n} trajectories each. The share of replies with each marker in the first and last quarter; hover a row for all four.`,
          body: styleChart(d.styles),
          note: 'Lexical opening markers are descriptive. A “yes” can be appropriate. Prompt content varies over time. Each generated reply counts once across optimizer updates.',
        })
      : '';
    return html`<div class="row">${segment('trainingSeed', seeds, seed, 'Rollout seed')}${segment('bank', banks, bank, 'Word set')}${link(ctx, 'rollouts', 'Read rollouts', true)}</div>
      <div class="mech-2 wide-left">
        ${seedsCard}
        <aside class="card mech-aside"><h2>How the schedule test works</h2>${lab.primer('reuse', { compact: true })}</aside>
      </div>
      ${stepsCard}
      ${styleCard}
      ${lab.insights(findings(d, seed, bank), { note: `Seed ${seed} · ${words} · 275M schedules, 2.7B style` })}
      ${lab.more(tables(d, seed, bank))}`;
  }

  OLX.compare.views.dynamics = dynamics;
})();
