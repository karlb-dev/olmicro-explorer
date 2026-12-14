/* Methods lab → Rank-one edits: change one fact in the weights.

   For each of 240 sums, a rank-one update to the MLP output projection of one block pushes the
   prediction from the true sum toward a counterfactual answer one away. The update responds to
   the input state at the first operand or the final token (the edit key) and is applied at every
   token of the edited prompt and four controls: a paraphrase, the swapped operands, a neighbouring
   sum and an unrelated one. The tab leads with two charts: how far the counterfactual answer
   moves on each prompt, and what happens to each prompt's own answer. Findings are computed from
   methods.json and checked against the other model size. Compare → Interventions edits a fact. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { pick } = OLX.methods;
  const { pct, ci, select, seg, tile, tiles, table, bar, card } = OLX.methods.ui;

  const EDITS = ['base', 'push', 'reverse', 'random', 'large'];
  const LABELS = ['Unedited', 'Gradient × 0.3', 'Reverse × 0.3', 'Random × 0.3', 'Gradient × 1'];
  const label = (k) => LABELS[EDITS.indexOf(k)];
  const VIEWS = ['Target', 'Paraphrase', 'Swapped operands', 'Neighbor', 'Unrelated'];
  const GROUPS = ['The edited prompt', 'The same sum, written another way', '', 'Other sums', ''];
  const COLOR = { push: lab.ROLE.correct, large: lab.ROLE.validity, reverse: lab.ROLE.hint, random: 'var(--ink3)' };
  const SERIES = ['push', 'large', 'reverse', 'random'];
  const SIZE_NAME = { big: '2.7B', small: '275M' };
  // Fields of a mean entry: original answer, target, target − original logit, own answer, KL, top token.
  const OWN = 3,
    KL = 4;

  /** The five prompts for one sum, as the measurement writes them. */
  const prompts = ([a, b]) => [`${a} + ${b} =`, `The sum of ${a} and ${b} is`, `${b} + ${a} =`, `${a} + ${b + 4} =`, `${a + 25} + ${b + 16} =`];
  const ptsCi = (e) => html`${fmt.pp(e[1])} <small>[${fmt.pp(e[2])}, ${fmt.pp(e[3])}]</small>`;
  const share = (v) => fmt.pct(v, v > 0 && v < 0.1 ? 1 : 0);
  /** -1 when a's interval lies wholly below b's, +1 above, 0 when they overlap. */
  const apart = (a, b) => (a[3] < b[2] ? -1 : a[2] > b[3] ? 1 : 0);
  const nats = (v) => fmt.fixed(v, v < 0.1 ? 3 : 2);

  // ------------------------------------------------------------ charts
  function reachChart(q, j, shown, example) {
    const text = prompts(example);
    return lab.dots(
      VIEWS.map((v, h) => ({
        group: GROUPS[h] || undefined,
        label: v,
        tip: v + ': ' + text[h],
        marks: SERIES.map((k) => {
          const e = q.changes[j][EDITS.indexOf(k)][h];
          return {
            v: e[1] * 100,
            ...(k === shown ? { lo: e[2] * 100, hi: e[3] * 100 } : {}),
            color: COLOR[k],
            ring: k === 'random',
            tip: `${label(k)} on ${v.toLowerCase()}: ${lab.est(e)} points`,
          };
        }),
        value: ptsCi(q.changes[j][EDITS.indexOf(shown)][h]),
      })),
      {
        unit: label(shown),
        legend: SERIES.map((k) => ({ label: label(k), color: COLOR[k], ring: k === 'random' })),
      },
    );
  }

  function ownChart(q, j, shown) {
    const i = EDITS.indexOf(shown);
    return lab.dots(
      VIEWS.map((v, h) => {
        const before = q.mean[j][0][h],
          after = q.mean[j][i][h];
        return {
          group: GROUPS[h] || undefined,
          label: v,
          marks: [
            { v: before[OWN], color: 'var(--ink3)', ring: true, tip: `${v}, unedited: own answer ${share(before[OWN])}` },
            {
              v: after[OWN],
              color: COLOR[shown],
              tip: `${v}, ${label(shown)}: own answer ${share(after[OWN])}, KL ${nats(after[KL])} nats`,
            },
          ],
          value: nats(after[KL]),
        };
      }),
      {
        domain: [0, 1],
        fmt: (t) => fmt.pct(t, 0),
        zero: false,
        unit: html`${lab.term('kl', 'KL')}, nats`,
        legend: [
          { label: 'Unedited', color: 'var(--ink3)', ring: true },
          { label: label(shown), color: COLOR[shown] },
        ],
      },
    );
  }

  // ------------------------------------------------------------ computed findings
  function findings({ d, size, j, shown }) {
    const out = [];
    const q = d.edits[size],
      other = size === 'big' ? 'small' : 'big',
      oq = d.edits[other],
      there = oq ? SIZE_NAME[other] : null;
    const ch = (x, k, h) => x.changes[j][EDITS.indexOf(k)][h];
    const mean = (x, k, h) => x.mean[j][EDITS.indexOf(k)][h];
    const name = label(shown);

    // How far the selected edit reaches: the edited prompt against the same sum written differently.
    const reach = (x) => {
      const t = ch(x, shown, 0),
        p = ch(x, shown, 1),
        s = lab.strength(t);
      return s === 'none' ? 'none' : apart(p, t) > 0 ? 'paraphrase' : s === 'tiny' ? 'tiny' : t[1] > 0 ? 'up' : 'down';
    };
    const t = ch(q, shown, 0),
      p = ch(q, shown, 1),
      w = ch(q, shown, 2),
      kind = reach(q);
    out.push({
      rung: 'Reach',
      title: {
        none: `${name} does not clearly change the target answer on the edited prompt`,
        paraphrase: `${name} moves the target more on a paraphrase than on the edited prompt: ${fmt.pp(p[1])} against ${fmt.pp(t[1])} points`,
        tiny: `${name} changes the target answer on the edited prompt by under a point`,
        up: `${name} raises the target answer on the edited prompt by ${fmt.fixed(t[1] * 100, 1)} points`,
        down: `${name} lowers the target answer on the edited prompt by ${fmt.fixed(-t[1] * 100, 1)} points`,
      }[kind],
      body: `Change in the counterfactual answer’s probability over ${t[0]} sums: edited prompt ${lab.est(t)}, paraphrase ${lab.est(p)}, swapped operands ${lab.est(w)} points. The update was fitted on the edited prompt alone; its interval ${lab.zeroText(t)} zero.`,
      check: lab.crossSizeCheck(there, kind, oq ? reach(oq) : null, (a, b) => a === b, (b) => {
        const e = ch(oq, shown, 0);
        return `edited prompt ${lab.est(e)}, paraphrase ${lab.est(ch(oq, shown, 1))} points`;
      }),
      focus: { reveal: '#re-reach' },
    });

    // What happens to a neighbouring sum's own answer.
    const kept = (x) => mean(x, shown, 3)[OWN] >= mean(x, 'base', 3)[OWN] / 2;
    const nb = mean(q, 'base', 3)[OWN],
      na = mean(q, shown, 3)[OWN];
    out.push({
      rung: 'Locality',
      title: kept(q)
        ? `Neighbouring sums keep most of their own answer: ${share(nb)} unedited, ${share(na)} after the edit`
        : `Neighbouring sums lose most of their own answer: ${share(nb)} unedited, ${share(na)} after the edit`,
      body: `Read on the target alone, the neighbour moves ${lab.est(ch(q, shown, 3))} points. Unrelated sums keep ${share(mean(q, shown, 4)[OWN])} of their own answer, from ${share(mean(q, 'base', 4)[OWN])}. The next-token distribution moves by ${nats(mean(q, shown, 3)[KL])} nats of KL on the neighbour and ${nats(mean(q, shown, 0)[KL])} on the edited prompt. These are means over ${t[0]} sums; no interval is stored for them.`,
      check: lab.crossSizeCheck(
        there,
        kept(q),
        oq ? kept(oq) : null,
        (a, b) => a === b,
        () => `${share(mean(oq, 'base', 3)[OWN])} unedited, ${share(mean(oq, shown, 3)[OWN])} after`,
      ),
      focus: { reveal: '#re-collateral' },
    });

    // A random update of the same length.
    const rand = ch(q, 'random', 0),
      push = ch(q, 'push', 0),
      rs = lab.strength(rand);
    out.push({
      rung: 'Random control',
      title:
        rs === 'none'
          ? 'A random update of the same length does not clearly move the target'
          : rs === 'tiny'
            ? 'A random update of the same length moves the target by under a point'
            : `A random update of the same length moves the target by ${fmt.pp(rand[1])} points`,
      body: `On the edited prompt the random update gives ${lab.est(rand)} points against ${lab.est(push)} for the gradient update of the same length. Its interval ${lab.zeroText(rand)} zero. KL on the edited prompt is ${nats(mean(q, 'random', 0)[KL])} nats, against ${nats(mean(q, 'push', 0)[KL])} for the gradient.`,
      check: lab.crossSizeCheck(
        there,
        rs,
        oq ? lab.strength(ch(oq, 'random', 0)) : null,
        (a, b) => a === b,
        () => lab.est(ch(oq, 'random', 0)) + ' points',
      ),
      focus: { dose: 'random', reveal: '#re-reach' },
    });

    // A larger dose of the same direction.
    const dose = (x) => apart(ch(x, 'large', 0), ch(x, 'push', 0));
    const large = ch(q, 'large', 0),
      dir = dose(q);
    out.push({
      rung: 'Dose',
      title:
        dir < 0
          ? `The full-length update raises the target less than × 0.3: ${fmt.pp(large[1])} against ${fmt.pp(push[1])} points`
          : dir > 0
            ? `The full-length update raises the target more than × 0.3: ${fmt.pp(large[1])} against ${fmt.pp(push[1])} points`
            : 'The full-length update and × 0.3 give overlapping target changes',
      body: `Gradient × 1 gives ${lab.est(large)} points on the edited prompt; gradient × 0.3 gives ${lab.est(push)}. ${dir ? 'The intervals do not overlap.' : 'The intervals overlap.'} The larger update moves the next-token distribution by ${nats(mean(q, 'large', 0)[KL])} nats of KL, against ${nats(mean(q, 'push', 0)[KL])}, and leaves the target as the top token on ${share(mean(q, 'large', 0)[5])} of sums.`,
      check: lab.crossSizeCheck(
        there,
        dir,
        oq ? dose(oq) : null,
        (a, b) => a === b,
        () => `${fmt.pp(ch(oq, 'large', 0)[1])} against ${fmt.pp(ch(oq, 'push', 0)[1])} points`,
      ),
      focus: { dose: 'large', reveal: '#re-reach' },
    });
    return out;
  }

  // ------------------------------------------------------------ tables
  function tables({ q, j, i, example }) {
    const m = q.mean[j][i],
      item = q.examples[Number(example)][j];
    const choices = q.cases.map((_, n) => String(n));
    return html`${tiles(
      tile('Block ' + q.block, '240 sums', 'SFT · seed 2718'),
      tile('Baseline', q.known + ' / 240', 'True sum above target'),
      tile('New answer', pct(m[0][1]), 'Absolute probability'),
      tile('Top token', pct(m[0][5]), 'Counterfactual selected'),
    )}
      ${card(
        'How far does one rank-one change travel?',
        'Use a local gradient of the target versus true logit. Apply the resulting rank-one update at every token of one example and its controls. Intervention: ' +
          LABELS[i] +
          '.',
        table(
          ['Input', 'Δ target probability', 'True answer', 'Target − original', 'KL from base'],
          VIEWS.map((v, h) => [
            v,
            ci(q.changes[j][i][h]),
            pct(m[h][3]),
            fmt.fixed(m[h][2], 3),
            fmt.fixed(m[h][4], 5),
          ]),
        ),
        'KL uses the entire vocabulary in nats. On controls the true answer is their own sum. Target and original in the margin always refer to the edited equation. The hook was removed and exact restoration checked after every batch.',
      )}
      ${card(
        'Inspect a counterfactual',
        'Select an equation to check the effect of dose and direction.',
        html`${select('equation', choices, example, 'Edit target', (id) => {
          const [a, b, v, t] = q.cases[Number(id)];
          return a + ' + ' + b + ' = ' + v + ' → ' + t;
        })}
        ${table(
          ['Method', 'Target probability', 'Logit margin'],
          LABELS.map((text, index) => [text, bar(item[index][0]), fmt.fixed(item[index][1], 3)]),
        )}`,
        'These are temporary edits to arithmetic predictions. They do not establish durable changes to stored world knowledge.',
      )}`;
  }

  // ------------------------------------------------------------ view
  function editing({ s, d, size, ctx }) {
    const q = d.edits?.[size];
    if (!q) return ui.empty('No completed edits');
    lab.takeReveal(s);
    const pos = pick(['operand', 'final'], s.site),
      j = Number(pos === 'final');
    const k = pick(EDITS, s.dose),
      i = EDITS.indexOf(k);
    // The unedited model is the reference for every change, so the charts show the first edit then.
    const shown = k === 'base' ? 'push' : k;
    const example = pick(
      q.cases.map((_, n) => String(n)),
      s.equation,
    );
    const [a, b, sum, target] = q.cases[Number(example)];
    const text = prompts(q.cases[Number(example)]);
    const where = pos === 'final' ? 'the final token' : 'the first operand';
    return html`<div class="row">${seg('site', ['operand', 'final'], pos, 'Edit key')}
        ${select('dose', EDITS, k, 'Intervention', label)}
        ${lab.screenLink(ctx, 'compare', { tab: 'transfer' }, 'Fact edits in Compare')}</div>
      <div class="mech-2 wide-left">
        ${ui.card({
          id: 're-reach',
          title: 'How far does one rank-one change travel?',
          sub: html`Change in the probability of the counterfactual answer, in points, averaged over ${q.changes[j][0][0][0]} sums at block ${q.block}. Each update is keyed on ${where} of the edited prompt (its ${lab.term('editKey', 'edit key')}) and applied at every token of five prompts. ${label(shown)} shows its 95% interval.`,
          body: reachChart(q, j, shown, q.cases[Number(example)]),
          note:
            (k === 'base' ? 'Unedited is the reference for every change, so the chart shows Gradient × 0.3. ' : '') +
            'The target answer is one away from the true sum. A change on the other sums means the update spread beyond the fact it was fitted on.',
        })}
        <aside class="card mech-aside"><h2>How a rank-one edit works</h2>${lab.primer('rankone')}
          <p>Here W is the MLP output projection of block ${q.block}. The update responds to the state at ${where} and pushes the output along the gradient that favours the target over the true sum, at 0.3 or 1 times the output’s length. The random control uses a random direction of the same length.</p>
          <p>For the selected sum, ${a} + ${b} = ${sum} → ${target}, the five prompts are:</p>
          <ol class="re-prompts">${VIEWS.map((v, h) => html`<li><b>${v}</b> <code>${text[h]}</code></li>`)}</ol>
        </aside>
      </div>
      ${ui.card({
        id: 're-collateral',
        title: 'What happens to each prompt’s own answer?',
        sub: html`Probability of each prompt’s true sum before and after ${label(shown)}, averaged over the same sums, with the ${lab.term('kl', 'KL divergence')} of the whole next-token distribution on the right. On the edited prompt a fall is the point of the edit; on the other sums it is damage.`,
        body: ownChart(q, j, shown),
        note: 'These are means without intervals; the data store intervals only for the change in the target answer.',
      })}
      ${lab.insights(findings({ d, size, j, shown }), { note: SIZE_NAME[size] + ' · key at ' + where })}
      ${lab.more(tables({ q, j, i, example }))}`;
  }

  OLX.methods.views.editing = editing;
})();
