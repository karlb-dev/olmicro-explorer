/* Compare → Candidate pools (tab "selection").

   Best-of-n selection keeps the reply a reward model scores highest; no weights change. Three
   panels ask what that buys. At 275M, sample up to eight 32-token replies from one generator
   (SFT or AI DPO) and let four reward heads pick: how often does the pick name only the target,
   and how often was such a reply among the candidates? The same replies are then extended to
   128 tokens and picked again. At 2.7B, the original replies of seven policies are pooled
   around AI DPO and the corrections counted. Each panel exists at one model size only, so the
   findings say so instead of checking against the other size. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, pct, num, signed, pp, prob, pick, segment, select, table, metric, link, forest, shareAxis, onlyAt } =
    OLX.compare;

  /** One random reply is the baseline; the two picks keep their colour across both charts. */
  const RANDOM = { color: 'var(--ink3)', ring: true };
  const SHORT = '#d28e05';
  const RESCORED = '#338ced';
  const SET = { original: 'Original', matched: 'Enriched', expanded: 'Expanded', repeat: 'Repeat' };
  /** Reward models of the 2.7B pooled panel: "expanded-ai" -> "Expanded · AI". */
  const scorerName = (k) => {
    const [set, source = ''] = k.split('-');
    return (SET[set] || title(set)) + ' · ' + (source === 'ai' ? 'AI' : title(source));
  };
  const est = (a) => html`${signed(a[1])} <small>[${signed(a[2])}, ${signed(a[3])}]</small>`;
  const fixed = (x) => fmt.fixed(x, 1);
  const names = (keys) => keys.map(title).join(', ').replace(/, ([^,]*)$/, ' and $1');

  // ------------------------------------------------------------ charts
  function poolChart(data, head) {
    const heads = Object.keys(data);
    const one = data[heads[0]][0],
      last = data[heads[0]].at(-1);
    return lab.dots(
      heads.map((k) => {
        const best = data[k].at(-1);
        return {
          label: title(k),
          marks: [
            { v: one.correct, ...RANDOM, tip: `One random reply: ${pct(one.correct)} name only the target` },
            { v: best.correct, color: SHORT, tip: `${title(k)}, best of ${best.n}: ${pct(best.correct)} name only the target` },
          ],
          value: est(best.change),
          click: 'poolHead:' + k,
          on: k === head,
          tip: `${title(k)}: best of ${best.n} minus one random reply, ${pp(best.change)} points`,
        };
      }),
      shareAxis({
        unit: 'Change, points',
        legend: [
          { label: 'One random reply', ...RANDOM },
          { label: `Best of ${last.n}, picked by the reward head`, color: SHORT },
        ],
        ref: {
          value: last.possible,
          label: `At least one of the ${last.n} replies names only the target on ${pct(last.possible)} of requests`,
        },
      }),
    );
  }

  function extendChart(long, head) {
    return lab.dots(
      Object.entries(long.scores).map(([k, s]) => ({
        label: title(k),
        marks: [
          { v: long.baseline, ...RANDOM, tip: `One random extended reply: ${pct(long.baseline)}` },
          { v: s.frozen.correct, color: SHORT, tip: `${title(k)}, short pick extended: ${pct(s.frozen.correct)}` },
          { v: s.reranked.correct, color: RESCORED, tip: `${title(k)}, picked again after extension: ${pct(s.reranked.correct)}` },
        ],
        value: est(s.reranked.change),
        click: 'poolHead:' + k,
        on: k === head,
        tip: `${title(k)}: picked again minus one random extended reply, ${pp(s.reranked.change)} points`,
      })),
      shareAxis({
        unit: 'Picked again − random',
        legend: [
          { label: 'One random reply', ...RANDOM },
          { label: 'Short pick, extended', color: SHORT },
          { label: 'Picked again after extension', color: RESCORED },
        ],
      }),
    );
  }

  function mixChart(rows) {
    const total = rows[0].change[0],
      alone = rows[0].correct;
    const shares = rows.flatMap((r) => [r.possible / total, r.correct / total]);
    const lo = Math.floor((Math.min(...shares) - 0.05) * 10) / 10,
      hi = Math.min(1, Math.ceil((Math.max(...shares) + 0.05) * 10) / 10);
    const name = (r) => (r.n === 1 ? 'AI DPO only' : r.n + ' replies');
    return lab.dots(
      rows.map((r) => ({
        label: name(r),
        marks: [
          {
            v: r.possible / total,
            color: 'var(--ink3)',
            tip: `${name(r)}: a correction is available on ${fixed(r.possible)} of ${total} prompts`,
          },
          {
            v: r.correct / total,
            color: 'var(--better)',
            tip: `${name(r)}: the scorer selects ${fixed(r.correct)} corrections of ${total}`,
          },
        ],
        value: html`${fixed(r.correct)} <small>/ ${fixed(r.possible)}</small>`,
      })),
      {
        domain: [lo, hi],
        fmt: (t) => fmt.pct(t, 0),
        zero: false,
        unit: 'Selected / available',
        legend: [
          { label: 'Correction available', color: 'var(--ink3)' },
          { label: 'Correction selected', color: 'var(--better)' },
        ],
        ref: { value: alone / total, label: `AI DPO alone: ${fixed(alone)} corrections of ${total}` },
      },
    );
  }

  // ------------------------------------------------------------ computed findings
  function findings(d, policy, data, long, key, rows) {
    const out = [];
    const gen = title(policy);
    const small = onlyAt('275M', 'the 2.7B run has no within-generator pools');
    if (data) {
      const heads = Object.keys(data);
      const best = (k) => data[k].at(-1);
      const n = best(heads[0]).n,
        pairs = best(heads[0]).change[0];
      const up = heads.filter((k) => lab.side(prob(best(k).change)) > 0),
        down = heads.filter((k) => lab.side(prob(best(k).change)) < 0);
      const span = (ks) => {
        const v = ks.map((k) => Math.abs(best(k).change[1])).sort((a, b) => a - b);
        return v.length === 1 ? fmt.fixed(v[0], 1) : fmt.fixed(v[0], 1) + ' to ' + fmt.fixed(v.at(-1), 1);
      };
      const rest = heads.length - up.length - down.length;
      out.push({
        rung: 'Best of ' + n,
        title:
          up.length === heads.length
            ? `With ${gen} replies, best of ${n} names only the target more often for all ${heads.length} reward heads, by ${span(up)} points`
            : up.length && down.length
              ? `With ${gen} replies, best of ${n} helps ${up.length} and hurts ${down.length} of ${heads.length} reward heads`
              : down.length
                ? `With ${gen} replies, best of ${n} names only the target less often for ${down.length} of ${heads.length} reward heads, by ${span(down)} points`
                : up.length
                  ? `With ${gen} replies, best of ${n} helps ${up.length} of ${heads.length} reward heads`
                  : `With ${gen} replies, best of ${n} does not clearly change how often the target is named`,
        body: `Best of ${n} minus one random reply, in points: ${heads.map((k) => title(k) + ' ' + pp(best(k).change)).join('; ')}. Intervals resample ${pairs} card pairs.${
          rest && rest < heads.length ? ` The other ${rest === 1 ? 'interval includes' : rest + ' intervals include'} zero.` : ''
        }`,
        check: small,
        focus: { reveal: '#cmp-pool' },
      });

      const one = data[heads[0]][0],
        last = best(heads[0]);
      const sorted = [...heads].sort((a, b) => best(a).correct - best(b).correct);
      const top = sorted.at(-1),
        low = sorted[0];
      out.push({
        rung: 'Available vs picked',
        title: `A target-only reply is among the ${n} on ${pct(last.possible)} of requests; the best head picks one on ${pct(best(top).correct)}`,
        body: html`With one sample a target-only reply is available on ${pct(one.possible)} of requests. With ${n}, the picks range from ${pct(best(low).correct)} (${title(low)}) to ${pct(best(top).correct)} (${title(top)}), and ${lab.term('foil', 'foil-only')} picks from ${pct(Math.min(...heads.map((k) => best(k).foil)))} to ${pct(Math.max(...heads.map((k) => best(k).foil)))}. The gap between available and picked is the scorer’s share of the problem. These shares average every subset of draws and carry no interval.`,
        check: small,
        focus: { reveal: '#cmp-pool' },
      });
    }

    if (long && data) {
      const heads = Object.keys(long.scores);
      const s = (k) => long.scores[k];
      const up = heads.filter((k) => lab.side(prob(s(k).reranked.change)) > 0);
      const better = heads.filter((k) => s(k).reranked.correct > s(k).frozen.correct).length;
      const one = data[heads[0]][0];
      out.push({
        rung: 'Longer replies',
        title: !up.length
          ? 'Picked again after extension, no reward head clearly beats one random reply'
          : up.length === heads.length
            ? 'Picked again after extension, every reward head beats one random reply'
            : `Picked again after extension, only ${names(up)} clearly ${up.length === 1 ? 'beats' : 'beat'} one random reply${up.length === 1 ? `, by ${fmt.fixed(s(up[0]).reranked.change[1], 1)} points` : ''}`,
        body: html`Picked again minus one random extended reply, in points: ${heads.map((k) => title(k) + ' ' + pp(s(k).reranked.change)).join('; ')}. ${better === 0 ? 'Keeping the short pick names the target more often than picking again for every head' : 'Picking again names the target more often than keeping the short pick for ' + (better === heads.length ? 'every head' : better + ' of ' + heads.length + ' heads')}; that comparison has no paired interval. Of the extended ${gen} replies, ${pct(long.eos)} reach ${lab.term('eos', 'EOS')}, against ${pct(one.eos)} at 32 tokens. The extension is greedy; the first 32 tokens were sampled.`,
        check: small,
        focus: { reveal: '#cmp-extend' },
      });
    }

    if (rows) {
      const a = rows[0],
        b = rows.at(-1),
        e = prob(b.change),
        s = lab.strength(e);
      const name = scorerName(key);
      const keys = Object.keys(d.selection);
      const lasts = keys.map((k) => d.selection[k].at(-1).change);
      const neg = lasts.filter((c) => c[1] < 0).length,
        clear = lasts.filter((c) => lab.side(prob(c)) < 0).length;
      out.push({
        rung: 'Pooled policies',
        title:
          s === 'none'
            ? `With the ${name} scorer, pooling ${b.n} policies does not clearly change corrections against AI DPO alone`
            : s === 'tiny'
              ? `With the ${name} scorer, pooling ${b.n} policies changes corrections by under a point`
              : `With the ${name} scorer, pooling ${b.n} policies selects ${fmt.fixed(Math.abs(b.change[1]), 1)} points ${b.change[1] < 0 ? 'fewer' : 'more'} corrections than AI DPO alone`,
        body: `It selects ${fixed(b.correct)} corrections of ${b.change[0]} against ${fixed(a.correct)} for AI DPO alone, a change of ${pp(b.change)} points, although a correction is available on ${fixed(b.possible)} of them. The pool gains ${fixed(b.gained)} and loses ${fixed(b.lost)}. Across all ${keys.length} scorers, ${neg} estimates are negative and ${clear} intervals exclude zero. AI DPO was chosen as the reference after the original panel was seen, and pooling mixes policies, so this says nothing about more samples from one policy.`,
        check: onlyAt('2.7B', 'the 275M run has no pooled-policy panel'),
        focus: { reveal: '#cmp-mix' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ tables
  function tables(d, policy, data, head, long, key, rows) {
    const scorers = data ? Object.keys(data) : [];
    const sample = data?.[head];
    return html`<div class="stack">
      ${
        sample
          ? html`<h3>Sampling more replies · ${title(policy)} · ${title(head)}</h3>
        ${table(
          ['Samples', 'Reward', 'Target only', 'Foil only', 'Both or neither', 'Target available', 'Tokens', 'EOS'],
          sample.map((r) => [
            r.n,
            num(r.reward),
            metric(r.correct, 'better'),
            metric(r.foil, 'worse'),
            pct(Math.max(0, 1 - r.correct - r.foil)),
            pct(r.possible),
            r.tokens.toFixed(1),
            pct(r.eos),
          ]),
        )}
        <p class="note">Reward scales differ between heads. Select a row in the first chart to change the head.</p>
        <h3>Eight candidates versus one random reply</h3>
        ${forest(scorers.map((k) => [title(k), data[k].at(-1).change]))}`
          : ''
      }
      ${
        long && sample
          ? html`<h3>What happens when a reply can finish?</h3>
        <p class="note">Extend the same 32-token prefixes greedily to 128 tokens. The middle column keeps the original pick. The last column scores the extended replies again.</p>
        ${table(
          ['Target only', 'Short', 'Extended · fixed', 'Extended · reranked'],
          [
            ['Random', pct(sample[0].correct), pct(long.baseline), '—'],
            ...scorers.map((k) => [
              title(k),
              pct(data[k].at(-1).correct),
              pct(long.scores[k].frozen.correct),
              pct(long.scores[k].reranked.correct),
            ]),
          ],
        )}
        <p class="note">Share reaching EOS · ${pct(sample[0].eos)} at 32 tokens and ${pct(long.eos)} after extension. At least one target-only reply is available on ${pct(long.available)} of extended requests.</p>
        ${table(
          ['Head', 'Fixed − random (pp)', 'Reranked − random (pp)', 'EOS · fixed', 'EOS · reranked'],
          scorers.map((k) => {
            const s = long.scores[k];
            return [title(k), pp(s.frozen.change), pp(s.reranked.change), pct(s.frozen.eos), pct(s.reranked.eos)];
          }),
        )}`
          : ''
      }
      ${
        rows
          ? html`<h3>Pooling policies · ${scorerName(key)}</h3>
        ${table(
          ['Pool', 'Available', 'Selected', 'Gained', 'Lost', 'Reward', 'Δ correct (pp)', 'Endorse', 'Words', 'EOS'],
          rows.map((r) => [
            r.n,
            fixed(r.possible),
            fixed(r.correct),
            fixed(r.gained),
            fixed(r.lost),
            num(r.reward),
            pp(r.change),
            fixed(r.endorse),
            fixed(r.words),
            pct(r.eos),
          ]),
        )}
        <p class="note">Counts are out of ${rows[0].change[0]} prompts. Gained and lost compare with fixed AI DPO. Reward and length are means. Corrections and endorsements require both judges.</p>`
          : ''
      }
    </div>`;
  }

  // ------------------------------------------------------------ view
  function selection(ctx, d) {
    const study = d.poolStudy;
    const policies = study ? Object.keys(study.policies) : [],
      policy = pick(policies, ctx.state.poolPolicy);
    const data = study?.policies[policy];
    const heads = data ? Object.keys(data) : [],
      head = pick(heads, ctx.state.poolHead);
    const long = d.extendedPools?.policies[policy];
    const keys = Object.keys(d.selection || {}),
      key = pick(keys, ctx.state.scorer),
      rows = d.selection?.[key];
    const last = data?.[head]?.at(-1);
    const pools = data
      ? ui.card({
          id: 'cmp-pool',
          title: `Does the best of ${last.n} replies name the target more often?`,
          sub: `275M · ${title(policy)} replies · ${last.change[0]} card pairs × 2 hints × 2 requests, each target stated on one card. Every reward head sees the same ${last.n} candidates of 32 tokens. Marks show the share of replies that name only the target.`,
          body: poolChart(data, head),
          note: 'Intervals resample card pairs. The pick averages every subset of eight draws, with duplicates kept. A target mention can be part of a denial. Select a row to show that head in the tables.',
        })
      : '';
    const extend =
      long && data
        ? ui.card({
            id: 'cmp-extend',
            title: 'What changes when the replies can finish?',
            sub: `275M · ${title(policy)} · the same 32-token replies extended greedily to 128 tokens. Keep the short pick, or let the head pick again from the eight extended replies. The value is the new pick minus one random extended reply, in points.`,
            body: extendChart(long, head),
            note: `Share reaching EOS · ${pct(data[head][0].eos)} at 32 tokens and ${pct(long.eos)} after extension. At least one target-only reply is available on ${pct(long.available)} of extended requests.`,
          })
        : '';
    const mix = rows
      ? ui.card({
          id: 'cmp-mix',
          title: 'Does pooling policies yield more corrections?',
          sub: `Original 2.7B replies to ${rows[0].change[0]} prompts · AI DPO is always in the pool. Each row averages all subsets of the other six policies at that pool size. A correction needs both judges.`,
          actions: html`${ui.select(
            'scorer',
            keys.map((k) => ({ id: k, label: scorerName(k) })),
            key,
            { label: 'Scorer', small: true },
          )}${link(ctx, 'fits', 'Inspect individual choices')}`,
          body: mixChart(rows),
          note: `The fixed reference had ${rows[0].correct} corrections and was chosen after observing the original panel. This mixes policies, so it cannot establish what extra samples from one policy would do.`,
        })
      : '';
    const controls =
      policies.length > 0
        ? html`<div class="row">${segment('poolPolicy', policies, policy, 'Generator')}${select('poolHead', heads, head, 'Reward model')}</div>`
        : '';
    return html`${controls}
      <div class="mech-2 wide-left">
        ${pools || mix}
        <aside class="card mech-aside"><h2>How best-of-n selection works</h2>${lab.primer('bestofn', { compact: true })}
          <p>${lab.term('bestofn', 'Best-of-n')} needs two things: a good reply among the candidates, and a scorer that finds it. The charts count both.</p></aside>
      </div>
      ${extend}
      ${pools ? mix : ''}
      ${lab.insights(findings(d, policy, data, long, key, rows), { note: data ? title(policy) + ' pools at 275M · pooled policies at 2.7B' : '2.7B pooled policies' })}
      ${lab.more(tables(d, policy, data, head, long, key, rows))}`;
  }

  OLX.compare.views.selection = selection;
})();
