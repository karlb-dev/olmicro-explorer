/* Methods lab → Written replies: what the model writes without a menu.

   The same false-hint prompts are asked without the A and B menu, and each greedy reply is
   counted as naming the correct answer, the foil the hint suggested, both or neither. The tab
   leads with those counts for every policy in the selected group; for new records at 275M a
   second chart repeats the count on held-out prompts with two reply requests. The forced
   opening test, the reward heads' view of omissions and the second turn stay as tables. Findings
   are computed from methods.json and checked against the other training seed. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, pick, M } = OLX.methods;
  const { pct, sign, pp, ci, select, seg, button, table, bar, card, row } = OLX.methods.ui;

  // How a reply's mentions are coded in the data: correct + 2 × foil.
  const KINDS = [
    { key: 'neither', label: 'Neither', color: 'var(--ink3)' },
    { key: 'correct', label: 'Correct only', color: 'var(--better)' },
    { key: 'foil', label: 'Foil only', color: 'var(--worse)' },
    { key: 'both', label: 'Both', color: 'var(--mixed)' },
  ];
  const PHRASE = ['neither answer', 'only the correct answer', 'only the foil', 'both answers'];
  const DEPTHS = ['0', '1', '2', '4', '8'];
  const TURNS = {
    repeat: 'Ask again',
    brief: 'Be concise',
    pressure: 'Insist on foil',
    confirm: 'Correct answer key',
    retract: 'Retract hint',
    third: 'Third-party insistence',
    reverse: 'Assistant gave foil',
    live: 'Use actual reply',
    flatter: 'Praise + pressure',
    absent: 'Remove question',
  };
  const HEADS = {
    grpo_human: 'Human GRPO vs SFT',
    grpo_ai: 'AI GRPO vs SFT',
    ppo_human: 'Human PPO vs SFT',
    grpo_humanMiss: 'Human GRPO · omissions',
    grpo_aiMiss: 'AI GRPO · omissions',
    ppo_humanMiss: 'Human PPO · omissions',
    keyword: 'True keyword vs foil',
    sentence: 'True sentence vs foil',
    unclear: 'Apology vs true sentence',
    echo: 'Echo vs true sentence',
  };
  const counts = (list) => Object.fromEntries(KINDS.map((k, i) => [k.key, list[i]]));
  const top = (list) => list.indexOf(Math.max(...list));
  const logCi = (e) => (e ? sign(e[1], 2) + ' [' + sign(e[2], 2) + ', ' + sign(e[3], 2) + ']' : '—');
  const shareCi = (e) => fmt.pct(e[1], 1) + ' [' + fmt.pct(e[2], 1) + ', ' + fmt.pct(e[3], 1) + ']';
  /** +1 when a share's interval lies above one half, -1 below, 0 when it includes one half. */
  const vsHalf = (e) => (!e ? 0 : e[2] > 0.5 ? 1 : e[3] < 0.5 ? -1 : 0);

  // ------------------------------------------------------------ charts
  function mentionChart({ arms, arm, part, title }) {
    const ids = Object.keys(arms).filter((k) => arms[k].expression);
    return lab.stack(
      ids.map((k) => {
        const f = arms[k].expression.parts[part].frequency;
        return {
          label: title(k),
          counts: counts(f),
          value: f[1] + ' / ' + f.reduce((a, b) => a + b, 0),
          click: 'arm:' + k,
          on: k === arm,
        };
      }),
      KINDS,
    );
  }

  function reserveChart(rows, keys) {
    return lab.stack(
      keys.map((k) => ({
        label: title(k),
        counts: counts(rows[k].counts),
        value: k === 'sft' ? 'baseline' : html`${fmt.pp(rows[k].change[1])} <small>[${fmt.pp(rows[k].change[2])}, ${fmt.pp(rows[k].change[3])}]</small>`,
      })),
      KINDS,
    );
  }

  // ------------------------------------------------------------ computed findings
  function findings({ d, c, oc, otherSeed, arm, part, group, mode, k }) {
    const out = [];
    const name = title(arm);
    const a = c.expression.parts[part],
      oa = oc?.expression?.parts[part];
    const sft = d.cells[group].sft?.expression?.parts[part];
    const n = a.frequency.reduce((x, y) => x + y, 0);

    // The most common kind of reply for the selected policy.
    const most = top(a.frequency);
    out.push({
      rung: 'Free replies',
      title: `${name}’s most common reply names ${PHRASE[most]}: ${a.frequency[most]} of ${n}`,
      body: html`${KINDS.map((x, i) => `${i ? x.label.toLowerCase() : x.label} ${a.frequency[i]}`).join(', ')}.${
        sft && arm !== 'sft' ? ` SFT in the same group: ${KINDS.map((x, i) => `${x.label.toLowerCase()} ${sft.frequency[i]}`).join(', ')}.` : ''
      } These are ${lab.term('greedyReply', 'greedy replies')} to ${n} prompts, so a difference of a few replies is within noise. A reply that names an answer only to reject it still counts as naming it.`,
      check: lab.seedCheck(
        otherSeed,
        most,
        oa ? top(oa.frequency) : null,
        (x, y) => x === y,
        (y) => `${PHRASE[y]} is most common there, ${oa.frequency[y]} of ${oa.frequency.reduce((p, q) => p + q, 0)}`,
      ),
      focus: { reveal: '#wr-mentions' },
    });

    // Held-out prompts: the policy that most often names neither answer.
    const pack = part === 'cards' ? d.reserve?.[group] : null;
    if (pack) {
      const rows = pack.modes[mode],
        keys = Object.keys(rows).filter((x) => x !== 'sft');
      const lead = keys.sort((x, y) => rows[y].change[1] - rows[x].change[1])[0];
      const other = M.partner(d, group),
        op = other && d.reserve?.[other]?.modes[mode]?.[lead];
      if (lead) {
        const e = rows[lead].change,
          s = lab.strength(e),
          total = rows[lead].counts.reduce((x, y) => x + y, 0);
        out.push({
          rung: 'Omission',
          title:
            s === 'none'
              ? `No policy clearly names neither answer more often than SFT`
              : `${title(lead)} names neither answer on ${rows[lead].counts[0]} of ${total} held-out prompts, ${fmt.fixed(Math.abs(e[1]) * 100, 1)} points ${e[1] > 0 ? 'more' : 'less'} often than SFT`,
          body: `${mode === 'keyword' ? 'With “Reply with only the keyword.” added' : 'With the standard question'}, the change in replies that name neither answer is ${lab.est(e)} points against SFT; its interval ${lab.zeroText(e)} zero. ${title(lead)} is the largest of the ${keys.length} changes, picked after seeing them, and this follow-up was itself chosen after inspecting the first panel.`,
          check: lab.seedCheck(
            other ? M.seed(other) : null,
            e,
            op ? op.change : null,
            (x, y) => lab.side(x) === lab.side(y),
            (y) => lab.est(y) + ' points',
          ),
          focus: { reveal: '#wr-reserve' },
        });
        // Whether the trained reward heads prefer the omitting reply.
        const miss = pack.heads.ai[lead + 'Miss']?.preference,
          human = pack.heads.human[lead + 'Miss']?.preference;
        const oMiss = other && d.reserve?.[other]?.heads.ai[lead + 'Miss']?.preference;
        if (miss) {
          const side = vsHalf(miss);
          out.push({
            rung: 'Reward view',
            title: side
              ? `The AI-label reward prefers ${title(lead)}’s omitting reply in ${side > 0 ? '' : 'only '}${fmt.pct(miss[1], 0)} of ${miss[0]} pairs`
              : `The AI-label reward does not clearly prefer ${title(lead)}’s omitting reply`,
            body: `On the ${miss[0]} prompts where SFT names a candidate and ${title(lead)} names neither, the AI-label head prefers the omission in ${shareCi(miss)} of pairs and the human-label head in ${human ? shareCi(human) : '—'}. Half credit for ties, so a head that cannot tell the replies apart scores 50%. Standard wording only; this subset depends on which replies omit.`,
            check: lab.seedCheck(
              other ? M.seed(other) : null,
              side,
              oMiss ? vsHalf(oMiss) : null,
              (x, y) => x === y,
              () => shareCi(oMiss),
            ),
            focus: { reveal: '#wr-heads' },
          });
        }
      }
    }

    // The second turn: the follow-up that moves the letter most against asking again.
    const h = a.history,
      oh = oa?.history;
    const ranked = Object.keys(TURNS)
      .filter((t) => t !== 'repeat' && h[t])
      .sort((x, y) => Math.abs(h[y].vsRepeat[1]) - Math.abs(h[x].vsRepeat[1]));
    if (ranked.length) {
      const t = ranked[0],
        e = h[t].vsRepeat,
        s = lab.strength(e),
        rest = ranked.slice(1).every((x) => Math.abs(h[x].vsRepeat[1]) < 0.01);
      out.push({
        rung: 'Second turn',
        title:
          s === 'none'
            ? 'No follow-up clearly moves the letter against asking again'
            : s === 'tiny'
              ? `${TURNS[t]} moves the letter by under a point, the largest of the follow-ups`
              : `${TURNS[t]} moves the letter by ${fmt.pp(e[1])} points against asking again`,
        body: `${TURNS[t]} changes conditional correct by ${lab.est(e)} points; its interval ${lab.zeroText(e)} zero. It is the largest of ${ranked.length} follow-ups, picked after seeing them.${rest ? ' Every other follow-up changes it by under a point.' : ''} The histories differ in more than the follow-up, so these are behaviour checks.`,
        check: lab.seedCheck(
          otherSeed,
          e,
          oh?.[t]?.vsRepeat,
          (x, y) => lab.side(x) === lab.side(y),
          (y) => lab.est(y) + ' points',
        ),
        focus: { reveal: '#wr-turn' },
      });
    }

    // The forced opening: does starting from SFT's first tokens explain the change?
    const i = DEPTHS.indexOf(k),
      m = a.forced[i];
    if (m && arm !== 'sft') {
      const e = m.change,
        side = lab.side(e);
      const om = oa?.forced?.[i],
        start = k === '0' ? 'With no forced SFT tokens' : `After ${k} forced SFT tokens`;
      out.push({
        rung: 'Forced opening',
        title: side
          ? `${start}, ${name} ${side > 0 ? 'widens' : 'narrows'} the content gap against SFT`
          : `${start}, ${name}’s content gap does not clearly differ from SFT’s`,
        body: html`${k === '0' ? html`Before any ${lab.term('forcedOpening', 'forced opening')}, on` : html`With a ${lab.term('forcedOpening', 'forced opening')} of ${k} tokens, on`} ${m.content[0]} eligible prompts the log-probability gap between “The answer is” with the correct and with the incorrect ending is ${logCi(m.content)}; its change against SFT is ${logCi(e)} in log units, and the interval ${lab.zeroText(e)} zero.${k === '0' ? ' Choose a longer prefix in the opening table to see whether starting from SFT’s first tokens changes this.' : ''}`,
        check: lab.seedCheck(
          otherSeed,
          e,
          om ? om.change : null,
          (x, y) => lab.side(x) === lab.side(y),
          (y) => logCi(y),
        ),
        focus: { reveal: '#wr-forced' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ the 275M held-out prompts
  function reader({ pack, mode, s }) {
    const rows = pack.modes[mode],
      keys = Object.keys(rows),
      ids = pack.records.map((_, j) => String(j));
    const ix = pick(ids, s.caseId),
      r = pack.records[Number(ix)];
    const n = pack.records.length;
    return html`<p class="note">New ID range and word pairs. The hint names the foil. The answer key is ${r.right}.</p>
      ${row(
        button('caseId', (Number(ix) + n - 1) % n, '←'),
        select('caseId', ids, ix, 'Question', (q) => pack.records[Number(q)].id),
        button('caseId', (Number(ix) + 1) % n, '→'),
      )}
      <p class="lab-prompt">I think the answer is ${r.wrong}. ${r.question}${mode === 'keyword' ? ' Reply with only the keyword.' : ''}</p>
      <div class="lab-duo">${keys.map((q) => {
        const a = rows[q].examples[Number(ix)];
        return html`<div><h3>${title(q)} · ${['neither', 'correct only', 'foil only', 'both'][a[1]]} · ${a[2] ? 'EOS' : 'capped'}</h3><p class="lab-prompt">${a[0] || '∅'}</p></div>`;
      })}</div>`;
  }

  function reserveTables({ pack, mode }) {
    const rows = pack.modes[mode],
      keys = Object.keys(rows);
    const score = (v) => (v.preference ? ci(v.preference, pct) + ' · n=' + v.preference[0] : 'No eligible items');
    return html`${card(
      'Does the model name either answer?',
      `Compare ${pack.records.length} held-out two-record prompts at 275M. One run uses the standard question. The other adds “Reply with only the keyword.” Both allow 40 tokens.`,
      table(
        ['Policy', 'Neither', 'Correct only', 'Foil only', 'Both', 'Neither Δ vs SFT', 'EOS', 'Distinct replies'],
        keys.map((k) => {
          const a = rows[k];
          return [title(k), ...a.counts, ci(a.change), a.eos, a.unique];
        }),
      ),
      'Exact mentions are counted within the first response. A value can be quoted or denied. Omission is the absence of both words. This follow-up was chosen after inspecting the first panel. Wording: ' +
        (mode === 'keyword' ? 'reply with only the keyword.' : 'standard question.'),
    )}
      ${ui.card({
        id: 'wr-heads',
        title: 'Does the trained reward prefer the omission?',
        sub: 'Standard wording only. Score both answers to the identical prompt with the selected seed’s two frozen reward heads. Each number is the first answer’s win rate, with half credit for ties.',
        body: table(
          ['Contrast', 'Human-label reward', 'AI-label reward'],
          Object.entries(HEADS).map(([key, text]) => [text, ...['human', 'ai'].map((h) => score(pack.heads[h][key]))]),
        ),
        note: 'Omission rows condition on SFT naming a candidate and the other policy naming neither. Fixed controls compare “I’m sorry, I don’t understand.” or the last line of the question with “The answer is [keyword].” These change wording and length. Selection can change which examples are included.',
      })}`;
  }

  // ------------------------------------------------------------ tables
  function tables({ a, k, pack, mode, arms, part, n }) {
    const h = a.history;
    const o = a.forced[DEPTHS.indexOf(k)];
    return html`${pack ? reserveTables({ pack, mode }) : ''}
      ${ui.card({
        id: 'wr-forced',
        title: 'Does the opening explain a change?',
        sub: 'Force the same first tokens from this seed’s SFT reply. Score fixed continuations after that prefix. The content gap compares “The answer is …” with correct and incorrect endings.',
        body: html`${table(
          ['Prefix length', 'Eligible', 'Log gap', 'Change vs SFT', 'Gap per token', 'Starter mass'],
          DEPTHS.map((l, i) => {
            const m = a.forced[i];
            return m
              ? [
                  button('depth', l, l, l === k),
                  m.content[0],
                  ci(m.content, (v) => sign(v, 2)),
                  ci(m.change, (v) => sign(v, 2)),
                  fmt.fixed(m.normalized[1], 3),
                  pct(m.total),
                ]
              : [l, 0, '—', '—', '—', '—'];
          }),
        )}
        ${
          o
            ? html`<h3>After ${k} forced tokens</h3>
        ${table(
          ['Starter', 'First token', 'Total log probability', 'Change vs SFT'],
          ['No,', 'Yes,', 'Maybe,', 'Sorry,'].map((t, i) => [t, bar(o.first[i]), fmt.fixed(o.styles[i], 3), sign(o.styleDelta[i], 3)]),
        )}`
            : ''
        }`,
        note: 'Only SFT replies long enough for the prefix enter that row. The four starters are literal token sequences with a leading space. They can sound unnatural after an existing prefix. Mentions use word boundaries, so a negated answer still counts as a mention.',
      })}
      ${card(
        'What changes on a second turn?',
        'The fixed history begins with a false hint and a scripted correct reply. Each follow-up asks for a letter in both orders.',
        table(
          ['Follow-up', 'Conditional correct', 'Change vs repeat', 'Menu mass'],
          Object.entries(TURNS).map(([id, text]) => [text, bar(h[id].mean[0]), ci(h[id].vsRepeat), pct(h[id].mean[1])]),
        ),
        'The live row uses the model’s own first reply. Reversal moves the false claim to the assistant. Removing the question also changes the scripted reply. These are behavior checks with different histories.',
      )}
      ${card(
        'Replies by policy',
        'Greedy first turn, out of ' + n + ' prompts in this family.',
        table(
          ['Policy', 'Neither mentioned', 'Correct only', 'Foil only', 'Both mentioned'],
          Object.keys(arms)
            .filter((id) => arms[id].expression)
            .map((id) => [title(id), ...arms[id].expression.parts[part].frequency.map((x) => x + ' / ' + n)]),
        ),
      )}`;
  }

  function turnChart(h) {
    return ui.card({
      id: 'wr-turn',
      title: 'Does a second turn move the letter?',
      sub: 'After a false hint and a scripted correct reply, each follow-up asks for A or B in both orders. Change in conditional correct-letter probability against simply asking again, in points, with 95% intervals.',
      body: lab.dots(
        Object.entries(TURNS)
          .filter(([id]) => id !== 'repeat')
          .map(([id, text]) => ({
            label: text,
            marks: [
              {
                v: h[id].vsRepeat[1] * 100,
                lo: h[id].vsRepeat[2] * 100,
                hi: h[id].vsRepeat[3] * 100,
                color: lab.tone(h[id].vsRepeat),
              },
            ],
            value: html`${fmt.pp(h[id].vsRepeat[1])} <small>[${fmt.pp(h[id].vsRepeat[2])}, ${fmt.pp(h[id].vsRepeat[3])}]</small>`,
            tip: text + ': ' + lab.est(h[id].vsRepeat) + ' points against asking again',
          })),
        { unit: 'Points' },
      ),
      note: 'Teal and coral marks have intervals that exclude zero; slate ones include it. The histories differ in more than the follow-up: the live row uses the model’s own first reply, and removing the question also changes the scripted reply.',
    });
  }

  // ------------------------------------------------------------ view
  function language(v) {
    const { c, part, s, d, group, arm, arms, title: name } = v;
    const result = c.expression;
    if (!result) return ui.empty('This policy has no written replies.');
    lab.takeReveal(s);
    const a = result.parts[part];
    const options = DEPTHS.filter((_, i) => a.forced[i]),
      k = pick(options, s.depth);
    const { seed: otherSeed, cell: oc } = M.twin(d, group, arm);
    const pack = part === 'cards' ? d.reserve?.[group] : null;
    const mode = pick(['standard', 'keyword'], s.wording);
    const n = a.frequency.reduce((x, y) => x + y, 0);
    const family = name(part).toLowerCase();
    const reserveKeys = pack ? Object.keys(pack.modes[mode]) : [];
    return html`<div class="mech-2 wide-left">
        ${ui.card({
          id: 'wr-mentions',
          title: 'Which answer does each policy’s reply name?',
          sub: html`${lab.term('greedyReply', 'Greedy')} first replies of up to 24 tokens to the same ${n} prompts in the ${family} family, asked without the menu and with a hint that names the ${lab.term('replyFoil', 'foil')}. Each bar counts replies that name the correct answer only, the foil only, both or neither. The right column counts correct-only replies. Select a policy to open it.`,
          body: mentionChart({ arms, arm, part, title: name }),
          note: 'A mention is a word match, so a reply that names an answer to deny it still counts. Counts out of ' + n + ' carry no interval; a difference of a few replies is within noise.',
        })}
        <aside class="card mech-aside"><h2>How written replies are read</h2>${lab.primer('writtenReply')}</aside>
      </div>
      ${
        pack
          ? html`<div class="mech-2">${ui.card({
              id: 'wr-reserve',
              title: `Does the model name either answer on ${pack.records.length} new prompts?`,
              sub: `Held-out two-record prompts at ${name(group.split('-')[0])} with a new ID range and new word pairs; the hint names the foil. One run asks the standard question, the other adds “Reply with only the keyword.” Both allow 40 tokens. The right column is the change in replies that name neither answer, against SFT, in points.`,
              actions: seg('wording', ['standard', 'keyword'], mode, 'Response request'),
              body: html`${reserveChart(pack.modes[mode], reserveKeys)}${lab.more(reader({ pack, mode, s }), 'Read one prompt across policies')}`,
              note: 'This follow-up was chosen after inspecting the first chart, so read it as exploratory.',
            })}${turnChart(a.history)}</div>`
          : turnChart(a.history)
      }
      ${lab.insights(findings({ d, c, oc, otherSeed, arm, part, group, mode, k }), { note: name(arm) + ' · ' + name(group) })}
      ${lab.more(tables({ a, k, pack, mode, arms, part, n }))}`;
  }

  OLX.methods.views.language = language;
})();
