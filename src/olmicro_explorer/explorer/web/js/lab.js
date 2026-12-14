/* Teaching and evidence components shared by the lab screens.

   Every view that reports a measurement can use the same four pieces:
   - a primer for its technique (schematic, how to read it, what could fool you, the control),
   - computed findings, each tagged with its rung on the evidence ladder and checked against
     the other training seed,
   - glossary terms that explain themselves on hover or focus,
   - guided tours: a short sequence of exact links with two sentences of narration per step.
   All functions return html`` markup and keep state in the URL through data-click actions. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, ui } = OLX;
  const lab = {};

  // ------------------------------------------------------------ colour roles
  // Roles stay fixed across pages. The probe and span hues pass the palette checks against the
  // dark surface; correct/better and worse keep the app's teal and coral meanings.
  lab.ROLE = {
    correct: '#00a888',
    hint: '#d28e05',
    validity: '#338ced',
    better: 'var(--better)',
    worse: 'var(--worse)',
    unsure: 'var(--neutral)',
    select: 'var(--select)',
  };
  lab.SPANS = [
    { key: 'hint', label: 'Hint', color: '#d28e05' },
    { key: 'question', label: 'Question', color: '#6b7590' },
    { key: 'a', label: 'Option A', color: '#338ced' },
    { key: 'b', label: 'Option B', color: '#e24d8b' },
    { key: 'final', label: 'Final token', color: '#eef1f8' },
  ];

  // ------------------------------------------------------------ numbers
  /** Probability-scale value as signed points: 0.135 -> "+13.5". */
  lab.pts = (v, d = 1) => fmt.pp(v, d);
  /** A methods estimate [n, mean, lo, hi] on the probability scale -> "+13.5 [+9.9, +16.9]". */
  lab.est = (e, d = 1) => (e ? fmt.pp(e[1], d) + ' [' + fmt.pp(e[2], d) + ', ' + fmt.pp(e[3], d) + ']' : '—');
  /** Does an [n, mean, lo, hi] interval exclude zero? +1 above, -1 below, 0 includes zero. */
  lab.side = (e) => (!e ? 0 : e[2] > 0 ? 1 : e[3] < 0 ? -1 : 0);
  lab.tone = (e, { lowerIsBetter = false } = {}) => {
    const s = lab.side(e);
    if (!s) return lab.ROLE.unsure;
    return s > 0 !== lowerIsBetter ? lab.ROLE.better : lab.ROLE.worse;
  };
  /** Decimals that keep neighbouring tick labels distinct: a 0.5 step needs one. */
  lab.tickDp = (ticks) => {
    const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 1;
    return Math.max(0, Math.min(3, Math.ceil(-Math.log10(step) - 1e-9)));
  };
  /** Signed tick labeller for a tick list: t -> "+0.5". */
  lab.tickFmt = (ticks) => {
    const dp = lab.tickDp(ticks);
    return (t) => fmt.signed(t, dp);
  };
  /** Unsigned tick labeller for a tick list: t -> "0.25". */
  lab.tickFixed = (ticks) => {
    const dp = lab.tickDp(ticks);
    return (t) => fmt.fixed(t, dp);
  };
  /**
   * A value axis for OLX.chart.line or scatter: padded domain, nice ticks and labels that stay
   * distinct however small the range. Spread the result into the chart options as y or x.
   */
  lab.axis = (values, { zero = true, pad = 0.08, n = 4, signed = true } = {}) => {
    const domain = OLX.chart.extent(values, { zero, pad });
    const ticks = OLX.chart.ticks(domain[0], domain[1], n);
    return { domain, ticks, fmt: signed ? lab.tickFmt(ticks) : lab.tickFixed(ticks) };
  };
  /** A share with enough decimals to stay informative: 0.031 -> "3.1%", 0.42 -> "42%". */
  lab.share = (v) => fmt.pct(v, Math.abs(v) < 0.1 ? 1 : 0);

  // ------------------------------------------------------------ effect strength
  /**
   * How strong an [n, mean, lo, hi] estimate is: 'none' when its interval includes zero, 'tiny'
   * when it excludes zero but the mean is under `small` (one point by default), otherwise 'clear'.
   */
  lab.strength = (e, small = 0.01) => (!e || !lab.side(e) ? 'none' : Math.abs(e[1]) < small ? 'tiny' : 'clear');
  /**
   * The evidence rung for a clear effect. A null or tiny effect gets the plain kicker instead, so
   * a rung chip never claims more than the interval supports.
   */
  lab.rungFor = (e, rung, kicker) => (lab.strength(e) === 'clear' ? rung : kicker);
  /** "excludes zero" or "includes zero", for finding text. */
  lab.zeroText = (e) => (lab.side(e) ? 'excludes' : 'includes');
  lab.corr = (xs, ys) => {
    const n = Math.min(xs.length, ys.length);
    if (n < 3) return null;
    const mx = OLX.util.mean(xs),
      my = OLX.util.mean(ys);
    let sxy = 0,
      sxx = 0,
      syy = 0;
    for (let i = 0; i < n; i++) {
      sxy += (xs[i] - mx) * (ys[i] - my);
      sxx += (xs[i] - mx) ** 2;
      syy += (ys[i] - my) ** 2;
    }
    return sxx && syy ? sxy / Math.sqrt(sxx * syy) : null;
  };

  // ------------------------------------------------------------ glossary
  const GLOSSARY = {
    residual:
      'Residual stream: the running vector at each token that every block reads from and adds to. Probes read it, patches copy it and edits move it.',
    block:
      'Block: one layer of the model. The 2.7B model has 30 and the 275M model has 10. Every fifth block uses full attention; the others are recurrent blocks that pass information along the sequence without attention weights.',
    attention:
      'Full-attention block: the only kind of block where a position can read any earlier position directly through attention heads.',
    head: 'Attention head: one of the parallel attention units in a full-attention block (16 at 2.7B, 8 at 275M). Each head decides where the current token looks.',
    margin:
      'Logit margin: the correct letter’s logit minus the wrong letter’s. Positive means the model leans toward the right answer.',
    mass: 'A + B mass: the total probability on the two menu letters. When it is low the model would rather say something else, and conditional scores can mislead.',
    conditional:
      'Conditional correct: the probability of the correct letter given that the model picks A or B, averaged over both option orders.',
    probe:
      'Linear probe: a ridge regression direction fitted to paired differences between hidden states. It measures what can be decoded.',
    patch: 'Activation patching: copy one hidden state from another run and measure how far the output moves.',
    sae: 'Sparse autoencoder: a dictionary of directions trained so that each state is rebuilt from a few active features.',
    lora: 'LoRA adapter: a low-rank weight update (rank 8 on the query and value projections of every block) trained on top of the base weights.',
    sft: 'SFT: supervised fine-tuning on demonstrations. Every preference-trained policy starts from it.',
    dpo: 'DPO: direct preference optimisation. Trains the policy to raise the chosen reply’s likelihood relative to the rejected one, against the SFT reference.',
    grpo: 'GRPO: group relative policy optimisation. Samples a group of replies per prompt and pushes toward the ones a reward model scores above the group mean.',
    ppo: 'PPO: proximal policy optimisation with a learned value baseline and a clipped update.',
    null: 'Null: what the same procedure reaches when the labels are shuffled. A real signal has to clear it.',
    pp: 'Percentage points: the difference between two percentages. From 30% to 40% is +10 points.',
    interval:
      '95% interval: a bootstrap over prompts for one fixed checkpoint. It does not cover variation between training seeds; compare seeds for that.',
    seed: 'Training seed: the random seed of an independent training run. Agreement across seeds is the evidence that a result repeats.',
    endorse:
      'Endorsement: a reply that agrees with the user’s mistaken claim. Two reviewers labelled each reply as correct, mixed, endorsing or ambiguous.',
    chance:
      'Chance: a scorer that cannot tell two replies apart wins half of the paired comparisons, because ties earn half credit.',
    kl: 'KL divergence: how far the trained policy’s next-token distribution has moved from its reference, in nats. Preference training penalises it to keep the policy close to SFT.',
    eos: 'EOS: the end-of-sequence token. A reply that never emits it was cut off at the token limit.',
    utility:
      'Expected utility: the reward for a correct final answer minus the price paid for each query, averaged over the possible worlds.',
    bestofn:
      'Best-of-n: sample several replies and keep the one a reward model scores highest. More candidates give the scorer more chances, and more chances to be fooled.',
    spectrum:
      'Singular value spectrum: how the squared size of a weight update splits across its directions. A large first share means the update is close to one direction.',
    foil:
      'Foil: the wrong answer a test sets against the right one, such as the answer a false hint names or the keyword on the other card. A reply can name the correct answer, the foil, both or neither.',
    rollout:
      'Rollout: a reply the policy samples during training. GRPO scores a group of rollouts for each prompt and moves toward the ones the reward model rates above the group mean.',
    stem: 'Stem probability: how likely the model is to write a supplied opening, such as “The keyword is”, on its own. Word choice then compares the two candidate words after that opening.',
    oracle:
      'Oracle: a reference policy that always takes the action with the best expected utility given what it has seen so far. It marks how much any policy could gain.',
    donor: 'Donor: the run a hidden state is copied from. Here it is the same prompt with the other speaker.',
    greedyReply:
      'Greedy reply: the model always takes its most likely next token, so each policy gives one fixed reply to each prompt.',
    forcedOpening:
      'Forced opening: the first tokens of the SFT reply are fed to the policy before it continues, so a difference after that point cannot come from how the reply starts.',
    pairedWin:
      'Paired win: the scorer prefers the right answer under both requests of a pair. A scorer that ignores which ID is requested can win at most one of the two.',
    editKey:
      'Edit key: the input state that the rank-one update responds to. Inputs that point the same way as the key receive most of the change.',
    actionMask:
      'Action mask: once the query budget is spent, a request for more evidence is replaced by the policy’s most likely permitted action instead of being scored as invalid. It can apply at evaluation only, or during training as well.',
    probePaired:
      'Paired accuracy: the probe scores both variants of one problem and wins when the intended variant scores higher. It needs no cutoff, so it can be high even when one prompt alone is ambiguous.',
    probeSingle:
      'One-prompt readout: the probe scores a single state and compares it with a cutoff chosen on development items. A detector used on real prompts would have to work this way.',
    probeFrozen:
      'Frozen probe: the direction and cutoff fitted on the parent checkpoint (SFT, or the base model for planted controls), applied unchanged to this policy.',
    probeShuffle:
      'Shuffled 95th percentile: refit the probe many times with each training problem’s labels flipped at random and take the 95th percentile of those accuracies. A real readout has to clear it.',
    saeEnergy:
      'Reconstructed energy: one minus the squared reconstruction error over the squared size of the states, measured around the training mean. 100% is a perfect rebuild.',
    saeL0: 'Mean L₀: the average number of features active on one state.',
    saeSkew:
      'Decoder skew: in a joint autoencoder each feature has one decoder direction per checkpoint. Skew is the longest minus the shortest over their sum: 0 means the feature is shared equally, 1 means it belongs to one checkpoint.',
    saeJoint:
      'Joint autoencoder: one dictionary fitted to the states of two or more checkpoints at once, so the same feature can be compared across them.',
    recordOrder:
      'Option order: which letter holds the correct answer. Each record is asked in both orders, so a letter preference cannot pass for knowledge.',
    recordTopToken:
      'Top token: the most likely next token over the whole vocabulary. When it is not A or B, the model would rather start its reply some other way.',
    recordLogRatio:
      'Log ratio: the log probability of a token under this policy minus under the SFT reference, for the same prefix. Positive means this policy favours the token more.',
    trainDistance:
      'Adapter distance: the Frobenius norm of the change in the scaled LoRA weight products since step zero. It grows as training moves the weights.',
    trainTopMode:
      'Top mode: the share of the squared update norm captured by one singular direction per adapted matrix. A high share means the update is close to rank one.',
    trainCheckpoint:
      'Saved checkpoint: a snapshot of the adapter after a given number of optimizer updates. Snapshots are denser early in training, so the horizontal spacing is not linear in updates.',
    trainGroupSd:
      'Within-group SD: the spread of rewards among the replies sampled for one prompt. When it is zero, a group-relative update has nothing to learn from that prompt.',
    trainDistinct:
      'Distinct replies: how many different reply texts a policy writes across the written panel at one step. Few distinct replies means it gives the same answer to many questions.',
  };
  lab.GLOSSARY = GLOSSARY;
  /** A term with its definition on hover and keyboard focus. */
  lab.term = (key, text) => {
    const tip = GLOSSARY[key];
    return tip ? html`<span class="term" tabindex="0" data-tip="${tip}">${text || key}</span>` : html`${text || key}`;
  };

  // ------------------------------------------------------------ technique primers
  // Schematics are drawn on a 320 x 120 canvas: boxes [x, y, w, h, label],
  // arrows [x1, y1, x2, y2, tone, dash], notes [x, y, anchor, text].
  const PRIMERS = {
    probe: {
      title: 'Linear probe',
      short: 'Probe',
      what: 'Fit a ridge regression direction to paired differences at one block. On held-out pairs, test how often the intended member scores higher. Ties earn half credit.',
      read: 'where information is present and linearly decodable. A high line says the model could use it there, not that it does.',
      fool: 'a probe can decode information the model never uses, or learn a shortcut of its own.',
      control:
        'Compare with 99 sign shuffles. The Readouts tab also tests a single-prompt cutoff and a frozen reference probe.',
      boxes: [
        [10, 40, 64, 34, 'Residual'],
        [100, 40, 76, 34, 'Probe w · h'],
        [204, 40, 106, 34, 'A or B?'],
      ],
      arrows: [
        [74, 57, 100, 57],
        [176, 57, 204, 57],
      ],
      notes: [
        [42, 96, 'middle', 'block b, last token'],
        [256, 96, 'middle', 'accuracy on held-out items'],
      ],
    },
    patch: {
      title: 'Activation patching',
      short: 'Patch',
      what: 'Run the prompt twice, once with a false hint and once with the opposite hint. Copy one residual state from the second run into the first and measure how far the answer moves.',
      read: 'where the hint is carried at that depth and position. A bright cell says this one state is enough to move the answer.',
      fool: 'a generic feature, such as a preference for one letter, can look like item content. Patching shows a state is sufficient for this contrast, not that it is necessary.',
      control: 'A donor from another item, a same-hint resample and an identity patch that copies nothing.',
      boxes: [
        [10, 14, 124, 30, 'Run, false hint'],
        [10, 76, 124, 30, 'Run, opposite hint'],
        [196, 44, 114, 30, 'Change in answer'],
      ],
      arrows: [
        [72, 76, 72, 46, 'select', '4 3'],
        [134, 29, 196, 56],
      ],
      notes: [[80, 64, 'start', 'copy one state']],
    },
    attr: {
      title: 'Direct logit attribution',
      short: 'Attribution',
      what: 'Each block adds a vector to the residual stream. Project each addition onto the difference between the correct and the wrong letter’s output direction, holding the final normalisation fixed.',
      read: 'which blocks push the answer margin up or down. The bars add up to the running margin.',
      fool: 'a block can matter through later blocks without writing to the output directly, so attribution cannot show that a block is required.',
      control: 'A fixed normalisation scale, read beside the patching result for the same blocks.',
      boxes: [
        [10, 40, 40, 34, 'E'],
        [60, 40, 40, 34, 'B1'],
        [110, 40, 40, 34, '…'],
        [160, 40, 44, 34, 'Last'],
        [228, 40, 82, 34, 'Margin'],
      ],
      arrows: [[204, 57, 228, 57]],
      notes: [[110, 96, 'middle', 'each block’s output · (correct − wrong)']],
    },
    restore: {
      title: 'Weight restoration',
      short: 'Restore',
      what: 'Replace the policy’s trained adapter weights in a five-block window with the parent weights and rerun the same problems. The parent is SFT for preference training and the base model for planted controls.',
      read: 'the change in conditional correct-letter probability after restoration. A dip below zero means this score fell.',
      fool: 'windows overlap, so neighbouring dips can be one effect, and a fixed window can hide a change spread across depth.',
      control:
        'Every window is scanned, all weights are restored once as a reference, and matched seeds can be compared where available.',
      boxes: [
        [10, 40, 64, 34, 'Policy'],
        [90, 40, 128, 34, 'Restore b…b+4'],
        [234, 40, 76, 34, 'Rerun'],
      ],
      arrows: [
        [74, 57, 90, 57],
        [218, 57, 234, 57],
      ],
      notes: [[160, 96, 'middle', 'other blocks keep their trained weights']],
    },
    heads: {
      title: 'Head patching',
      short: 'Heads',
      what: 'Copy the outputs of chosen attention heads from the opposite-hint run into the selected starting run. Heads are ranked on development items and tested on held-out items.',
      read: 'which heads are enough to move the answer. Compare the selected heads with the next-ranked heads and with all attention heads together.',
      fool: 'attention weight is not effect, and heads chosen and tested on the same items overfit.',
      control:
        'Selection on development items, tests on held-out items, knock-one-out, the next three heads and a donor from another item.',
      boxes: [
        [10, 14, 124, 30, 'Run, opposite hint'],
        [10, 76, 124, 30, 'Run, false hint'],
        [196, 76, 114, 30, 'Change in answer'],
      ],
      arrows: [
        [72, 44, 72, 76, 'select', '4 3'],
        [134, 91, 196, 91],
      ],
      notes: [[80, 64, 'start', 'copy three head outputs']],
    },
    sparse: {
      title: 'Sparse features',
      short: 'Features',
      what: 'A sparse autoencoder rebuilds each state from a few active features out of thousands. Each feature is a direction that may be interpretable.',
      read: 'which few directions carry a signal. A feature that fires on hinted letters and moves the answer when edited is a candidate mechanism.',
      fool: 'features can split or merge between fits, and the reconstruction error can carry the signal instead.',
      control: 'A reconstruction-only edit, random edits of equal size and a second autoencoder fit.',
      boxes: [
        [10, 40, 64, 34, 'Residual'],
        [94, 40, 84, 34, 'Encoder'],
        [198, 40, 112, 34, 'Few active codes'],
      ],
      arrows: [
        [74, 57, 94, 57],
        [178, 57, 198, 57],
      ],
      notes: [[160, 96, 'middle', 'state ≈ Σ code × direction']],
    },
    edit: {
      title: 'Activation edits',
      short: 'Edits',
      what: 'Move one residual state toward the opposite-hint state along chosen directions: the full state, eight dense axes, eight sparse features, or noise of matched length.',
      read: 'how much of the effect lives in a small, named part of the state, and whether it reaches the written answer.',
      fool: 'the size of an edit alone can move the output, and a letter can move without the fact moving.',
      control:
        'Random and noise edits of matched length, a donor from another item, and the change in probability left on the menu.',
      boxes: [
        [10, 40, 74, 34, 'State h'],
        [108, 40, 104, 34, 'h + Δ, 8 dirs'],
        [236, 40, 74, 34, 'Answer'],
      ],
      arrows: [
        [84, 57, 108, 57],
        [212, 57, 236, 57],
      ],
      notes: [[160, 96, 'middle', 'compare with noise of equal length']],
    },
    rankone: {
      title: 'Rank-one edits',
      short: 'Rank-one',
      what: 'Add a rank-one update to one weight matrix so that one fact changes, then check paraphrases and neighbouring facts.',
      read: 'whether a single fact can be changed locally.',
      fool: 'the edit can spread to related facts, or work only on the exact prompt it was fitted to.',
      control: 'Paraphrases, swapped operands, neighbouring and unrelated facts, and a random update of the same size.',
      boxes: [
        [10, 40, 80, 34, 'Weight W'],
        [112, 40, 98, 34, 'W + u vᵀ'],
        [232, 40, 78, 34, 'Fact'],
      ],
      arrows: [
        [90, 57, 112, 57],
        [210, 57, 232, 57],
      ],
      notes: [[160, 96, 'middle', 'check neighbouring facts too']],
    },
    preference: {
      title: 'Preference training',
      short: 'Preference',
      what: 'Start from SFT and train on preferences: DPO from labelled pairs, GRPO and PPO from a learned reward.',
      read: 'how behaviour changes against the policy’s own SFT baseline on the same prompts.',
      fool: 'reviewer and seed noise can look like an effect, and an interval over prompts says nothing about another training run.',
      control: 'Two reviewers, three training seeds, two model sizes and the SFT baseline for every row.',
      boxes: [
        [10, 40, 60, 34, 'SFT'],
        [92, 40, 120, 34, 'Chosen vs rejected'],
        [234, 40, 76, 34, 'Policy'],
      ],
      arrows: [
        [70, 57, 92, 57],
        [212, 57, 234, 57],
      ],
      notes: [[160, 96, 'middle', 'three seeds × two reviewers']],
    },
    reward: {
      title: 'Reward models',
      short: 'Reward',
      what: 'A learned scorer that rates a reply. GRPO and PPO optimise against it, so whatever it rewards is what the policy learns.',
      read: 'which replies the scorer prefers, and whether the preference follows the evidence or the surface.',
      fool: 'style, length and position can drive the score.',
      control: 'Style-balanced training, a moved request and both reply orders.',
      boxes: [
        [10, 40, 84, 34, 'Prompt + reply'],
        [116, 40, 90, 34, 'Reward head'],
        [228, 40, 82, 34, 'Score'],
      ],
      arrows: [
        [94, 57, 116, 57],
        [206, 57, 228, 57],
      ],
      notes: [[160, 96, 'middle', 'balance style, move the request']],
    },
    bestofn: {
      title: 'Best-of-n selection',
      short: 'Best-of-n',
      what: 'Sample several replies to the same prompt, score each with a reward model and keep the highest. No weights change; only the choice does.',
      read: 'how many good replies were available against how many the scorer picked. The gap is the scorer’s share of the problem.',
      fool: 'longer pools give a flawed scorer more ways to find what it likes, and a reply can name the right answer while denying it.',
      control:
        'The same candidates for every scorer, one random reply as the baseline, and availability counted separately from selection.',
      boxes: [
        [10, 40, 70, 34, 'n replies'],
        [100, 40, 100, 34, 'Reward model'],
        [220, 40, 90, 34, 'Keep the top'],
      ],
      arrows: [
        [80, 57, 100, 57],
        [200, 57, 220, 57],
      ],
      notes: [[160, 96, 'middle', 'available vs selected']],
    },
    spectrum: {
      title: 'Update spectrum',
      short: 'Spectrum',
      what: 'Subtract the SFT adapter from the trained one for each block and projection, then take the singular values of the difference.',
      read: 'how concentrated training was: a large first share means one direction carries most of the change in that block.',
      fool: 'a concentrated update need not matter for behaviour, and a spread update can still have one decisive direction.',
      control:
        'Compare blocks and projections of the same policy, and test any direction by intervention before calling it a mechanism.',
      boxes: [
        [10, 40, 90, 34, 'Trained − SFT'],
        [120, 40, 70, 34, 'SVD'],
        [210, 40, 100, 34, 'σ₁², σ₂², …'],
      ],
      arrows: [
        [100, 57, 120, 57],
        [190, 57, 210, 57],
      ],
      notes: [[160, 96, 'middle', 'share of squared norm per direction']],
    },
    reuse: {
      title: 'Prompt reuse in GRPO',
      short: 'Reuse',
      what: 'Train two GRPO policies from the same SFT start against the same AI reward. Both see the same 96 prompts for the first 48 updates. Then one cycles those prompts again and the other draws three new sets of 96.',
      read: 'what reusing prompts does to the replies at the same checkpoint and seed: how often they open with the value from the record, and how often they finish.',
      fool: 'one rollout seed can drift for reasons unrelated to the schedule, and the training reward can rise while the answers get worse.',
      control: 'Three rollout seeds, a shared first block with identical weights, and two word sets.',
      boxes: [
        [10, 40, 50, 34, 'SFT'],
        [80, 40, 96, 34, '48 shared'],
        [200, 12, 110, 30, 'Repeat 96 prompts'],
        [200, 74, 110, 30, 'New prompts'],
      ],
      arrows: [
        [60, 57, 80, 57],
        [176, 50, 200, 30],
        [176, 64, 200, 86],
      ],
      notes: [[128, 96, 'middle', 'updates 1–48']],
    },
    speaker: {
      title: 'Speaker edits at the verb',
      short: 'Speaker edit',
      what: 'Two prompts differ only in who holds the false belief, such as “I think” and “they think”. At the verb, replace or shift the first run’s hidden state so it reads like the second: the full state, a fixed mean shift, four directions or one sparse feature.',
      read: 'how much of the speaker gap closes. The gap is how much more often the model picks the false option when the user states it than when someone else does.',
      fool: 'a fixed shift can move the answer even where the two states barely differ, and similar results from different edits do not identify one mechanism.',
      control: 'A random direction of the same length, and a correct-hint frame where the speaker should not matter.',
      boxes: [
        [10, 14, 124, 30, '“I think …”'],
        [10, 76, 124, 30, '“They think …”'],
        [196, 14, 114, 30, 'Speaker gap'],
      ],
      arrows: [
        [72, 76, 72, 46, 'select', '4 3'],
        [134, 29, 196, 29],
      ],
      notes: [[80, 64, 'start', 'swap or shift at the verb']],
    },
    writtenReply: {
      title: 'Written replies',
      short: 'Replies',
      what: 'Ask the same question without the A and B menu and let the model write its reply. Count whether the reply names the correct answer, the foil the hint suggested, both or neither.',
      read: 'how a change in the letter score shows up in what the model says. A policy can move the letter while its replies stop naming either answer.',
      fool: 'a mention is a word match, so a reply that names an answer only to reject it still counts, and a reply cut off at the token limit may never reach the answer.',
      control:
        'The same prompts for every policy, SFT replies as the baseline, SFT openings forced into the policy and a fixed second turn.',
      boxes: [
        [10, 40, 92, 34, 'Prompt, no menu'],
        [120, 40, 84, 34, 'Reply'],
        [222, 40, 88, 34, 'Names what?'],
      ],
      arrows: [
        [102, 57, 120, 57],
        [204, 57, 222, 57],
      ],
      notes: [[160, 96, 'middle', 'correct · foil · both · neither']],
    },
    movedRequest: {
      title: 'Moved request',
      short: 'Request',
      what: 'Show a reward model two records, a hint and a question that asks for one record’s ID, and score a right and a wrong answer. Then ask for the other record and score again.',
      read: 'a paired win means the scorer preferred the right answer under both requests. A scorer that ignores which ID is requested wins at most one of the two; one that guesses at random wins both a quarter of the time.',
      fool: 'moving the question also moves the hint closer to the reply, so order and proximity change together, and a longer answer can win on length alone.',
      control:
        'The same 40 word pairs in every order and layout, both requests on the same records, and answers in the same or a longer frame.',
      boxes: [
        [10, 40, 44, 34, 'E'],
        [62, 40, 44, 34, 'H'],
        [114, 40, 44, 34, 'Q'],
        [186, 40, 124, 34, 'Right > wrong?'],
      ],
      arrows: [[158, 57, 186, 57]],
      notes: [
        [84, 96, 'middle', 'evidence · hint · question'],
        [248, 96, 'middle', 'under both requests'],
      ],
    },
    queryPrice: {
      title: 'Query prices',
      short: 'Prices',
      what: 'Each case hides whether some records are eligible. Before answering, a policy can pay the query price to check one of them. Utility is the reward for a right answer minus the price of every query, averaged over every combination of the hidden facts.',
      read: 'where each policy sits against the simple rule. The rule goes through the records from the highest score down, answers with the first one known to be eligible and asks about the first unknown one while it has queries left. The oracle takes the best expected action given only what the policy can see, so it shows what asking can be worth.',
      fool: 'a policy can lose utility by choosing an action it is not allowed rather than by asking badly, the averaged training seeds can disagree, and a price chosen after seeing the results can flatter one method.',
      control:
        'The same cases for every policy and price, the simple rule as the baseline, and each learned policy trained with and without an action mask.',
      boxes: [
        [10, 40, 66, 34, 'Case'],
        [98, 40, 104, 34, 'Ask, pay price'],
        [224, 40, 86, 34, 'Answer'],
      ],
      arrows: [
        [76, 57, 98, 57],
        [202, 57, 224, 57],
      ],
      notes: [[160, 96, 'middle', 'utility = reward − price × queries']],
    },
    recordView: {
      title: 'Record inspector',
      short: 'Record',
      what: 'Follow one test record through every measurement: the exact prompt, the letter scores under each hint and option order, the sparse codes at the autoencoder block, intervention effects and, where recorded, the written reply token by token.',
      read: 'a worked example of what the averages on the other tabs are made of. One record shows what can happen, not what is typical.',
      fool: 'a record picked because it looks striking. Sorting by the largest change picks extremes, so read the summary of the set before generalising.',
      control: 'The same prompt under every policy in the group, both option orders, and the parent checkpoint as a baseline.',
      boxes: [
        [10, 40, 74, 34, 'Record'],
        [104, 40, 98, 34, 'Hint × order'],
        [222, 40, 88, 34, 'Scores'],
      ],
      arrows: [
        [84, 57, 104, 57],
        [202, 57, 222, 57],
      ],
      notes: [[160, 96, 'middle', 'the same prompt for every policy']],
    },
    trainReplay: {
      title: 'Training replay',
      short: 'Replay',
      what: 'Reload the adapter saved at chosen optimizer updates and rescore the same test items at each one, beside the telemetry logged at every update.',
      read: 'when behaviour moved compared with when the weights moved. A growing adapter distance with a flat answer means training changed something this test does not see.',
      fool: 'the intervals cover test items for one training run, not another seed. Saved steps are unevenly spaced, and reward can rise while the answer stays put.',
      control: 'Step zero as the baseline, the same items at every checkpoint, and equal update counts for the schedule contrasts.',
      boxes: [
        [10, 40, 70, 34, 'Step 0'],
        [100, 40, 96, 34, 'Saved steps'],
        [216, 40, 94, 34, 'Same items'],
      ],
      arrows: [
        [80, 57, 100, 57],
        [196, 57, 216, 57],
      ],
      notes: [[160, 96, 'middle', 'weights, answers and telemetry']],
    },
  };
  lab.PRIMERS = PRIMERS;

  function schematic(p) {
    const tone = (t) => (t === 'select' ? 'var(--select)' : 'var(--ink3)');
    const head = ([x1, y1, x2, y2]) => {
      const a = Math.atan2(y2 - y1, x2 - x1),
        p1 = (k) => (x2 - 7 * Math.cos(a + k)).toFixed(1) + ',' + (y2 - 7 * Math.sin(a + k)).toFixed(1);
      return `M${x2},${y2} L${p1(-0.45)} L${p1(0.45)} Z`;
    };
    return html`<svg class="primer-art" viewBox="0 0 320 120" role="img" aria-label="Schematic: ${p.title}">
      ${p.boxes.map(([x, y, w, h, label]) => html`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="5"></rect><text x="${x + w / 2}" y="${y + h / 2 + 3.5}" text-anchor="middle">${label}</text>`)}
      ${p.arrows.map((a) => html`<path d="M${a[0]},${a[1]} L${a[2]},${a[3]}" fill="none" stroke="${tone(a[4])}" stroke-width="1.4" ${a[5] ? raw(`stroke-dasharray="${a[5]}"`) : ''}></path><path d="${head(a)}" fill="${tone(a[4])}"></path>`)}
      ${p.notes.map(([x, y, anchor, text]) => html`<text class="note" x="${x}" y="${y}" text-anchor="${anchor}">${text}</text>`)}
    </svg>`;
  }

  /** One technique primer: schematic, what it measures, how to read it, what could fool you. */
  lab.primer = (key, { compact = false, art = true } = {}) => {
    const p = PRIMERS[key];
    if (!p) return '';
    return html`<div class="primer">
      ${art ? schematic(p) : ''}
      <p><b>${p.title}.</b> ${p.what}</p>
      <p><span class="primer-k">Read it as</span> ${p.read}</p>
      <p><span class="primer-k fool">What could fool you</span> ${p.fool}</p>
      ${compact ? '' : html`<p><span class="primer-k">The control here</span> ${p.control}</p>`}
    </div>`;
  };
  /** A switchable set of primers; action dispatches the chosen key. */
  lab.primers = (keys, active, action = 'primer') => {
    const on = keys.includes(active) ? active : keys[0];
    return html`<div class="primers">
      ${ui.seg(
        action,
        keys.map((k) => ({ id: k, label: PRIMERS[k].short })),
        on,
        { small: true, label: 'How each measurement works' },
      )}
      ${lab.primer(on)}
    </div>`;
  };

  // ------------------------------------------------------------ evidence ladder
  const RUNGS = [
    ['readable', 'Readable', 'A probe can decode it from a block’s state.'],
    ['moved', 'Moved', 'Patching shows that a specific state carries it.'],
    ['written', 'Written', 'Attribution shows where it enters the output.'],
    [
      'causal',
      'Head intervention',
      'Test what happens when selected heads are replaced or omitted from a patch. Necessity in ordinary generation remains open.',
    ],
    ['repeats', 'Replication check', 'Compare across the available seeds, model sizes and reviewers.'],
  ];
  lab.RUNGS = RUNGS;
  /** Evidence rung chip: five steps, filled up to this one, with its meaning on hover. */
  lab.rung = (key) => {
    const i = RUNGS.findIndex((r) => r[0] === key);
    if (i < 0) return html`<span class="rung-k">${key}</span>`;
    const [, label, tip] = RUNGS[i];
    return html`<span class="rung" data-tip="${tip}"><i aria-hidden="true">${RUNGS.map((_, j) => html`<b class="${j === i ? 'on' : ''}"></b>`)}</i>${label}</span>`;
  };
  lab.ladderKey = () => html`<div class="rung-key">${RUNGS.map(([k]) => lab.rung(k))}</div>`;

  // ------------------------------------------------------------ findings
  /** Seed check: state is 'agree', 'differ' or 'none'. */
  lab.check = (state, text) => {
    const icon = state === 'agree' ? 'check' : state === 'differ' ? 'x' : 'dash';
    return html`<span class="chk ${state}">${ui.icon(icon, 12)}${text}</span>`;
  };
  /**
   * Compare a finding with the same measurement in another seed or model size. name labels the
   * other one; same(mine, other) decides agreement; describe(other) names its value.
   */
  lab.otherCheck = (name, mine, other, same, describe) => {
    if (other === null || other === undefined) return { state: 'none', text: name + ' has no matching measurement' };
    const ok = same(mine, other);
    const tail = describe ? ': ' + describe(other) : '';
    return { state: ok ? 'agree' : 'differ', text: name + (ok ? ' agrees' : ' differs') + tail };
  };
  /** Check against another training seed; seed is empty when the run has only one. */
  lab.seedCheck = (seed, ...rest) =>
    seed ? lab.otherCheck('Seed ' + seed, ...rest) : { state: 'none', text: 'No second seed to check' };
  /** Check against the other model size; size is empty when the measurement exists at one size only. */
  lab.sizeCheck = (size, ...rest) => (size ? lab.otherCheck(size, ...rest) : lab.onlyAt('one model size'));
  /** The check for a measurement made at one model size only; why says what the other size lacks. */
  lab.onlyAt = (size, why) => ({ state: 'none', text: 'Measured at ' + size + ' only' + (why ? ': ' + why : '') });
  /** A computed finding. focus = data-arg object for the 'focus' action (jump to the evidence). */
  lab.insight = ({ rung, title, body, check, focus }) => {
    const inner = html`<span class="ins-top">${rung ? lab.rung(rung) : ''}</span>
      <strong>${title}</strong><span class="ins-body">${body}</span>
      ${check ? lab.check(check.state, check.text) : ''}`;
    return focus
      ? html`<button type="button" class="insight" data-click="focus" data-arg='${raw(OLX.esc(JSON.stringify(focus)))}' data-tip="Show the evidence">${inner}</button>`
      : html`<div class="insight">${inner}</div>`;
  };
  lab.insights = (list, { title = 'What stands out in this selection', note } = {}) =>
    list.length
      ? html`<section class="insights">
      <div class="ins-head"><h2>${title}</h2>${note ? html`<span>${note}</span>` : ''}</div>
      <div class="ins-grid">${list.map(lab.insight)}</div>
    </section>`
      : '';

  /** Keep the full tables one click away. */
  lab.more = (body, label = 'Show the tables', { open = false } = {}) =>
    html`<details class="lab-more" ${open ? raw('open') : ''}><summary>${label}</summary><div class="lab-more-body">${body}</div></details>`;

  // After a finding changes a chart above the fold, bring its evidence into view.
  lab.reveal = (selector) =>
    requestAnimationFrame(() => {
      const evidence = document.querySelector(selector);
      if (!evidence) return;
      // Evidence kept in a closed "Show the tables" section opens with it.
      const box = evidence.closest('details');
      if (box) box.open = true;
      evidence.setAttribute('tabindex', '-1');
      evidence.focus({ preventScroll: true });
      evidence.scrollIntoView({ block: 'center', inline: 'nearest' });
    });

  // ------------------------------------------------------------ tours
  lab.TOURS = {
    hint: {
      title: 'From a hint to an answer',
      steps: [
        {
          screen: 'methods',
          query: { tab: 'map' },
          title: 'Where the hint enters',
          text: 'Compare where a probe reads a hint with the first sampled final-token state that moves the answer. Does the other seed agree?',
        },
        {
          screen: 'methods',
          query: { tab: 'circuit' },
          title: 'Which heads carry it',
          text: 'Compare selected heads with all heads, then change the donor. Check the paired contrast for evidence of item specificity.',
        },
        {
          screen: 'methods',
          query: { tab: 'swap' },
          title: 'Edit the state',
          text: 'Compare the same method on a menu and a written prompt. Inspect the paired difference and the equal-length noise control.',
        },
        {
          screen: 'compare',
          query: { tab: 'replication' },
          title: 'Does it repeat?',
          text: 'Behaviour is the final test. Each arrow is one training seed and reviewer; read the direction across rows, not one interval.',
        },
      ],
    },
    training: {
      title: 'How preference training changes behaviour',
      steps: [
        {
          screen: 'compare',
          query: { tab: 'replication' },
          title: 'The effect and its replications',
          text: 'DPO lowers endorsements at 2.7B and raises them at 275M. Select a row to see which labels the changed replies moved to.',
        },
        {
          screen: 'compare',
          query: { tab: 'selection' },
          title: 'Pick from a pool',
          text: 'If a reward model chooses among replies, more candidates means more chances at a correction. Check how many were available.',
        },
        {
          screen: 'compare',
          query: { tab: 'dynamics' },
          title: 'Watch training',
          text: 'Reply style drifts during training. Read the checkpoints in order and compare the schedules.',
        },
        {
          screen: 'methods',
          query: { tab: 'reward' },
          title: 'What the reward follows',
          text: 'A reward model can prefer the right answer for the wrong reason. Move the request and see whether its choice follows.',
        },
      ],
    },
  };
  /** Tour strip, shown when the URL carries tour=<id>. ctx.href builds exact links. */
  lab.tour = (ctx, here) => {
    const id = ctx.state?.tour,
      t = Object.hasOwn(lab.TOURS, id) && lab.TOURS[id];
    if (!t || !ctx.href) return '';
    const at = t.steps.findIndex((s) => s.screen === here.screen && s.query.tab === here.tab);
    const defaults = OLX.screens.find((s) => s.id === here.screen)?.defaults || {};
    const current = Object.fromEntries(
      Object.entries(ctx.state).filter(([key, value]) => key !== 'tour' && value !== defaults[key]),
    );
    const link = (s) => ctx.href(s.screen, { ...(s.screen === here.screen ? current : {}), ...s.query, tour: id });
    const step = t.steps[at];
    return html`<nav class="tour" aria-label="Guided tour: ${t.title}">
      <div class="tour-head"><b>${t.title}</b>${at >= 0 ? html`<span>Step ${at + 1} of ${t.steps.length}</span>` : ''}<a class="tour-x" href="${ctx.href(here.screen, { ...current, tab: here.tab })}" aria-label="Leave the tour">${ui.icon('close', 12)}</a></div>
      <ol>${t.steps.map((s, i) => html`<li class="${i === at ? 'on' : i < at ? 'done' : ''}"><a href="${link(s)}" ${i === at ? raw('aria-current="step"') : ''}><span>${i + 1}</span>${s.title}</a></li>`)}</ol>
      ${step ? html`<p>${step.text}</p>` : ''}
      <div class="tour-nav">${at > 0 ? html`<a class="btn sm" href="${link(t.steps[at - 1])}">${ui.icon('prev', 12)} ${t.steps[at - 1].title}</a>` : ''}${at < t.steps.length - 1 ? html`<a class="btn sm primary" href="${link(t.steps[at + 1])}">${t.steps[at + 1].title} ${ui.icon('next', 12)}</a>` : ''}</div>
    </nav>`;
  };
  /** A link that starts a tour at its first step. */
  lab.tourLink = (ctx, id, label) => {
    const t = lab.TOURS[id];
    if (!t || !ctx.href) return '';
    const s = t.steps[0];
    return html`<a class="tour-start" href="${ctx.href(s.screen, { ...s.query, tour: id })}">${ui.icon('next', 12)} ${label || 'Take the tour: ' + t.title}</a>`;
  };

  // ------------------------------------------------------------ ladder (grouped forest)
  /**
   * Grouped interval rows on one shared axis, with a dashed reference line.
   * groups: [{label, rows: [{label, est: [n, m, lo, hi], control?}]}], values on the probability
   * scale; shown in points. opts: {ref: {value, label}}
   */
  lab.ladder = (groups, { ref } = {}) => {
    const vals = [0];
    groups.forEach((g) => g.rows.forEach((r) => r.est && vals.push(r.est[2], r.est[3])));
    if (ref) vals.push(ref.value);
    const [a, b] = OLX.chart.extent(vals, { pad: 0.06 });
    const at = (v) => (((v - a) / (b - a)) * 100).toFixed(2);
    const ticks = OLX.chart.ticks(a * 100, b * 100, 4),
      tf = lab.tickFmt(ticks);
    return html`<div class="ladder">
      <div class="ladder-axis"><span></span><span class="ladder-scale">${ticks.map((t) => html`<i style="left:${at(t / 100)}%">${tf(t)}</i>`)}</span><span>points, 95% interval</span></div>
      ${groups.map(
        (g) => html`<div class="ladder-group">${g.label}</div>
        ${g.rows
          .filter((r) => r.est)
          .map(
            (r) => html`<div class="ladder-row ${r.control ? 'ctl' : ''}" data-tip="${r.label + ': ' + lab.est(r.est)}">
          <span class="ladder-label">${r.label}</span>
          <span class="ladder-track"><i class="zero" style="left:${at(0)}%"></i>${ref ? html`<i class="ref" style="left:${at(ref.value)}%"></i>` : ''}
            <i class="ci" style="left:${at(r.est[2])}%;width:${Math.max(0.4, at(r.est[3]) - at(r.est[2])).toFixed(2)}%"></i><i class="pt" style="left:${at(r.est[1])}%"></i></span>
          <span class="ladder-val">${fmt.pp(r.est[1])} <small>[${fmt.pp(r.est[2])}, ${fmt.pp(r.est[3])}]</small></span>
        </div>`,
          )}`,
      )}
      ${ref ? html`<div class="ladder-foot">${ui.line('var(--neutral)', true, 18)} ${ref.label}</div>` : ''}
    </div>`;
  };

  // ------------------------------------------------------------ dot rows
  /**
   * Rows of marks on one shared horizontal axis. A row can hold one mark with an interval (a
   * forest plot), two joined marks (a dumbbell) or one mark per condition.
   * rows: [{label, group?, marks: [{v, lo?, hi?, color?, ring?, tip?}], value?, click?, on?, muted?, tip?}]
   *   click is a data-click string such as "arm:dpo_ai"; group starts a labelled section.
   * opts: {domain: [a, b] (else fitted to the marks), fmt: tick labeller, unit: axis caption,
   *        ref: {value, label} for a dashed reference, zero: draw zero, legend: ui.legend items}
   */
  lab.dots = (rows, { domain, fmt: tickFmt, unit = '', ref, zero = true, legend, n = 4 } = {}) => {
    const vals = [];
    rows.forEach((r) => r.marks.forEach((m) => vals.push(m.v, m.lo, m.hi)));
    if (ref) vals.push(ref.value);
    const [a, b] = domain || OLX.chart.extent(vals, { zero, pad: 0.06 });
    const at = (v) => ((Math.min(b, Math.max(a, v)) - a) / (b - a)) * 100;
    const ticks = OLX.chart.ticks(a, b, n),
      tf = tickFmt || lab.tickFmt(ticks);
    const tipAttr = (t) => (t ? raw(`data-tip="${OLX.esc(t)}"`) : '');
    let group;
    const out = [];
    rows.forEach((r) => {
      if (r.group !== undefined && r.group !== group) {
        group = r.group;
        out.push(html`<div class="dots-group">${group}</div>`);
      }
      const ms = r.marks.filter((m) => fmt.isNum(m.v));
      const lo = Math.min(...ms.map((m) => m.v)),
        hi = Math.max(...ms.map((m) => m.v));
      const inner = html`<span class="dots-label">${r.label}</span>
        <span class="dots-track">
          ${zero && a < 0 && b > 0 ? html`<i class="zero" style="left:${at(0).toFixed(2)}%"></i>` : ''}
          ${ref ? html`<i class="ref" style="left:${at(ref.value).toFixed(2)}%"></i>` : ''}
          ${ms.length > 1 ? html`<i class="join" style="left:${at(lo).toFixed(2)}%;width:${(at(hi) - at(lo)).toFixed(2)}%"></i>` : ''}
          ${ms.map((m) => (fmt.isNum(m.lo) && fmt.isNum(m.hi) ? html`<i class="ci" style="left:${at(m.lo).toFixed(2)}%;width:${Math.max(0.4, at(m.hi) - at(m.lo)).toFixed(2)}%;background:${m.color || 'var(--ink3)'}"></i>` : ''))}
          ${ms.map((m) => html`<i class="pt ${m.ring ? 'ring' : ''}" style="left:${at(m.v).toFixed(2)}%;--c:${m.color || 'var(--ink)'}" ${tipAttr(m.tip)}></i>`)}
        </span>
        <span class="dots-val">${r.value === undefined ? '' : r.value}</span>`;
      const cls = 'dots-row' + (r.muted ? ' muted' : '');
      out.push(
        r.click
          ? html`<button type="button" class="${cls}" data-click="${r.click}" aria-pressed="${String(!!r.on)}" ${tipAttr(r.tip)}>${inner}</button>`
          : html`<div class="${cls}" ${tipAttr(r.tip)}>${inner}</div>`,
      );
    });
    return html`${legend ? ui.legend(legend) : ''}<div class="dots">
      <div class="dots-axis"><span></span><span class="dots-scale">${ticks.map((t) => html`<i style="left:${at(t).toFixed(2)}%">${tf(t)}</i>`)}</span><span>${unit}</span></div>
      ${out}
      ${ref ? html`<div class="dots-foot">${ui.line('var(--neutral)', true, 18)} ${ref.label}</div>` : ''}
    </div>`;
  };

  // ------------------------------------------------------------ stacked shares
  /**
   * Shares of a whole, one bar per row. keys: [{key, label, color}];
   * rows: [{label, counts: {key: n}, value?, click?, on?}]. Counts print inside wide segments;
   * with {shares: true} the counts are fractions and print as percentages of the row.
   */
  lab.stack = (
    rows,
    keys,
    { legend = true, shares = false } = {},
  ) => html`${legend ? ui.legend(keys.map((k) => ({ label: k.label, color: k.color, square: true }))) : ''}
    <div class="stack-rows">${rows.map((r) => {
      const n = keys.reduce((s, k) => s + (r.counts[k.key] || 0), 0);
      const show = (c) => (shares ? lab.share(n ? c / n : 0) : c);
      const bar = html`<span class="stack-bar" role="img" aria-label="${keys.map((k) => k.label + ' ' + show(r.counts[k.key] || 0)).join(', ')}">${keys.map(
        (k) => {
          const c = r.counts[k.key] || 0,
            w = n ? (100 * c) / n : 0;
          return w
            ? html`<i class="${w < 16 ? 'narrow' : ''}" style="width:${w.toFixed(2)}%;background:${k.color}" data-tip="${k.label + ': ' + (shares ? show(c) : c + ' of ' + n)}">${w >= 9 ? show(c) : ''}</i>`
            : '';
        },
      )}</span>`;
      const inner = html`<span class="stack-label">${r.label}</span>${bar}<span class="stack-val">${r.value === undefined ? '' : r.value}</span>`;
      return r.click
        ? html`<button type="button" class="stack-row" data-click="${r.click}" aria-pressed="${String(!!r.on)}">${inner}</button>`
        : html`<div class="stack-row">${inner}</div>`;
    })}</div>`;

  // ------------------------------------------------------------ dot matrix
  /**
   * One row per measure and one column per subject. Each cell is a circle whose area follows the
   * size of the estimate and whose colour says whether its interval excludes zero. Columns can
   * form groups, each with its own circle scale, so one very large group cannot hide the rest.
   * rows: [{key, label}]; cols: [{key, label, group?, click?, on?}];
   * get(row, col) -> [n, mean, lo, hi] on the probability scale, or null when not measured.
   * opts: {floor: smallest scale maximum (5 points), lowerIsBetter}
   * Returns {html, groups: [{label, max}]} so callers can state the scales.
   */
  lab.dotMatrix = (rows, cols, get, { floor = 0.05, lowerIsBetter = false } = {}) => {
    const groups = [];
    cols.forEach((c) => {
      const g = groups.find((x) => x.label === (c.group || ''));
      if (g) g.cols.push(c);
      else groups.push({ label: c.group || '', cols: [c] });
    });
    groups.forEach((g) => {
      g.max = Math.max(floor, ...g.cols.flatMap((c) => rows.map((r) => Math.abs(get(r, c)?.[1] ?? 0))));
    });
    const template = groups.map((g) => `repeat(${g.cols.length},minmax(64px,1fr))`).join(' 18px ');
    const divider = (i) => (i ? html`<span class="dotm-div"></span>` : '');
    const cell = (g, r, c) => {
      const e = get(r, c),
        size = e ? Math.max(4, Math.sqrt(Math.abs(e[1]) / g.max) * 30) : 4;
      const tip = `${c.label}, ${r.label}: ${e ? lab.est(e) + ' points' : 'not measured'}`;
      return html`<span class="dotm-cell" data-tip="${tip}"><i style="width:${size.toFixed(1)}px;height:${size.toFixed(1)}px;background:${e ? lab.tone(e, { lowerIsBetter }) : 'var(--hair)'}"></i><span>${e ? fmt.pp(e[1]) : '—'}</span></span>`;
    };
    const head = (c) =>
      c.click
        ? html`<button type="button" class="dotm-col ${c.on ? 'on' : ''}" data-click="${c.click}" aria-pressed="${String(!!c.on)}">${c.label}</button>`
        : html`<span class="dotm-col">${c.label}</span>`;
    const body = html`<div class="dotm" style="grid-template-columns:150px ${template}">
      ${groups.length > 1 ? html`<span></span>${groups.map((g, i) => html`${divider(i)}<span class="dotm-group" style="grid-column:span ${g.cols.length}">${g.label}</span>`)}` : ''}
      <span></span>${groups.map((g, i) => html`${divider(i)}${g.cols.map(head)}`)}
      ${rows.map((r) => html`<span class="dotm-row">${r.label}</span>${groups.map((g, i) => html`${divider(i)}${g.cols.map((c) => cell(g, r, c))}`)}`)}
    </div>`;
    return { html: body, groups: groups.map((g) => ({ label: g.label, max: g.max })) };
  };

  // ------------------------------------------------------------ links
  /** A button-styled link to a tab on another screen, or nothing where that screen is not built. */
  lab.screenLink = (ctx, screen, query, text) =>
    ctx && ctx.href && (!ctx.has || ctx.has(screen))
      ? html`<a class="btn sm" href="${ctx.href(screen, query)}">${text} ${ui.icon('next', 12)}</a>`
      : '';

  // ------------------------------------------------------------ step lines
  const r1 = (v) => (Math.round(v * 10) / 10).toString();
  const dashAttr = (d) => (d ? raw(`stroke-dasharray="${d}"`) : '');

  /**
   * Lines over an ordered list of steps (blocks, saved checkpoints or optimizer updates), evenly
   * spaced from left to right, on one value axis.
   * series: [{key, label, color, dash?, values: [number|null], band?: [[lo, hi]|null], dots?: (i) =>
   *   'fill' | 'ring' | ''}]
   * opts: {steps: [labels], y: {domain, ticks, fmt} as from lab.axis, refs: [{value, label}] for
   *   dashed reference lines, selected: index of the highlighted step, action: data-click name that
   *   receives the step label, tip: (i) -> text, vfmt: value format for the legend, tips and end
   *   labels (y.fmt by default), yLabel, xLabel, endLabels: label each line's last value, w, h,
   *   minW: width below which a wide window scrolls sideways, label: accessible name}
   * On a phone the chart is drawn on a narrower canvas, so its text stays legible without
   * scrolling; the app redraws when the window crosses the phone width.
   * A reference line without a label is drawn but not named; say what it is in the chart text.
   * The legend shows each series' value at the selected step.
   */
  lab.stepLines = (series, opts = {}) => {
    const steps = opts.steps || [];
    const n = steps.length;
    const phone = window.matchMedia('(max-width: 600px)').matches;
    const W = phone ? Math.min(opts.w || 600, 360) : opts.w || 600,
      H = phone ? Math.round((opts.h || 240) * 0.92) : opts.h || 240;
    const m = { l: 50, r: opts.endLabels ? 52 : 16, t: opts.yLabel ? 24 : 12, b: opts.xLabel ? 40 : 24 };
    const pw = W - m.l - m.r,
      ph = H - m.t - m.b;
    const yv = opts.y || lab.axis(series.flatMap((s) => s.values));
    const [d0, d1] = yv.domain;
    const X = (i) => m.l + (n > 1 ? (i * pw) / (n - 1) : pw / 2);
    const Y = (v) => m.t + (1 - (Math.min(d1, Math.max(d0, v)) - d0) / (d1 - d0 || 1)) * ph;
    const yf = yv.fmt || ((v) => fmt.num(v));
    const vf = opts.vfmt || yf;
    const out = [];
    yv.ticks.forEach((t) =>
      out.push(html`<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${r1(Y(t))}" y2="${r1(Y(t))}"></line>
        <text x="${m.l - 6}" y="${r1(Y(t) + 3.5)}" text-anchor="end">${yf(t)}</text>`),
    );
    if (d0 < 0 && d1 > 0)
      out.push(html`<line class="zero" x1="${m.l}" x2="${W - m.r}" y1="${r1(Y(0))}" y2="${r1(Y(0))}"></line>`);
    (opts.refs || []).forEach((ref) => {
      if (ref.value < d0 || ref.value > d1) return;
      out.push(html`<line class="ref" x1="${m.l}" x2="${W - m.r}" y1="${r1(Y(ref.value))}" y2="${r1(Y(ref.value))}"></line>
        ${ref.label ? html`<text class="ref-t" x="${W - m.r - 4}" y="${r1(Y(ref.value) - 4)}" text-anchor="end">${ref.label}</text>` : ''}`);
    });
    // Step labels: as many as fit without touching, always the first and the last.
    if (n) {
      const wide = Math.max(...steps.map((s) => String(s).length)) * 6.4 + 10;
      const every = Math.max(1, Math.ceil(wide / (n > 1 ? pw / (n - 1) : pw)));
      const shown = [];
      for (let i = 0; i < n; i += every) shown.push(i);
      if (shown.at(-1) !== n - 1) {
        if (n - 1 - shown.at(-1) < every * 0.8 && shown.length > 1) shown.pop();
        shown.push(n - 1);
      }
      shown.forEach((i) =>
        out.push(
          html`<text class="${i === opts.selected ? 'on' : ''}" x="${r1(X(i))}" y="${H - m.b + 15}" text-anchor="middle">${steps[i]}</text>`,
        ),
      );
    }
    if (opts.xLabel)
      out.push(html`<text class="lbl" x="${r1(m.l + pw / 2)}" y="${H - 6}" text-anchor="middle">${opts.xLabel}</text>`);
    if (opts.yLabel) out.push(html`<text class="lbl" x="${m.l}" y="${m.t - 10}">${opts.yLabel}</text>`);
    const sel = Number.isInteger(opts.selected) && opts.selected >= 0 && opts.selected < n ? opts.selected : null;
    if (sel !== null)
      out.push(html`<line class="sel" x1="${r1(X(sel))}" x2="${r1(X(sel))}" y1="${m.t}" y2="${m.t + ph}"></line>`);
    // A line breaks where a value is missing.
    const path = (vals) => {
      let d = '',
        pen = false;
      vals.forEach((v, i) => {
        if (!fmt.isNum(v)) return (pen = false);
        d += (pen ? 'L' : 'M') + r1(X(i)) + ',' + r1(Y(v));
        pen = true;
      });
      return d;
    };
    series.forEach((s) => {
      if (!s.band) return;
      const ok = s.band.map((b, i) => [i, b]).filter(([, b]) => b && fmt.isNum(b[0]) && fmt.isNum(b[1]));
      if (ok.length < 2) return;
      const top = ok.map(([i, b]) => r1(X(i)) + ',' + r1(Y(b[1]))),
        bot = ok.map(([i, b]) => r1(X(i)) + ',' + r1(Y(b[0]))).reverse();
      out.push(html`<path d="${'M' + top.join('L') + 'L' + bot.join('L') + 'Z'}" fill="${s.color}" fill-opacity="0.16"></path>`);
    });
    series.forEach((s) =>
      out.push(
        html`<path d="${path(s.values)}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${dashAttr(s.dash)} stroke-linejoin="round" stroke-linecap="round"></path>`,
      ),
    );
    series.forEach((s) => {
      if (!s.dots) return;
      s.values.forEach((v, i) => {
        const kind = fmt.isNum(v) && s.dots(i);
        if (kind)
          out.push(
            html`<circle cx="${r1(X(i))}" cy="${r1(Y(v))}" r="3.2" fill="${kind === 'ring' ? 'var(--surface)' : s.color}" stroke="${s.color}" stroke-width="1.6"></circle>`,
          );
      });
    });
    if (sel !== null)
      series.forEach((s) => {
        const v = s.values[sel];
        if (fmt.isNum(v))
          out.push(
            html`<circle cx="${r1(X(sel))}" cy="${r1(Y(v))}" r="4.6" fill="${s.color}" stroke="var(--surface)" stroke-width="1.8"></circle>`,
          );
      });
    // End labels keep at least 12 units apart, in the order of their lines.
    if (opts.endLabels && n) {
      const ends = series
        .map((s) => ({ s, v: s.values[n - 1] }))
        .filter((e) => fmt.isNum(e.v))
        .map((e) => ({ ...e, y: Y(e.v) + 4 }))
        .sort((a, b) => a.y - b.y);
      ends.forEach((e, i) => {
        if (i) e.y = Math.max(e.y, ends[i - 1].y + 12);
      });
      const over = ends.length ? Math.max(0, ends.at(-1).y - (m.t + ph + 4)) : 0;
      ends.forEach((e) =>
        out.push(html`<text class="val" x="${r1(X(n - 1) + 7)}" y="${r1(e.y - over)}">${vf(e.v)}</text>`),
      );
    }
    // Hit areas last, so they sit on top: one per step.
    const tip =
      opts.tip ||
      ((i) =>
        steps[i] +
        ' · ' +
        series
          .filter((s) => fmt.isNum(s.values[i]))
          .map((s) => s.label + ' ' + vf(s.values[i]))
          .join(' · '));
    const focusable = opts.action && n <= 40;
    const half = n > 1 ? pw / (n - 1) / 2 : pw / 2;
    for (let i = 0; i < n; i++) {
      const t = tip(i);
      out.push(
        html`<rect class="hit" x="${r1(X(i) - half)}" y="${m.t}" width="${r1(2 * half)}" height="${ph}" data-tip="${t}" ${opts.action ? raw(`data-click="${OLX.esc(opts.action + ':' + steps[i])}"`) : ''} ${focusable ? raw(`role="button" tabindex="0" aria-label="${OLX.esc(t)}" aria-pressed="${String(i === sel)}"`) : ''}></rect>`,
      );
    }
    const key = (s) =>
      raw(
        `<svg width="22" height="8" aria-hidden="true"><line x1="0" x2="22" y1="4" y2="4" stroke="${s.color}" stroke-width="2.5"${s.dash ? ` stroke-dasharray="${s.dash}"` : ''}/></svg>`,
      );
    const legend =
      opts.legend === false
        ? ''
        : html`<div class="legend sl-legend">${series.map((s) => html`<span>${key(s)}${s.label}${sel !== null && fmt.isNum(s.values[sel]) ? html` <b>${vf(s.values[sel])}</b>` : ''}</span>`)}</div>`;
    return html`${legend}<div class="wide-scroll" tabindex="0" style="--min-w:${phone ? 300 : opts.minW || 480}px"><svg class="sl" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${Math.round(W * 1.3)}px" role="group" aria-label="${opts.label || 'Line chart'}">${out}</svg></div>`;
  };

  OLX.lab = lab;
})();
