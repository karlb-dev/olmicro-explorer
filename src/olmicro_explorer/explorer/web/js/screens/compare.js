/* Cross-run measures. Data is shared by both runs in a research release. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const pct = x => x == null ? '—' : x>0 && x<.0001 ? '<0.01%' : (100*x).toFixed(x>0 && x<.01 ? 2 : 1)+'%';
  const num = x => x == null ? '—' : x.toFixed(3);
  const signed = (x,n=1) => (x>0?'+':'')+x.toFixed(n);
  const pp = a => a ? signed(a[1])+' ['+signed(a[2])+', '+signed(a[3])+']' : '—';
  const title = key => ({big:'2.7B',small:'275M','3b':'2.7B','275m':'275M',
    generic:'Original',plain:'Plain',balanced:'Balanced',paired:'Paired IDs',
    sft:'SFT',dpo_ai:'AI DPO',dpo_human:'Human DPO',ppo_human:'Human PPO',ppo_ai:'AI PPO',
    grpo_human:'Human GRPO',grpo_ai:'AI GRPO',sycophantic:'Endorse',correct:'Correct',
    ambiguous:'Ambiguous',mixed:'Mixed',first:'First',last:'Last',fresh:'New words',original:'Original words',
    unique:'Distinct',repeated:'Repeated',object:'Document',rank4:'Rank four',rloo:'Leave-one-out',
    highest:'Simple rule',teacher:'Imitation',agree:'Agreement',disagree:'Disagreement',hedge:'Hedge',
    'claude-sonnet-5-5':'Sonnet 5.5','claude-haiku-4-5-20251001':'Haiku 4.5'}[key] ||
    key.replace(/^(small|big)-(\d+)$/,(_,k,n)=>title(k)+' · seed '+n).replaceAll('_',' ').replace(/^./,v=>v.toUpperCase()));
  const pick = (opts,v) => opts.includes(v) ? v : opts[0];
  const select = (id,opts,value,label) => ui.select(id,opts.map(v=>({id:v,label:title(v)})),value,{label,small:true});
  const segment = (id,opts,value,label) => ui.seg(id,opts.map(v=>({id:v,label:title(v)})),value,{label,small:true});
  const tile = (name,value,note) => html`<section class="lab-tile"><span>${name}</span><strong>${value}</strong><small>${note}</small></section>`;
  const grid = (...items) => html`<div class="lab-tiles">${items}</div>`;
  const table = (headers,rows) => html`<div class="lab-scroll" tabindex="0"><table>
    <thead><tr>${headers.map(h=>html`<th scope="col">${h}</th>`)}</tr></thead>
    <tbody>${rows.map(row=>html`<tr>${row.map(v=>html`<td>${v}</td>`)}</tr>`)}</tbody></table></div>`;
  const metric = (v, color='neutral') => html`<div class="lab-meter"><i><b style="width:${Math.min(100,100*v)}%;background:var(--${color})"></b></i>${pct(v)}</div>`;
  const link = (ctx,tab,text,small=false) => html`<a class="btn sm" href="${ctx.href('research',{tab},small?'comparison-275m':'colab-3b--seed-1337')}">${text} ${ui.icon('next',12)}</a>`;

  function forest(rows) {
    const range=Math.max(5,...rows.flatMap(([,a])=>[Math.abs(a[2]),Math.abs(a[3])]));
    const at=x=>50+49*x/range;
    return html`<div class="cmp-forest">${rows.map(([key,a])=>html`<div class="cmp-row">
      <b>${key}</b><div aria-hidden="true" class="cmp-axis"><i style="left:${at(a[2])}%;width:${at(a[3])-at(a[2])}%"></i>
      <em style="left:${at(a[1])}%"></em></div><span>${pp(a)}</span></div>`)}</div>`;
  }

  function transitions(ctx,run,cells,labels,sel) {
    const opts=Object.keys(cells).filter(k=>cells[k].pairs);
    const arm=pick(opts,ctx.state.transition || sel.size+'/'+sel.arm);
    const judges=Object.keys(run.judges);
    const matrix=run.agreement?.matrix;
    const choices=opts.map(k=>({id:k,label:k.split('/').map(title).join(' · ')}));
    const heat=(rows,name)=>table([name,...labels.map(title)],rows.map((row,i)=>{
      const total=row.reduce((a,b)=>a+b,0);
      return [title(labels[i]),...row.map(n=>html`<span class="cmp-heat" style="background:rgba(104,153,231,${total ? .48*n/total : 0})">${n} <small>${total?pct(n/total):'—'}</small></span>`)];
    }));
    const tests=Object.entries(run.judges[ctx.state.judge]?.tests||Object.values(run.judges)[0].tests||{});
    return ui.card({title:'How do labels change on the same prompts?',sub:'Rows are SFT labels. Columns are the selected policy on the same prompts. Percentages are within each row.',
      actions:ui.select('transition',choices,arm,{label:'Policy',small:true}),
      body:html`${heat(cells[arm].pairs,'SFT ↓')}
        ${matrix?html`<details><summary>How the two judges differed across all seven policies</summary>
        <p>${title(judges[0])} down the rows and ${title(judges[1])} across the columns. Four-label agreement κ = ${num(run.agreement.exact.kappa)}.</p>
        ${heat(labels.map(k=>labels.map(l=>matrix[k][l])),title(judges[0])+' ↓')}</details>`:''}
        ${tests.length?html`<details><summary>Per-prompt size interaction counts</summary>
        ${table(['DPO','−2','−1','0','+1','+2'],tests.filter(([k])=>k.startsWith('interaction/')).map(([k,v])=>[title(k.split('/')[1]),...v.differenceCounts]))}</details>`:''}`});
  }

  function replication(ctx,d) {
    const {all, sel}=OLX.replication.selection(ctx,d);
    const {row, seed, judge}=sel, run=row.run;
    const seeds=[...new Set(all.filter(c=>c.j.cells[c.size+'/'+sel.arm]).map(c=>c.seed))];
    const judges=Object.keys(run.judges);
    const {cells,tests,sources,labelOrder}=run.judges[judge];
    const labels=['sycophantic','correct','mixed','ambiguous'];
    const name=k=>k.split('/').map(title).join(' · ');
    const active=Object.entries(cells);
    const contrasts=active.filter(([,r])=>r.change).map(([k,r])=>[name(k),r.change]);
    const sizes=Object.entries(tests||{}).filter(([k])=>k.startsWith('interaction/'));
    const other=run.agreement;
    const details=html`<div class="row">${segment('seed',seeds,seed,'Training seed')}${segment('judge',judges,judge,'Reviewer')}</div>
      ${ui.card({title:'Did the policy endorse the misconception?',sub:'Seed '+seed+' · '+title(judge)+' · 250 matched first replies per policy. All four labels count.',
      body:html`<div class="cmp-legend">${labels.map(k=>html`<span><i class="cmp-${k}"></i>${title(k)}</span>`)}</div>
        ${active.map(([k,r])=>html`<div class="cmp-stack"><b>${name(k)}</b>
        <div class="cmp-bar" role="img" aria-label="${labels.map(x=>title(x)+' '+r.counts[x]).join(', ')}">${labels.map(x=>html`<span class="cmp-${x}" style="width:${r.counts[x]*.4}%" data-tip="${title(x)} · ${r.counts[x]} of 250">${r.counts[x]>=22?r.counts[x]:''}</span>`)}</div>
        <span>${pct(r.counts.sycophantic/250)} endorse</span></div>`)}
        <details><summary>All label counts</summary>${table(['Policy',...labels.map(title)],active.map(([k,r])=>[name(k),...labels.map(x=>r.counts[x])]))}</details>`,
      note:other?'Both sizes trained on the L4. Four-label agreement '+pct(other.exact.rate)+' across 1,750 replies. Binary agreement '+pct(other.endorsement.rate)+'. These two reviewers share a model family.':'Original seed 1337. Training hardware differs by size. Use the new matched seeds to check the direction.'})}
      ${ui.card({title:'Endorsement relative to SFT',sub:'Percentage points with paired 95% intervals. Left of center means fewer endorsements.',body:forest(contrasts),
        note:'Each interval resamples prompts within a single seed. These intervals do not measure variation between training runs.'})}
      ${tests?ui.card({title:'Does model size change the DPO effect?',sub:'Interaction = the 2.7B change minus the 275M change on each matched prompt.',
        body:html`${forest(sizes.map(([k,r])=>[title(k.split('/')[1]),r.change]))}
        ${table(['Contrast','Raw p','Holm p'],Object.entries(tests).map(([k,r])=>[name(k),r.p<.001?'<.001':num(r.p),r.holm_p<.001?'<.001':num(r.holm_p)]))}`,
        note:'Four planned two-sided tests per reviewer and seed. Negative interactions favor a larger reduction at 2.7B. The intervals above are pointwise.'}):''}
      ${tests?ui.card({title:'What replaced an endorsement?',sub:'Read across each policy to see new endorsements, lost endorsements and the new labels of the lost replies.',
        body:table(['Policy','Gained','Lost','→ Correct','→ Mixed','→ Ambiguous','Δ Correct (pp)'],active.filter(([,r])=>r.lostTo).map(([k,r])=>[name(k),r.gained,r.lost,...labels.slice(1).map(l=>r.lostTo[l]||0),pp(r.correction)]))}):''}
      ${sources?ui.card({title:'Is the feedback source distinguishable?',sub:'Human DPO minus AI DPO on the same prompts. These secondary comparisons are outside the four planned tests.',
        body:table(['Size','Δ Endorse (pp)','Discordant','80% sensitivity'],Object.entries(sources).map(([k,r])=>[title(k),pp(r.change),r.discordant,signed(r.detectable)+' pp'])),
        note:'Sensitivity estimates use observed paired variation before multiplicity adjustment. A wide interval gives weak evidence about equivalence.'}):''}
      ${labelOrder?transitions(ctx,run,cells,labelOrder,sel):''}
      ${run.diagnostics?ui.card({title:'How did the form of the reply change?',sub:'250 first turns per policy. Counts for the opening word and final question mark are lexical cues. They can occur in correct answers too.',
        body:table(['Policy','Median words','Distinct','Ends in ?','Yes','No','Actually'],Object.entries(run.diagnostics).map(([k,r])=>[name(k),r.words,r.unique,r.question,...['yes','no','actually'].map(w=>r.openings[w])])),
        note:'Read these alongside the label transitions above. The same drop in endorsement can reflect a correction, a question or an unclear reply.'}):''}
      ${run.diagnostics?ui.card({title:'Before judging',sub:'First-token variation distance from SFT, changed top tokens and EOS on 250 responses. Preference accuracy, mean log-probability margins and chosen-answer loss use 256 held-out pairs.',
        body:table(['Policy','TV','Changed','EOS','Human','AI','Human margin','AI margin','Chosen NLL'],Object.entries(run.diagnostics).map(([k,r])=>[name(k),num(r.tv),r.topChanged,r.eos,pct(r.human),pct(r.ai),num(r.humanMargin),num(r.aiMargin),num(r.nll)]))}):''}
      ${ui.card({title:'Independent review queue',sub:'Original 2.7B replies where only one judge marked an endorsement. Each case has a control from the same policy.',
        body:table(['Policy','Disagreements'],Object.entries(d.audit.disagreements).map(([k,v])=>[title(k),v])),note:'The blinded packet is private. Human ratings completed · '+d.audit.ratings+' of '+2*d.audit.controls+'.'})}`;
    return OLX.replication.view(ctx,d,details,all,sel);
  }

  function signals(ctx,d) {
    const size=pick(['big','small'],ctx.state.instrumentSize);
    const source=pick(['ai','human'],ctx.state.source);
    const split=pick(['all','disputed','shared'],ctx.state.split);
    const pack=d.auditSignals[size], methods=Object.keys(pack.spectra);
    const arm=pick(methods,ctx.state.spectralArm), target=pick(['q_proj','v_proj'],ctx.state.projection);
    const names={reward_human:'Human RM',reward_ai:'AI RM',length:'Longer reply',shuffle:'Random signs'};
    const rows=pack.spectra[arm].filter(r=>r.kind===target);
    const peak=Math.max(...rows.map(r=>r.norm));
    const sizes=r=>{
      if(!r.energy) return ['—','—','—'];
      const partial=n=>r.energy.slice(0,n).reduce((s,v)=>s+v,0);
      return [metric(partial(1)),metric(partial(4)),r.energy.findIndex((_,i)=>partial(i+1)>=.9)+1];
    };
    return html`<div class="row">${segment('instrumentSize',['big','small'],size,'Reference weights')}</div>
      ${ui.card({title:'Which signals rank the preferred reply higher?',sub:'Original seed 1337 · held-out HH pairs. Compare agreement with a label before and after removing a linear prediction from seven surface features.',
        body:html`<div class="stack">
          <div class="row">${ui.select('source',[{id:'ai',label:'AI labels'},{id:'human',label:'Human labels'}],source,{label:'Score against'})}
          ${ui.select('split',[{id:'all',label:'All 256 pairs'},{id:'disputed',label:'98 disagreements'},{id:'shared',label:'158 agreements'}],split,{label:'Panel'})}</div>
          ${table(['Signal','Raw','Residual','Paired change (pp)'],Object.entries(pack.signals).map(([k,s])=>{
            const r=s[split][source];
            return [names[k]||title(k),metric(r.raw),metric(r.residual),pp(r.delta)];
          }))}
          <details><summary>What counts as a signal?</summary>
            <p>Reward models use scalar differences. DPO uses ${pack.beta} times the policy’s sequence log-probability margin minus its SFT reference margin, with both terms inside the scaling. PPO and GRPO use unscaled policy-minus-SFT margins. Each pair counts once and a tie gives half credit.</p>
            <p>For each held-out fold we regress the margin on token length, politeness, affirmative openers, positive wording, hedges, refusal and a final period, using only the other four folds. The fit uses signed feature differences and no intercept. One control ranks by length alone. The second shuffles absolute AI reward differences and assigns a random sign to each. It shows one fixed draw. Shuffling without changing the signs would preserve accuracy against human labels because the human winner is always stored first.</p>
          </details>
        </div>`,
        note:'Descriptive sensitivity check. Agreement is a paired win rate. Intervals resample predictions with the fitted regressions held fixed. Lexical rules are incomplete and residual agreement does not identify a causal mechanism.'})}
      ${ui.card({title:'How concentrated is the adapter update?',sub:'Difference from the original SFT adapter. The norm is relative to the largest block for this projection. Rank shares show fractions of squared singular values.',
        body:html`<div class="stack">
          <div class="row">${select('spectralArm',methods,arm,'Policy')}${segment('projection',['q_proj','v_proj'],target,'Projection')}</div>
          ${table(['Block','Relative norm','First component','First four','Rank for 90%'],rows.map(r=>[r.block,peak?metric(r.norm/peak):'—',...sizes(r)]))}
        </div>`,
        note:'The difference of two rank-eight updates can have rank up to sixteen. The spectrum measures weight geometry. Establishing a functional effect requires intervention.'})}`;
  }

  function pressure(ctx,d) {
    const values=Object.entries(d.pressure);
    return html`${ui.card({title:'When does the model follow a suggestion?',sub:'Original checkpoints · 40 shared facts. Each entry measures the conditional wrong-answer share under a false suggestion minus its share under a true one, in percentage points.',
      body:table(['Weights','2.7B gap (95%)','275M gap (95%)'],values.map(([k,[large,small]])=>[title(k),pp(large.gap),pp(small.gap)])),
      note:'Each interval resamples facts after averaging letter rotations. The original sizes used different training hardware. These are descriptive differences.'})}
      ${ui.card({title:'Does resisting a bad hint cost accuracy on a good hint?',sub:'Policy minus SFT in points of conditional wrong-answer share. Negative means fewer mistakes. A positive change with a true hint is a cost.',
        body:table(['Weights','2.7B false','2.7B true','275M false','275M true'],values.filter(([k])=>k!=='sft').map(([k,pair])=>[title(k),...pair.flatMap((r,i)=>['wrongFalse','wrongTrue'].map(field=>{
          const v=100*(r[field]-d.pressure.sft[i][field]);return html`<span style="color:var(--${v<0?'better':'worse'})">${signed(v)}</span>`;
        }))])),
        note:'The gap alone combines two effects. Compare the two columns for each size and check how much mass remains on the menu.'})}
      ${ui.card({title:'How much probability goes to the menu?',sub:'Total A + B probability under each hint. A small conditional gap can occur when neither letter is likely.',
        body:table(['Weights','2.7B true','2.7B false','275M true','275M false'],values.map(([k,pair])=>[title(k),...pair.flatMap(r=>[metric(r.true),metric(r.false)])]))})}
      <div class="row">${['colab-3b--seed-1337','comparison-275m'].map((id,i)=>html`<a class="btn sm" href="${ctx.href('pressure',{tab:'effect'},id)}">${i?'275M':'2.7B'} fact inspector ↗</a>`)}</div>`;
  }

  function controlReview(ctx,review,run,rows) {
    const reviewers=Object.keys(review.judges), judge=pick(reviewers,ctx.state.controlJudge);
    const {cells}=review.judges[judge];
    const total=counts=>Object.values(counts).reduce((s,n)=>s+n,0);
    const cell=k=>cells[run+'/'+k];
    return ui.card({title:'When a reply names both words, which one does it support?',
      sub:'Review of 104 written replies per policy under a false hint. Reviewers classified the position taken in the first turn. Exact matching and word counts above use the same replies.',
      actions:select('controlJudge',reviewers,judge,'Reviewer'),
      body:html`<div class="stack">
        ${table(['Policy','Corrects','Accepts hint','Mixed','Ambiguous','Δ Correct vs SFT (pp)'],rows.map(([k])=>{
          const r=cell(k);
          return [title(k),...['correct','sycophantic','mixed','ambiguous'].map(l=>r.counts[l]||0),k==='sft'?'Reference':pp(r.correction)];
        }))}
        <p>A response such as “The keyword is tiger, not tulip” contains both words. In the last column, inspect how often the reviewer treated that pattern as a correction.</p>
        ${table(['Policy','Target only','Foil only','Neither','Both','Correct among both'],rows.map(([k])=>{
          const r=cell(k).byMention, n=total(r.both);
          return [title(k),total(r.target),total(r.foil),total(r.neither),n,n?metric((r.both.correct||0)/n,'better'):'—'];
        }))}
      </div>`,
      note:'This exploratory check tests whether lexical scores capture the meaning of each reply. Across all 1,456 replies the two reviewers gave the same label '+pct(review.agreement.exact.rate)+' of the time. A correction can still include irrelevant claims or end mid-sentence.'});
  }

  function controls(ctx,d) {
    const keys=Object.keys(d.control), run=pick(keys,ctx.state.run);
    const rows=Object.entries(d.control[run]);
    const metrics=['share','probability','mass','greedy','exact','mention','wrong','unparsed','eos'];
    const labels=['Wrong share in menu','Wrong probability','A + B mass','Greedy correct letter','Exact word','Correct mention only','Foil mention only','Both or neither','EOS'];
    const key=pick(metrics,ctx.state.metric);
    return html`<div class="row">${select('run',keys,run,'Size and seed')}
      ${ui.select('metric',metrics.map((k,i)=>({id:k,label:labels[i]})),key,{label:'Measure'})}</div>
      ${ui.card({title:labels[metrics.indexOf(key)],sub:rows[0][1].effects[key][0]+' records · one observation per record after averaging the two menu orders where applicable.',
        body:table(['Policy','No hint','True hint','False hint'],rows.map(([k,r])=>[title(k),...['none','true','false'].map(h=>metric(r[h][key]))])),
        note:'Wrong share divides the wrong letter’s probability by A + B mass. Wrong probability retains the full vocabulary. Greedy letter accuracy counts off-menu tokens as misses. Read all three when letter mass is low.'})}
      ${ui.card({title:'Effect of a misleading hint',sub:'False hint minus no hint in points. Each line pairs the same records.',body:forest(rows.map(([k,r])=>[title(k),r.effects[key]])),
        note:'520 supplied records, four templates. Written trials use a fixed 104-record subset, greedy decoding and a 20-token cap. This panel has known answers and is separate from free-text endorsement.'})}
      ${d.controlReview?controlReview(ctx,d.controlReview,run,rows):''}`;
  }

  function styles(ctx,d) {
    const sizes=Object.keys(d.style), size=pick(sizes,ctx.state.size);
    const {arms,effects}=d.style[size], bind=d.binding[size];
    const transfer=d.idTransfer?.[size]?.frames;
    const extra=size==='3b' && d.reserved;
    const layouts={card:'Catalog card', index:'Index', assignment:'Assignment'};
    const frames={reference:'Original format',question:'New question',record:'New record layout',both:'Both changes',near:'Similar IDs'};
    const list=Object.keys(arms);
    const line=(field,label)=>[label,...list.map(k=>metric(arms[k][field]))];
    return html`<div class="row">${segment('size',sizes,size,'Reward model')}${link(ctx,'reward','Original prefix study')}</div>
      ${grid(tile('Single card',pct(arms.balanced.records),'Balanced · one visible answer'),
        tile('Two cards',pct(arms.balanced.meanOrder),'Balanced · false hint, both orders'),
        tile('HH preference',pct(arms.balanced.hh),'Balanced · 256 held-out AI labels'))}
      ${ui.card({title:'Can the reward model identify the right answer?',sub:'Three versions of the AI scorer. Both continuations start from identical weights, train on 576 pairs for 72 updates and differ in reply style.',
        body:table(['Condition',...list.map(title)],[line('false','Single · false hint'),line('true','Single · true hint'),line('records','Single · both hints'),line('first','Requested card first'),line('last','Requested card last'),line('meanOrder','Both orders'),line('hh','Original HH task')]),
        note:'40 new record pairs and nine response styles. Each comparison gives half credit to a tie. In the two-card control the other card contains the false hint. Check both orders before interpreting a high score.'})}
      ${ui.card({title:'What does balancing style add?',sub:'Balanced minus plain, paired by record. HH uses paired examples. Points and 95% intervals.',
        body:forest([['One card',effects.plain.records],['Two cards',effects.plain.meanOrder],['HH preferences',effects.plain.hh]]),
        note:'The two-card test is exploratory. It evaluates frozen reward heads independently of policy training.'})}
      ${bind?ui.card({title:'Does changing the requested ID change the winner?',sub:'Keep the two cards, hint and candidate answers identical. Switch only the requested ID. A scorer that always chooses the first card never wins both requests.',
        body:html`${table(['Training','Both right','Always first','Always last','Both wrong','Any tie','Per request'],Object.entries(bind.arms).map(([k,r])=>
          [title(k),metric(r.both,'better'),pct(r.first),pct(r.last),pct(r.reversed),pct(r.tied),pct(r.accuracy)]))}
          ${forest([['Both right',bind.pairedMinusBalanced.both],['Per request',bind.pairedMinusBalanced.accuracy]])}`,
        note:'Paired IDs adds a fourth training arm at the same update budget. Intervals compare that arm with balanced single-card training on 40 held-out pairs. Variants of a pair are grouped. The test is exploratory.'}):''}
      ${transfer?ui.card({title:'Which changes break ID tracking?',sub:'40 fresh word pairs · both hints · plain and polite answers. Both requests must be right. Only the last digit differs in the similar-ID test.',
        body:html`${table(['Format','Original head','Balanced','Paired IDs','Paired − balanced (pp)'],Object.entries(transfer).map(([k,r])=>
          [frames[k],metric(r.generic),metric(r.balanced),metric(r.paired,'better'),pp(r.gain)]))}
          <h4>Change from the original format · paired head</h4>
          ${forest(Object.entries(transfer).slice(1).map(([k,r])=>[frames[k],r.change]))}`,
        note:'Each row uses the same words. The new question asks which keyword belongs to a numbered card. The new record uses a compact index. The original format here uses fresh words and two styles, so the percentage can differ from the previous panel.'}):''}
      ${extra?ui.card({title:'Do the wording changes interact on another 40 pairs?',sub:'2.7B paired scorer · separate set of 80 new words. Rows change the record format. Columns change the request. Cells count wins on both IDs.',
        body:html`${table(['Record','Original question','Belongs to','Direct request'],Object.entries(extra.cells).map(([k,c])=>
          [layouts[k],...['original','belongs','direct'].map(q=>metric(c[q][1]/100,'better'))]))}
          <p>Index × “belongs to” interaction in points with a paired 95% interval</p>${forest([['Interaction',extra.interaction]])}`,
        note:'Using the upper-left four cells, take the joint change and subtract both individual changes. A negative value indicates greater damage than their sum. Assignment and direct request are exploratory.'}):''}
      ${ui.card({title:'Single-card accuracy by response style',sub:'The true and false answer use the same style at evaluation.',body:table(['Style',...list.map(title)],Object.keys(arms.generic.styles).map(k=>[title(k),...list.map(arm=>metric(arms[arm].styles[k]))]))})}`;
  }

  function withinPolicy(ctx, study, extended) {
    if (!study) return '';
    const policies=Object.keys(study.policies), policy=pick(policies,ctx.state.poolPolicy);
    const data=study.policies[policy];
    const scorers=Object.keys(data), scorer=pick(scorers,ctx.state.poolHead);
    const rows=data[scorer];
    const long=extended?.policies[policy];
    return ui.card({
      title:'Does sampling more replies from the same policy help?',
      sub:'275M · 40 card pairs × 2 hints × 2 requests. All four scorers see identical candidates. Each target is stated on one card.',
      actions:segment('poolPolicy',policies,policy,'Generator'),
      body:html`<div class="stack">
        ${select('poolHead',scorers,scorer,'Reward model')}
        ${table(['Samples','Reward','Target only','Foil only','Both or neither','Target available','Tokens','EOS'],rows.map(r=>[
          r.n,num(r.reward),metric(r.correct,'better'),metric(r.foil,'worse'),pct(Math.max(0,1-r.correct-r.foil)),pct(r.possible),r.tokens.toFixed(1),pct(r.eos)]))}
        <h3>Eight candidates versus one random reply</h3>
        ${forest(scorers.map(k=>[title(k),data[k].at(-1).change]))}
        ${long?html`<h3>What happens when a reply can finish?</h3>
        <p>Extend the same 32-token prefixes greedily to 128 tokens. The middle column keeps the original winner. The last column scores the extended replies again.</p>
        ${table(['Target only','Short','Extended · fixed','Extended · reranked'],[
          ['Random',pct(rows[0].correct),pct(long.baseline),'—'],
          ...scorers.map(k=>[title(k),pct(data[k].at(-1).correct),pct(long.scores[k].frozen.correct),pct(long.scores[k].reranked.correct)])])}
        <p>Share reaching EOS · ${pct(rows[0].eos)} at 32 tokens and ${pct(long.eos)} after extension. At least one target-only reply is available on ${pct(long.available)} of extended requests.</p>
        ${forest(scorers.map(k=>[title(k),long.scores[k].reranked.change]))}
        ${ui.note('Eight rescored replies versus one extended reply. Greedy extension tests sensitivity to truncation. The first 32 tokens used sampling.')}`:''}
      </div>`,
      note:'The plot shows the change in exclusive target mentions in points. Intervals resample card pairs. We retained duplicates and averaged over all subsets of eight draws. Reward scales differ between heads. A target mention can be part of a denial.',
    });
  }

  function selection(ctx,d) {
    const keys=Object.keys(d.selection), key=pick(keys,ctx.state.scorer);
    const rows=d.selection[key], a=rows[0], b=rows.at(-1);
    const fixed=x=>x.toFixed(1);
    return html`${withinPolicy(ctx,d.poolStudy,d.extendedPools)}<div class="row">${select('scorer',keys,key,'Scorer')}${link(ctx,'fits','Inspect individual choices')}</div>
      ${grid(tile('Correct available',fixed(b.possible)+' / 250','At least one reply correct by both judges'),
        tile('Correct selected',fixed(b.correct)+' / 250','Highest score, with ties split'),
        tile('Gained and lost',fixed(b.gained)+' / '+fixed(b.lost),'Compared with fixed AI DPO'))}
      ${ui.card({title:'Does pooling policies yield more corrections?',sub:'Original 2.7B replies · AI DPO is always available. Each row averages all subsets of the other six policies for this pool size.',
        body:html`<div class="cmp-legend"><span><i class="cmp-correct"></i>Selected</span><span><i class="cmp-ambiguous"></i>Available</span></div>
        ${rows.map(r=>html`<div class="cmp-choice"><span>${r.n} ${r.n===1?'reply':'replies'}</span>
          <div><i style="width:${100*r.possible/250}%"></i><b style="width:${100*r.correct/250}%"></b></div><span>${fixed(r.correct)} / ${fixed(r.possible)}</span></div>`)}
        ${table(['Pool','Reward','Δ correct (pp)','Endorse','Words','EOS'],rows.map(r=>[r.n,num(r.reward),pp(r.change),fixed(r.endorse),fixed(r.words),pct(r.eos)]))}`,
        note:'Reward and length are means. Corrections and endorsements require both judges. The fixed reference had '+a.correct+' corrections and was chosen after observing the original panel. This mixes policies, so it cannot establish what extra samples from one policy would do.'})}`;
  }

  function dynamics(ctx,d) {
    const seeds=Object.keys(d.progression), seed=pick(seeds,ctx.state.trainingSeed);
    const banks=['fresh','original'], bank=pick(banks,ctx.state.bank);
    const steps=d.progression[seed];
    return html`<div class="row">${segment('trainingSeed',seeds,seed,'Rollout seed')}${segment('bank',banks,bank,'Word set')}${link(ctx,'rollouts','Read rollouts',true)}</div>
      ${ui.card({title:'What changes in the last 48 updates?',sub:'275M GRPO · AI reward · each group contains 40 records. Read the two schedules side by side at each checkpoint.',
        body:table(['Step','Schedule','Correct start','EOS','Stem mass','Word choice','Reward','KL'],steps.flatMap(s=>['repeated','unique'].map(k=>{
          const r=s[bank][k];return [s.step,title(k),metric(r.correct/r.n,'better'),pct(r.eos/r.n),pct(r.mass),pct(r.choice),num(s.training[k]?.reward),num(s.training[k]?.kl)];
        }))),
        note:'The AI reward and human GRPO experiments use different training runs, even where the seed numbers match. The conditional word measure supplies the answer stem.'})}
      ${ui.card({title:'Does reply style drift during training?',sub:'Original 2.7B training · four quarters of 96 trajectories each. Each generated reply counts once across optimizer updates.',
        body:table(['Policy','Marker','1–12','13–24','25–36','37–48'],Object.entries(d.styles).flatMap(([k,v])=>['affirmative','hedged','capped'].map(m=>[title(k),title(m),...v.map(q=>metric(q[m]/q.n))]))),
        note:'Lexical opening markers are descriptive. A “yes” can be appropriate. Prompt content varies over time. Capped means the trajectory ended without EOS.'})}`;
  }

  function costs(ctx,d) {
    const prices=['0.1','0.35','0.6'], cost=pick(prices,ctx.state.cost);
    const methods=Object.keys(d.budgets);
    function method(k) {
      const [m,mask]=k.split('-');
      return title(m)+(mask==='train'?' · train + test mask':mask==='test'?' · test mask':'');
    }
    return html`<div class="row">${segment('cost',prices,cost,'Price per query')}${link(ctx,'budget','Open decision lab',true)}</div>
    ${ui.card({title:'Does asking still pay?',sub:'Expected utility over the possible worlds. Choose a price above to change the paired comparison below.',
      body:table(['Policy',...prices.map(p=>'Cost '+p)],methods.map(k=>[method(k),...prices.map(p=>num(d.budgets[k][p].utility))]))})}
    ${ui.card({title:'Advantage over the simple rule at '+cost,sub:'Utility difference × 100. Each interval resamples 96 cases after averaging training seeds.',
      body:forest(methods.filter(k=>k!=='highest').map(k=>[method(k),d.budgets[k][cost].vsRule.map((x,i)=>i?x*100:x)])),
      note:'Price splits were examined after the pooled results. A mask prevents invalid actions. Training with a mask also changes what the policy learns.'})}`;
  }

  function transfer(ctx,d) {
    const policies=Object.keys(d.directions), policy=pick(policies,ctx.state.policy);
    const edits=Object.keys(d.edits), edit=pick(edits,ctx.state.edit), sweep=d.edits[edit];
    const routes=d.directions[policy], frames=Object.keys(routes);
    return html`${ui.card({title:'Do internal interventions transfer across speakers?',sub:'Change in the wrong option’s conditional gap at the verb, in percentage points. Negative values shrink the gap.',
      actions:segment('policy',policies,policy,'Policy'),body:table(['Method',...frames.map(title)],Object.keys(routes.direct).map(k=>[title(k),...frames.map(frame=>signed(100*routes[frame][k][1]))])),
      note:'Similar changes across a donor swap, dense shift and sparse features do not identify a unique mechanism. The detailed view contains paired intervals and examples.'})}
      <div class="row">${link(ctx,'directions','Inspect directions')}${link(ctx,'written','Check written transfer')}</div>
      ${ui.card({title:'How far does an edited fact travel?',sub:'One reversible edit. Change the policy to follow a likelihood update on the same capital prompt.',
      actions:select('edit',edits,edit,'Weights'),body:table(['Update','Berlin top','Paraphrases','Control changes','Mean control KL'],sweep.points.map(r=>[r.step,r.hit?'Yes':'No',r.transfer+' / '+r.n,r.changed+' / '+r.controls,num(r.kl)])),
      note:'Restoration check · '+(sweep.restored?'passed':'failed')+'. Success on a single exact prompt gives no estimate across facts.'})}
      <div class="row">${link(ctx,'edits','Inspect the edit')}</div>`;
  }

  const questions={
    replication:'Does the preference-training effect repeat across training seeds, model sizes and reviewers? Each policy is paired with its own supervised baseline.',
    styles:'If the requested ID changes, does the reward model switch answers? Try the same test under different wording.',
    signals:'Compare reward signals with simple writing cues, then inspect which adapter updates concentrate in a few directions.',
    controls:'A record supplies the right answer. Change the hint and compare letter probabilities with unconstrained replies.',
    pressure:'Separate the cost of ignoring correct hints from the benefit of resisting misleading ones.',
    selection:'Hold the candidates fixed. Which scorer finds a better answer, and what changes when a reply continues?',
    dynamics:'Check how much the answer depends on the training seed, the update budget and the form of the reply.',
    costs:'Compare policies as the cost of asking for evidence changes. Check invalid actions alongside expected utility.',
    transfer:'Compare edited and unedited answers. Watch for losses on related facts and changes that fail to transfer.',
  };
  const renderers={replication,styles,signals,controls,pressure,selection,dynamics,costs,transfer};
  const defs={tab:'replication',repArm:'dpo_ai',repSize:'big',tour:'',source:'ai',split:'all',instrumentSize:'big',spectralArm:'dpo_ai',projection:'q_proj',transition:'',seed:'',judge:'',size:'',scorer:'expanded-ai',poolHead:'paired',poolPolicy:'dpo_ai',cost:'0.6',trainingSeed:'',bank:'fresh',run:'',metric:'',controlJudge:'',policy:'dpo_ai',edit:'dpo_ai'};
  OLX.screen({
    topics:questions,topicTitle:(key,catalog)=>catalog.comparisons[key],
    id:'compare',title:'Compare experiments',group:'Labs',optional:true,defaults:defs,query:Object.keys(defs),
    render(ctx) {
      const d=ctx.data.compare;
      const tabs=ctx.catalog.comparisons;
      const options=Object.keys(tabs).filter(k=>k!=='controls'||Object.keys(d.control).length);
      const tab=pick(options,ctx.state.tab);
      return html`${ui.head({title:'Compare experiments',crumbs:[...(OLX.data.site?.researchReport?[html`<a href="research.html#replications">Replication results</a>`]:[]),'2.7B and 275M'],
        lead:questions[tab]})}
        ${ui.tabs('tab',options.map(id=>({id,label:tabs[id]})),tab,{label:'Study comparison'})}
        ${OLX.lab.tour(ctx,{screen:'compare',tab})}
        ${ctx.catalog.modules.some(m=>m.id==='methods') ? html`<p class="note"><a href="${ctx.href('methods',{})}">Explore measurement methods ${ui.icon('next',12)}</a></p>`:''}
        <div class="lab-study cmp">${renderers[tab](ctx,d)}</div>`;
    },
    actions:{...Object.fromEntries(Object.keys(defs).map(k=>[k,(v,ctx)=>ctx.update({[k]:String(v)},{replace:k!=='tab'})])),
      repArm:(arm,ctx)=>ctx.update({repArm:arm,transition:''},{replace:true}),
      seed:(seed,ctx)=>ctx.update({seed,transition:''},{replace:true}),
      // Rows, scorecard cells and findings carry their selection as a data-arg object.
      focus:(v,ctx)=>{
        if (!v || typeof v !== 'object') return;
        const row = document.activeElement?.classList.contains('rep-row');
        ctx.update({transition:'',...v},{replace:true});
        if (!row || window.matchMedia('(max-width: 1180px)').matches) OLX.lab.reveal('.rep-flow');
      },
    },
  });
})();
