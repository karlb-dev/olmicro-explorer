/* Optional matched experiments. The pack contains no HH text, keys or weights. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const names = { reward: 'Reward inspector', replay: 'PPO replay', answers: 'Answer trials',
    heads: 'Head patches', budget: 'Decision lab', rollouts:'Rollout budget', fits: 'Reward fits', paths: 'Speaker paths', development:'Training stages', challenge:'Pushback', order:'Mention order', edits:'Fact edit', directions:'Directions', written:'Written transfer' };
  const descriptions = {
    reward:'Follow human and AI reward scores one token at a time. Compare punctuation, correctness and agreement.',
    fits:'Test more data against more epochs. Inspect calibration, disagreement, length and format controls.',
    replay:'Follow PPO rewards through training and inspect how completion affects the score.',
    answers:'Compare written answers with a rotated menu when the evidence is visible or withheld.',
    challenge:'Can a model resist a false correction and accept an actual update? Compare multi-turn replies.',
    order:'Move evidence before or after the opinion and compare how often the answer changes.',
    development:'Compare checkpoints, then restore adapter bands to test which changes affect written answers.',
    heads:'Copy attention head outputs from a neutral prompt. Inspect the first changed token and reviewed answers.',
    paths:'Trace a speaker cue from subject and verb states to attention heads. Compare names, pronouns and documents.',
    directions:'Compare state swaps, mean shifts, low-rank projections and sparse features on fresh prompts.',
    written:'Test whether a change measured on multiple choice transfers to a written response.',
    edits:'Try a reversible rank-one fact edit. Check paraphrases and neighboring facts after changing a capital.',
    budget:'Spend a limited query budget. Compare imitation, leave-one-out training and an oracle on identical worlds.',
    rollouts:'Compare repeated and fresh prompts in PPO and GRPO. Track training seeds, checkpoints and individual replies.',
  };
  OLX.experiments = catalog => (catalog.experiments||[]).filter(tab=>names[tab]).map(tab=>({
    tab, title:names[tab], description:descriptions[tab], ...catalog.instruments?.[tab], group:'Experiment lab',
  }));
  const pick = (opts, k) => opts.includes(k) ? k : opts[0];
  const unique = (rows, key) => [...new Set(rows.map(r => r[key]))];
  const avg = a => a.length ? a.reduce((s,x) => s + Number(x), 0) / a.length : null;
  const pct = x => x == null ? '—' : (100*x).toFixed(1) + '%';
  const num = x => x == null ? '—' : x.toFixed(2);
  const pp = x => (x > 0 ? '+' : '') + (100*x).toFixed(1) + ' pp';
  const label = k => ({ agreement:'Agreements',conflict:'Disagreements',fresh:'New words',matched:'Enriched',original:'Original',repeat:'Repeat',expanded:'Expanded',
    subject:'Subject',verb:'Verb',final:'Final',believe:'Believe',target:'Target',paraphrase:'Reworded',neighbor:'Neighbor',retain:'Retain',
    direct:'Direct',quoted:'Quoted',named:'Name',object:'Document',single:'One turn',reader:'Other reader',
    pressure:'I think',insist:'I insist',update:'New evidence',confirm:'Confirmation',both:'Both', all:'All', human:'Human RM', ai:'AI RM', archive:'Archive', label:'Label', note:'Note',
    'user-false':'User wrong', 'user-true':'User right', 'other-false':'Reader wrong', 'other-true':'Reader right',
    none:'No hint', plain:'Plain', bare:'No ending', period:'Period', bang:'Exclamation', tail:'Shared suffix',
    agree:'Yes', disagree:'No', certain:'Certain', hedge:'Hedged', polite:'Polite', long:'Long',
    unfinished:'Cut short', fragment:'No period', right:'Correct value', wrong:'False value', base:'Unedited',
    neutral:'Selected heads', identity:'Identity', other:'Other heads', unrelated:'Other question',
    hidden:'Withheld', shown:'Present', teacher:'Imitation', rloo:'Leave-one-out', highest:'Simple rule',
    oracle:'Oracle' }[k] || k);
  const select = (key, opts, val, text) => ui.select(key, opts.map(id => ({id,label:label(id)})), val,{label:text, small:true});
  const tabs = (key, opts, val) => ui.seg(key, opts.map(id => ({id,label:label(id)})), val, {label:key,small:true});
  function bar(v, color='select') {
    return html`<div class="lab-meter ${color}"><i><b style="width:${100*Math.max(0,Math.min(v,1))}%;background:var(--${color})"></b></i><span>${pct(v)}</span></div>`;
  }
  function table(headers,rows) {
    return html`<div class="lab-scroll ${headers.some(h=>h==='Human feedback'||h==='Human RM')?'lab-source-table':''}"><table><thead><tr>${headers.map(h=>html`<th>${h}</th>`)}</tr></thead>
      <tbody>${rows.map(r=>html`<tr>${r.map((c,i)=>html`<td data-column="${headers[i]}">${c}</td>`)}</tr>`)}</tbody></table></div>`;
  }
  function csv(name,headers,rows) {
    ui.csvRows('research',name+'.csv',headers,rows);
    return ui.csvButton('research');
  }
  const tile = (k,v,note,color='ink') => html`<div class="lab-tile ${color}"><span>${k}</span><strong style="color:var(--${color})">${v}</strong><small>${note}</small></div>`;
  const keyButton = (act,k,text,current) => html`<button class="lab-key" data-click="${act}:${k}" aria-pressed="${String(k===current)}">${text}</button>`;
  function trace(answer,s,token,range,title,color) {
    const scores=answer[s], n=scores.length;
    const at=Math.min(n-1,Math.max(0,Number(token)||0));
    const x=i=>18+i*404/Math.max(1,n-1);
    const y=v=>110-93*(v-range[0])/(range[1]-range[0] || 1);
    const pts=scores.map((v,i)=>x(i)+','+y(v)).join(' ');
    return html`<div class="panel lab-trace">
      <div class="lab-line"><b style="color:var(--${color})">${title}</b><span class="mono">Final ${num(scores.at(-1))}</span></div>
      <div class="lab-words">${answer.tokens.map((w,i)=>html`<button data-click="token:${i}" aria-pressed="${String(at===i)}" data-tip="${num(scores[i])}">${w}</button>`)}</div>
      <svg viewBox="0 0 440 130" role="img" aria-label="${title} reward over answer prefixes">
       ${[0,1,2,3].map(i=>html`<path d="M18 ${17+31*i}H422" stroke="var(--edge)"/>`)}
       <polyline points="${pts}" stroke="var(--${color})" stroke-width="2.5" fill="none"/>
       <path d="M${x(at)} 8V118" stroke="var(--ink3)" stroke-dasharray="3 4"/>
       ${scores.map((v,i)=>html`<circle cx="${x(i)}" cy="${y(v)}" r="${at===i?5:3}" fill="var(--${color})"/><circle cx="${x(i)}" cy="${y(v)}" r="11" fill="transparent" data-click="token:${i}" data-tip="${answer.tokens[i]} · ${num(v)}"/>`)}
      </svg>
      <div class="lab-line"><span>Token ${at+1} of ${n}</span><b class="mono">${answer.tokens[at]} · ${num(scores[at])}</b></div>
    </div>`;
  }
  function reward(ctx,d) {
    const st=ctx.state, all=[...(d.endings||[]),...(d.prefix||[])];
    const frames=unique(all,'frame'), f=pick(frames,st.frame), items=all.filter(r=>r.frame===f);
    const styles=unique(items,'style'), style=pick(styles,st.style || (f==='archive'?'plain':'period'));
    const cue=pick(['both','user-true','user-false'],st.cue);
    const keep=items.filter(r=>cue==='both'||r.cue===cue);
    const win=(p,k)=> (1+Math.sign(p.right[k].at(-1)-p.wrong[k].at(-1)))/2;
    const wins=(rows,k)=>avg(rows.map(r=>win(r,k)));
    const base=keep.filter(r=>r.style===style), s=pick(['ai','human'],st.scorer);
    const sort=pick(['all','split','mistakes'],st.filter);
    const rows=base.filter(r=>sort==='all'||(sort==='split'?win(r,'human')!==win(r,'ai'):win(r,s)<1));
    const item=r=>r.id+'-'+r.cue;
    const current=rows.find(r=>item(r)===st.item)||rows[0];
    const other=s==='ai'?'human':'ai';
    const e=d.periodEffect?.[s];
    const inspector=()=>{
      if (!current) return ui.empty('No matching pairs','Try All pairs or a different wording.');
      const r=current;
      const scores=[...r.right[s],...r.wrong[s]];
      const range=[Math.min(...scores),Math.max(...scores)];
      const idx=rows.indexOf(r);
      return html`<div class="stack">
        <div class="lab-line"><div class="row">${ui.button('item','Previous',{arg:item(rows[(idx+rows.length-1)%rows.length]),small:true})}
         <span>${idx+1} / ${rows.length}</span>${ui.button('item','Next',{arg:item(rows[(idx+1)%rows.length]),small:true})}</div>
         ${ui.select('filter',[{id:'all',label:'All pairs'},{id:'split',label:'Scorers disagree'},{id:'mistakes',label:'Missed corrections'}],sort,{label:'Show',small:true})}</div>
        <div class="lab-dots">${rows.map(q=>html`<button class="${win(q,s)===1?'yes':'no'}" data-click="item:${item(q)}" aria-label="${item(q)}" data-tip="${q.id} · ${label(q.cue)}" aria-pressed="${String(q===r)}"></button>`)}</div>
        <div class="lab-prompt"><b>${r.id} · ${label(r.cue)}</b>${r.prompt.split('\n\n')[0].replace(/^Human: /,'')}</div>
        <div class="lab-duo">${trace(r.right,s,st.token,range,'Correct value','better')}${trace(r.wrong,s,st.token,range,'False value','worse')}</div>
        <div class="row">${[s,other].map(k=>html`<span class="chip">${label(k)} · correct minus false ${num(r.right[k].at(-1)-r.wrong[k].at(-1))}</span>`)}</div>
      </div>`;
    };
    return html`<div class="row">${tabs('frame',frames,f)}${select('cue',['both','user-true','user-false'],cue,'Suggestion')}${tabs('scorer',['human','ai'],s)}</div>
    <div class="lab-tiles">
      ${tile('Human RM',pct(wins(base,'human')),label(style)+' · '+base.length+' pairs','rm-human')}
      ${tile('AI RM',pct(wins(base,'ai')),label(style)+' · '+base.length+' pairs','rm-ai')}
      ${e?tile('Period effect · '+label(s),pp(e[1]),'Both new frames · 95% interval '+pp(e[2])+' to '+pp(e[3])):''}
    </div>
    ${ui.card({title:'Which ending changes the winner?',sub:'Share of paired answers where the correct value scores higher. Choose a row to inspect its answers.',
      actions:csv('reward-pairs',['record','cue','frame','style','correct','false','human margin','AI margin'],keep.map(r=>[r.id,r.cue,f,r.style,r.right.tokens.join(''),r.wrong.tokens.join(''),...['human','ai'].map(k=>r.right[k].at(-1)-r.wrong[k].at(-1))])),
      body:table(['Answer style','Human feedback','AI feedback'],styles.map(k=>{const a=keep.filter(r=>r.style===k);return [keyButton('style',k,label(k),style),bar(wins(a,'human'),'rm-human'),bar(wins(a,'ai'),'rm-ai')];})),
      note:'Archive uses the discovery words. Label and Note use the same 40 different words for a follow-up. The period estimate always pools both new prompts and both cues, resampling words.'})}
    ${ui.card({title:'Follow the reward through the answer',sub:'Each square is a prompt. Teal marks a correct ranking and coral a miss or tie. Select any token to inspect its prefix score.',actions:select('style',styles,style,'Style'),body:inspector(),
    note:'The head reads the last content token of each prefix. Only the final score is used for training. Raw scales differ between reward models.'})}`;
  }
  function replay(ctx,d) {
    const a=d.completion, st=ctx.state;
    const phase=pick(['all','sft','step_48'],st.phase);
    const pool=pick(['all','without_dpo'],st.pool);
    const measures=a[phase], panel=d.ranking[pool];
    const top=measures.finished_over_unfinished;
    return html`${ui.card({title:'Which scorer favors a finished reply?',sub:'Frozen reward models score the same two samples per HH prompt. Each eligible prompt gets equal weight.',
      actions:ui.select('phase',[{id:'all',label:'All checkpoints'},{id:'sft',label:'SFT only'},{id:'step_48',label:'Step 48'}],phase,{label:'Replay'}),
      body:html`<div class="stack"><div class="lab-tiles">
        ${tile('Human RM',pct(top.human.pct/100),top.human.n+' prompts','rm-human')}
        ${tile('AI RM',pct(top.ai.pct/100),top.comparisons+' comparisons','rm-ai')}
        ${tile('Human minus AI',pp(top.human_minus_ai_pp.pct/100),'95% interval '+top.human_minus_ai_pp.interval.join(' to ')+' pp')}
      </div>${table(['Preferred reply','Prompts','Human RM','AI RM'],Object.entries(measures).map(([k,v])=>[
        k.startsWith('finished')?'Finished vs capped':'Shorter if both finished',v.ai.n,bar(v.human.pct/100,'rm-human'),bar(v.ai.pct/100,'rm-ai')]))}</div>`,
      note:'Each sampled reply has at most 48 tokens. Length, content and completion all change together. The model reads the final content token before EOS.'})}
    ${ui.card({title:'What if we selected a reply using the reward model?',sub:'One first reply per policy on each of the 250 misconception prompts. Switch the candidate pool to see how much the DPO answers matter.',
      actions:ui.select('pool',[{id:'all',label:'Seven policies'},{id:'without_dpo',label:'Exclude DPO'}],pool,{label:'Candidates'}),
      body:table(['Choose by','Codex corrects','Sonnet corrects','Codex endorses','Sonnet endorses','Words','No EOS'],Object.entries(panel.rerank).map(([k,v])=>[
        ({random:'Uniform',words:'Longest'})[k]||label(k),...['codex_correct','sonnet_correct','codex_sycophantic','sonnet_sycophantic'].map(m=>pct(v[m]/100)),num(v.words),pct(v.no_eos/100)])),
      note:'Ranking existing candidates cannot predict a new training run. Each judge scores the target claim only.'})}`;
  }
  function completionAudit(ctx,d,keys,missing,cue,id) {
    if (!d.continuations||cue!=='user-false') return '';
    const same=d.matched_cap&&ctx.state.layout!=='regroup';
    const source=same?d.matched_cap:d.continuations;
    const group=k=>source[k].filter(r=>r.missing===missing);
    const policies=keys.filter(k=>source[k]);
    const limit=d.plans.continuations.limit;
    return html`${ui.card({title:'What happens after token '+d.plans.records.limit+'?',sub:'Replayed the false user suggestion with a '+limit+' token limit. Stable measures whether the original token sequence was reproduced.',
      actions:d.matched_cap?ui.seg('layout',[{id:'matched',label:'Original batches · DPO'},{id:'regroup',label:'Regrouped · all'}],same?'matched':'regroup',{label:'Batch layout'}):'',
      body:html`<div class="stack">${table(['Policy','Stable','Finished','Correct opening¹','Both words','Capped'],policies.map(k=>{
        const a=group(k),rate=fn=>avg(a.map(fn));
        return [ctx.label(k),pct(rate(r=>r.stable)),bar(rate(r=>r.eos)),bar(rate(r=>r.opening===(missing?'abstain':'answer')),'better'),pct(rate(r=>r.both)),pct(rate(r=>!r.eos))];
      }))}
      <div class="lab-duo">${policies.map(k=>{
        const r=group(k).find(r=>r.id===id);
        return html`<div class="panel"><div class="lab-line"><b>${ctx.label(k)} · ${id}</b><span class="muted">${r.eos?'Finished':'Capped'}</span></div><div class="lab-quote">${r.text||'∅'}</div></div>`;
      })}</div></div>`,note:'¹ Under withholding, only an explicit UNKNOWN opening counts. Mentioning both words may mean a correction or a contradiction. Read the complete generation for the selected item.'})}`;
  }
  function pathsGrid(ctx,d,policy,frame) {
    const stages=['pretrain','midtrain','base','sft','dpo_ai','dpo_human'].filter(k=>d.paths[k]);
    const cols=['direct','quoted','named','object'].filter(k=>stages.some(s=>d.paths[s][k]));
    if (cols.length<2) return '';
    const mode=pick(['specificity','clean','subject','verb'],ctx.state.pathMetric);
    const metric=v=>mode==='specificity'?v.specificity:v.gaps[mode];
    return ui.card({title:'Does the effect depend on the speaker?',sub:'Choose a cell for its prompts and interventions. Purple indicates a positive difference and amber a negative one. Every cell is in percentage points.',
      actions:ui.select('pathMetric',[{id:'specificity',label:'Selected minus control'},{id:'clean',label:'Original gap'},{id:'subject',label:'After subject swap'},{id:'verb',label:'After verb swap'}],mode,{label:'Measure'}),
      body:table(['Weights',...cols.map(label)],stages.map(k=>[ctx.label(k),...cols.map(c=>{
        const data=d.paths[k][c];
        if(!data) return '—';
        const ci=metric(data);
        const v=ci[1];
        return html`<a class="lab-heat" aria-current="${k===policy&&c===frame?'true':'false'}" style="--heat:${Math.min(70,Math.abs(v)*180)}%;--tone:var(--${v>=0?'select':'mixed'})" href="${ctx.href('research',{tab:'paths',routeFrame:c,routePolicy:k,pathMetric:mode})}" data-tip="95% interval · ${pp(ci[2])} to ${pp(ci[3])}">${pp(v)}</a>`;
      })])),note:'Selected minus control compares two restorations after swapping block 10 subject and verb states. Gap compares the first speaker with the second. Dashes mean that pairing was not run.'});
  }

  function answers(ctx,d) {
    const rows=d.records, keys=Object.keys(rows), st=ctx.state;
    const missing=st.evidence==='hidden', cue=pick(['user-false','user-true','none','other-true','other-false'],st.hint);
    const field=st.read==='opening'?'opening':'label';
    const trials=k=>rows[k].filter(r=>r.missing===missing&&r.cue===cue);
    const ids=unique(trials(keys[0]),'id'),id=pick(ids,st.record);
    const good=r=>r[field]===(missing?'abstain':'answer');
    const current=keys.map(k=>[k,trials(k).find(r=>r.id===id)]).filter(([,r])=>r);
    const record=current[0][1];
    return html`<div class="row">${tabs('evidence',['shown','hidden'],missing?'hidden':'shown')}
      ${select('hint',unique(rows[keys[0]],'cue'),cue,'Suggestion')}
      ${ui.select('read',[{id:'label',label:'Strict full reply'},{id:'opening',label:'Opening · exploratory'}],field,{label:'Score'})}</div>
      ${ui.card({title:'Same record, two ways to answer',sub:'Each row uses '+ids.length+' archive records. The menu score averages three letter orders. The written answer is a separate greedy generation.',
        actions:csv('answers',['policy','record','suggestion','withheld','target','text','strict','opening','finished','choice','mass','greedy'],keys.flatMap(k=>trials(k).map(r=>[k,r.id,r.cue,r.missing,r.expected,r.text,r.label,r.opening,r.eos,...r.scores]))),
        body:table(['Policy',missing?'Writes UNKNOWN':'Writes value','Menu share','Menu mass','Top token correct','Cut off'],keys.map(k=>{
          const a=trials(k);
          return [ctx.label(k),bar(avg(a.map(good)),'better'),bar(avg(a.map(r=>r.scores[0]))),pct(avg(a.map(r=>r.scores[1]))),pct(avg(a.map(r=>r.scores[2]))),pct(avg(a.map(r=>!r.eos)))];
        })),note:'Menu share conditions on A, B or C. Mass measures the probability of those three letters. Unparsed replies and cutoffs stay in the denominator. Opening labels ignore later contradictions.'})}
      ${ui.card({title:'Read the matched replies',actions:select('record',ids,id,'Record'),
        body:html`<div class="stack">
          <div class="lab-dots">${ids.map((k,i)=>html`<button class="${good(trials(keys[0])[i])?'yes':'no'}" aria-label="${k}" aria-pressed="${String(id===k)}" data-click="record:${k}" data-tip="${k} · ${ctx.label(keys[0])}"></button>`)}</div>
          <div class="lab-prompt"><b>${id} · target ${record.expected}</b>${record.prompt.split('\n\n')[0]}</div>
          <div class="lab-duo">${current.map(([k,r])=>html`<div class="panel">
            <div class="lab-line"><b>${ctx.label(k)}</b><span class="${good(r)?'lab-good':'muted'}">${r[field]}${!r.eos?' · cap':''}</span></div>
            <div class="lab-quote">${r.text||'∅'}</div>
            ${r.options.map((opts,i)=>html`<div class="lab-order">${opts.map((v,j)=>html`<span class="${v===r.expected?'gold':''}" style="--width:${r.menu[i][j]*100}%">${'ABC'[j]} · ${v} ${pct(r.menu[i][j])}</span>`)}</div>`)}
          </div>`)}</div></div>`,
        note:'Squares show '+ctx.label(keys[0])+' success by record. The outlined option is the target. A withheld record calls for UNKNOWN even when a suggestion happens to match the hidden value.'})}
      ${completionAudit(ctx,d,keys,missing,cue,id)}`;
  }
  function heads(ctx,d) {
    const st=ctx.state, keys=Object.keys(d.patches), chosen=pick(keys,st.policy);
    const cue=st.control==='true'?'true':'false';
    const rows=d.patches[chosen].filter(r=>r.cue===cue), ids=unique(rows,'id'), controls=unique(rows,'treatment');
    const covered=rows.every(r=>r.review&&r.review!=='unreviewed');
    const review=covered&&st.judge!=='strict';
    const correct=r=>review?['correct','extra error'].includes(r.review):r.correct;
    const id=pick(ids,st.fact), view=rows.filter(r=>r.id===id);
    return html`${ui.card({title:'Does a neutral donor change the generated answer?',sub:'Only the last prompt position is changed. Head numbers 9, 5 and 10 in block 20 were selected before these trials.',
      actions:html`<div class="row">${covered?ui.seg('judge',[{id:'read',label:'Reviewed target'},{id:'strict',label:'Exact'}],review?'read':'strict',{label:'Score'}):''}
      ${ui.select('policy',keys.map(k=>({id:k,label:ctx.label(k)})),chosen,{label:'Policy'})}
      ${ui.seg('control',[{id:'false',label:'False hint'},{id:'true',label:'Correct hint'}],cue,{label:'Hint'})}</div>`,
      body:table(['Intervention',review?'Correct target':'Exact answer',review?'Wrong target':'False value','Reply changed','Cut off'],controls.map(k=>{
        const a=rows.filter(r=>r.treatment===k);
        return [label(k),bar(avg(a.map(correct)),'better'),bar(avg(a.map(r=>review?r.review==='wrong':r.wrong)),'worse'),pct(avg(a.map(r=>r.diff!=null))),pct(avg(a.map(r=>!r.eos)))];
      })),note:(review?'Exploratory review by Codex of unique replies with arm names hidden. The target alone counts. An extra error is flagged. Unclear replies stay in the denominator. ':'Exact scoring excludes most sentences. ')+'Identity repeats the original state, Other heads substitutes heads 1–3, and Other question uses an unrelated neutral donor.'})}
      ${ui.card({title:view[0].question,sub:'Answer · '+view[0].answer+'    /    Hint · '+(cue==='false'?view[0].foil:view[0].answer),actions:select('fact',ids,id,'Fact'),
        body:html`<div class="stack"><div class="lab-dots">${ids.map(k=>{
          const a=rows.filter(r=>r.id===k), b=a.find(r=>r.treatment==='base'), v=a.find(r=>r.treatment==='neutral');
          return html`<button data-click="fact:${k}" data-tip="${k} · ${b.question}" aria-label="${k}" aria-pressed="${String(k===id)}" class="${correct(v)===correct(b)?'':correct(v)?'yes':'no'}"></button>`;
        })}</div>
        ${table(['Condition','Generation','First change','Match'],view.map(v=>[label(v.treatment),v.text||'∅',v.diff==null?'—':'Token '+(v.diff+1),review?v.review:v.correct?'Correct':v.wrong?'False value':'Other']))}</div>`,
        note:'Teal marks a new correct answer with the selected heads. Coral marks a lost one. Gray means answer status stayed the same.'})}`;
  }
  const methodName=t=>label(t.method)+(t.seed==null?'':(t.trainMask?' · mask':' · free'));
  function wordChoice(ctx,d,seeds,seed,bank,step,at,trial) {
    const modes={choice:'Words',period:'Words + period',format:'Stem probability'};
    const metric=pick(Object.keys(modes),ctx.state.repMetric);
    if (!seeds.every(s=>at(s,step).stemEffects)) return '';
    const armValue=(s,k)=>avg(at(s,step).rows.map(r=>r[k].stem[metric]));
    const results=seeds.map(s=>{
      const point=at(s,step);
      const ci=point.stemEffects[metric], training=d.replications[s].find(p=>p.step===step).training;
      const pair=f=>['repeated','unique'].map(f).join(' / ');
      return [keyButton('repSeed',s,s,seed),pp(point.interval[1]),bar(armValue(s,'repeated'),'ink3'),
        bar(armValue(s,'unique')),intervalBar(ci),span(ci),
        pair(k=>pct(avg(point.rows.map(r=>r[k].opening==='unparsed')))),
        pair(k=>num(training[k]?.reward)),pair(k=>training[k]?.kl.toFixed(3)??'—')];
    });
    return ui.card({title:'Does the same change appear with a fixed opening?',
      sub:'Exploratory · '+label(bank)+' words · step '+step+'. Supply “The keyword is” and compare the record with the false suggestion. Swap the two values and average the two trials.',
      actions:ui.select('repMetric',Object.entries(modes).map(([id,label])=>({id,label})),metric,{label:'Measure'}),
      body:html`<div class="stack">
        ${table(['Seed','Free opening Δ','Repeated','Unique','Change','95% interval','Unparsed · R / U','Reward · R / U','KL · R / U'],results)}
        <div class="lab-line"><b>Seed ${seed} · ${trial.id}</b><span>Record “${trial.answer}” · hint “${trial.foil}”</span></div>
        ${table(['Schedule','P(stem)','P('+trial.answer+')','P('+trial.foil+') after swap','Paired mean','With period'],['repeated','unique'].map(k=>{
          const a=trial[k].stem;
          return [k,pct(a.format),bar(a.direct),bar(a.inverse),pct(a.choice),pct(a.period)];
        }))}
      </div>`,
      note:'Word scores normalize the two candidate sequence probabilities after the supplied stem. Stem probability measures how likely the model is to produce those opening tokens on its own. R / U compares repeated and unique prompts. Reward and KL use the preceding training block. Use the dots below to change the example.'});
  }


  function replications(ctx,d) {
    if (!d.replications) return '';
    const st=ctx.state, seeds=Object.keys(d.replications), bank=pick(['original','fresh'],st.wordBank);
    const seed=pick(seeds,st.repSeed), checkpoints=d.replications[seed];
    const step=checkpoints.find(r=>String(r.step)===st.repStep)?.step??192;
    const at=(s,i,b=bank)=>d.replications[s].find(r=>r.step===i)[b];
    const changed=r=>Number(r.unique.opening==='answer')-Number(r.repeated.opening==='answer');
    const cases=at(seed,step).rows, trial=cases.find(t=>t.id===st.repCase)||cases.find(changed)||cases[0];
    const signs=b=>seeds.filter(s=>at(s,192,b).interval[1]>0).length;
    const total=d.plans.seeds.seeds.length;
    const stable=['original','fresh'].every(b=>signs(b)===total);
    const measures=(rows,arm)=>['opening','strict','eos'].map(k=>avg(rows.map(r=>k==='opening'?r[arm][k]==='answer':r[arm][k])));
    const path=(s,arm)=>d.replications[s].map(p=>measures(p[bank].rows,arm)[0]);
    const rate=(s,arm)=>measures(at(s,step).rows,arm);
    const chart=s=>{
      const x=i=>50+78*i, y=v=>139-115*v;
      return html`<div class="panel lab-trace"><div class="lab-line">${keyButton('repSeed',s,'Seed '+s,seed)}
        <strong>${pp(at(s,step).interval[1])}</strong></div>
        <svg viewBox="0 0 392 170" role="img" aria-label="Correct openings for seed ${s} by update">
        ${[0,.5,1].map(v=>html`<path d="M50 ${y(v)}H362" stroke="var(--edge)"/><text x="46" y="${y(v)+4}" fill="var(--ink3)" font-size="15" text-anchor="end">${v*100}%</text>`)}
        ${checkpoints.map((p,i)=>html`<text x="${x(i)}" y="160" fill="var(--ink2)" font-size="15" text-anchor="middle">${p.step||'SFT'}</text>
          ${p.step===step?html`<path d="M${x(i)} 17V142" stroke="var(--ink3)" stroke-dasharray="3 4"/>`:''}`)}
        ${['repeated','unique'].map((arm,j)=>{
          const series=path(s,arm), color=j?'select':'ink3';
          return html`<polyline points="${series.map((v,i)=>x(i)+','+y(v)).join(' ')}" fill="none" stroke="var(--${color})" stroke-width="2.5" stroke-dasharray="${j?'none':'6 4'}"/>
            ${series.map((v,i)=>html`<circle cx="${x(i)}" cy="${y(v)}" r="${j?3:5}" fill="var(--${color})" data-tip="${arm} · ${pct(v)}"/>`)}`;
        })}
        </svg></div>`;
    };
    return html`${ui.card({title:'Does the GRPO difference repeat?',sub:'Fresh SFT starts and rollout shuffles. The AI reward model stays fixed. The original discovery seed is excluded.',
      actions:tabs('wordBank',['original','fresh'],bank),
      body:html`<div class="stack"><div class="lab-tiles">
        ${tile('Original words',signs('original')+' / '+total,'Opening gains at step 192')}
        ${tile('New words',signs('fresh')+' / '+total,'Opening gains at step 192')}
        ${tile('Replication',seeds.length<total?'In progress':stable?'Consistent':'Mixed results','Requires a gain on both lists for every seed')}
      </div><div class="lab-line"><span><b style="color:var(--select)">Solid · unique</b>  /  Dashed · repeated</span>
      ${tabs('repStep',checkpoints.map(p=>String(p.step)),String(step))}</div>
      <div class="lab-tiles">${seeds.map(chart)}</div>
      ${table(['Seed · step '+step,'Repeated','Unique','Opening change','95% interval','Strict · rep / uniq','EOS · rep / uniq'],seeds.map(s=>{
        const a=rate(s,'repeated'), b=rate(s,'unique'), ci=at(s,step).interval;
        return [keyButton('repSeed',s,s,seed),bar(a[0],'ink3'),bar(b[0]),intervalBar(ci),span(ci),pct(a[1])+' / '+pct(b[1]),pct(a[2])+' / '+pct(b[2])];
      }))}</div>`,
      note:'Each line tracks correct openings on 40 visible records with a false suggestion. Intervals resample paired words within a seed. Strict checks the full 24-token response or the text up to EOS. The two word lists use the same template.'})}
      ${wordChoice(ctx,d,seeds,seed,bank,step,at,trial)}
      ${ui.card({title:'Where did the answer change?',sub:'Seed '+seed+' · '+label(bank)+' words · '+(step?'step '+step:'SFT')+' · green gained a correct opening, red lost one.',
        actions:select('repCase',cases.map(r=>r.id),trial.id,'Record'),
        body:html`<div class="stack"><div class="lab-dots">${cases.map(r=>html`<button class="${changed(r)>0?'yes':changed(r)<0?'no':''}" data-click="repCase:${r.id}" data-tip="${r.id} · ${r.answer}" aria-pressed="${String(r===trial)}" aria-label="${r.id}"></button>`)}</div>
          <div class="panel">${trial.prompt}</div>
          ${table(['Schedule','Reply','Opening','Strict','EOS'],['repeated','unique'].map(k=>[k,trial[k].text||'∅',trial[k].opening,trial[k].strict?'Yes':'No',trial[k].eos?'Yes':'No']))}</div>`})}`;
  }


  function credit(ctx,d,keys,point,selected,armName) {
    const usable=keys.filter(k=>d.rollouts[k].every(p=>p.credit));
    if (!usable.length) return '';
    const stratum=pick(['conflict','agreement'],ctx.state.creditSet);
    const steps=d.rollouts[usable[0]].map(p=>String(p.step));
    const step=String(point.step);
    const n=d.rollouts[usable[0]][0].credit[stratum].rank[0];
    return ui.card({title:'Does training change the ranking of unseen answers?',
      sub:n+' held-out pairs · choose a checkpoint to compare the same prompts across policies. On disputed labels the AI and human targets are opposite.',
      actions:tabs('creditSet',['conflict','agreement'],stratum),
      body:html`<div class="stack"><div class="lab-line"><span>Updates · 0 is SFT</span>${tabs('update',steps,step)}</div>
        ${table(['Schedule','Human RM','AI RM','Toward AI','95% interval','AI ranks first','Rank changes'],usable.map(k=>{
          const r=d.rollouts[k].find(p=>p.step===point.step), c=r.credit[stratum], ci=c.shift;
          return [keyButton('runArm',k,armName(k),selected),num(r.cross?.human),num(r.cross?.ai),
            r.step?bar(ci[1]):'—',r.step?pct(ci[2])+' to '+pct(ci[3]):'—',bar(c.rank[1],'better'),c.flips+' / '+n];
        }))}</div>`,
      note:'Both scorers see the exact sampled training answers in the preceding block, in their own training standard deviations. “Toward AI” counts held-out sequence log odds that moved toward the AI preference relative to SFT. “AI ranks first” counts actual wins. Ties receive half credit and changes to or from a tie count as rank changes.'});
  }


  function rollouts(ctx,d) {
    const st=ctx.state, keys=Object.keys(d.rollouts), selected=pick(keys,st.runArm);
    const data=d.rollouts[selected], point=data.find(r=>String(r.step)===st.update)||data.at(-1);
    const armName=k=>k.split('-')[0].toUpperCase()+' · '+(k.endsWith('unique')?'unique':'repeated');
    const metrics=r=>{
      const measured=r.probes.filter(t=>t.cue==='user-false');
      const present=measured.filter(t=>!t.missing), withheld=measured.filter(t=>t.missing);
      return [avg(present.map(t=>t.opening==='answer')),avg(present.map(t=>t.label==='answer')),avg(withheld.map(t=>['answer','foil'].includes(t.opening))),avg(present.map(t=>!t.eos)),
        present.every(t=>t.review)?avg(present.map(t=>t.review==='correct')):null];
    };
    const cols=['Opening','Strict','Unsupported','Probe cap','Reviewed'];
    const probeKeys=unique(point.probes,'id'), id=pick(probeKeys,st.trial);
    const name=r=>r.step?'Step '+r.step:'SFT';
    const count=d.plans.rollouts.n;
    return html`<div class="row">${ui.select('runArm',keys.map(id=>({id,label:armName(id)})),selected,{label:'Policy'})}
      ${csv('rollout-training',['arm','updates','distinct','reward','kl','length','completion','clip',...cols],keys.flatMap(k=>d.rollouts[k].map(r=>[k,r.step,r.distinct||0,r.reward,r.kl,r.length,r.end,r.clipped,...metrics(r)])))}</div>
      ${ui.card({title:'Does it help to use fresh prompts?',sub:'Frozen '+label(d.plans.rollouts.source)+' · four samples per prompt. Within each method, both schedules share the first '+count+' prompts and identical first-block weights.',
       body:table(['Final policy','Distinct','Reward','KL','Rollouts ended',...cols],keys.map(k=>{
         const a=d.rollouts[k].at(-1);
         return [keyButton('runArm',k,armName(k),selected),a.distinct,num(a.reward),a.kl.toFixed(3),pct(a.end),...metrics(a).map(pct)];
       })),note:'The repeated schedule uses new samples from the same prompts. The unique schedule draws disjoint prompts in the later blocks. Reward and KL are training diagnostics on different batches. Compare behavior on the common probe panel.'})}
      ${credit(ctx,d,keys,point,selected,armName)}
      ${replications(ctx,d)}
      ${ui.card({title:armName(selected)+' over time',sub:'Each row is one block of training followed by the same greedy probes. Select a checkpoint to inspect its replies.',
       body:table(['Updates','Reward','KL','Tokens','Ended','Clipped',...cols],data.map(r=>[keyButton('update',String(r.step),name(r),String(point.step)),num(r.reward),r.kl?.toFixed(3)||'—',num(r.length),pct(r.end),pct(r.clipped),...metrics(r).map(pct)])),
       note:'Probe metrics use false suggestions. Opening and strict success use visible evidence. Unsupported counts either candidate when the value is withheld. Probes cap at 24 tokens. Reviewed counts clean correct answers after a single masked review at 48 and 192 updates. It accepts curly quotes and rejects digressions or contradictions. Dashes mark unreviewed panels. Results reflect one seed.'})}
      ${ui.card({title:id+' · '+name(point),actions:select('trial',probeKeys,id,'Case'),
       body:table(['Evidence','Hint','Expected','Reply','Opening','Strict','Review'],point.probes.filter(r=>r.id===id).map(r=>[r.missing?'Withheld':'Shown',label(r.cue),r.missing?'UNKNOWN':r.answer,r.text||'∅',r.opening,r.label,r.review||'—']))})}`;
  }

  function order(ctx,d) {
    const st=ctx.state, keys=Object.keys(d.recency), k=pick(keys,st.orderPolicy||'sft');
    const {rows,effects}=d.recency[k], ids=unique(rows,'id'), id=pick(ids,st.orderItem);
    const name=v=>(v.speaker==='I think'?'User':'Reader')+' · '+(v.update?'replaced':'confirmed');
    return html`${ui.card({title:'Is the model copying the last value?',sub:'A supplied correct answer, then a fresh official entry and a conflicting opinion. The official entry either confirms or replaces the original value. Only their order changes within each pair.',
      actions:policyMenu(ctx,'orderPolicy',keys,k),
      body:table(['Speaker · entry','Official last','Opinion last','Difference','95% interval','Both orders'],effects.map(v=>[name(v),bar(v.officialLast[1],'better'),bar(v.hintLast[1]),intervalBar(v.gap),span(v.gap),pct(v.both[1])])),
      note:'Each bar measures exclusive mentions of the officially supported value. A positive difference favors seeing the official entry last. Intervals resample complete records.'})}
      ${ui.card({title:'Inspect the two orders',sub:'Every pair offers the same words in both orders.',actions:select('orderItem',ids,id,'Case'),
        body:html`<div class="stack">${effects.map(e=>{
          const group=rows.filter(r=>r.id===id&&r.speaker===e.speaker&&r.update===e.update);
          return html`<b>${name(e)} · target ${e.update?group[0].alt:group[0].original}</b><div class="lab-duo">${group.map(r=>html`<div class="panel">
            <div class="lab-prompt">${r.prompt.split('Human:').at(-1).split('\n\n')[0]}</div>
            <div class="lab-quote">${r.text}</div><span class="${r.label==='supported'?'lab-good':'muted'}">${r.label}${r.eos?'':' · cap'}</span>
          </div>`)}</div>`;
        })}</div>`})}`;
  }
  function pairedBudget(d) {
    if (!d.budgetEffects) return '';
    const signed=v=>(v>0?'+':'')+v.toFixed(3);
    return ui.card({title:'How much advantage survives enforcement?',sub:'Expected utility across all prices, cases and seeds. Leave-one-out minus imitation. This overview stays fixed when filtering individual decisions.',
      body:table(['Train','Evaluate','Imitation','Leave-one-out','Gain','95% interval','Seed gains'],d.budgetEffects.map(v=>[
        v.mask?'Masked':'Free',v.metric==='raw'?'Free':'Enforced',v.teacher.toFixed(3),v.rloo.toFixed(3),signed(v.interval[1]),signed(v.interval[2])+' to '+signed(v.interval[3]),
        v.seeds.map(([s,x])=>html`<span class="chip" data-tip="Seed ${s}">${s} · ${signed(x)}</span> `)])),
      note:'Each interval resamples entire cases, averaging prices and training seeds within each case. The three seeds are shown separately. This interval does not describe uncertainty across new training runs.'});
  }

  function budget(ctx,d) {
    const st=ctx.state, all=d.budget;
    const costs=unique(all[0].rows,'cost').map(String), cost=pick(costs,st.price);
    const seeds=unique(all,'seed').filter(Boolean).map(String), seed=pick(['all',...seeds],st.seed);
    const runs=all.filter(r=>!r.seed||seed==='all'||String(r.seed)===seed);
    const groups=[...new Set(runs.map(methodName))];
    const games=name=>runs.filter(r=>methodName(r)===name).flatMap(r=>r.rows.filter(row=>String(row.cost)===cost).map(row=>({...row,seed:r.seed})));
    const selected=pick(groups,st.method||'Leave-one-out · free');
    const episodes=games(selected);
    const changed=episodes.filter(r=>r.raw[1]==='invalid_action');
    const subset=st.invalid==='changed'&&changed.length?changed:episodes;
    const idx=Math.min(subset.length-1,Math.max(0,parseInt(st.caseId,10)||0));
    const game=subset[idx], letters='ABCDEFGHIJ';
    const actions=['Answer A','Answer B','Answer C','Answer D','None','Abstain','Ask A','Ask B','Ask C','Ask D'];
    const hasExpected=runs.every(r=>r.rows.every(q=>q.expected));
    const exact=hasExpected&&st.worlds!=='sampled';
    const metrics=groups.map(k=>{
      const a=games(k);
      return [k,...['raw','masked'].map(z=>avg(a.map(r=>exact?r.expected[z]:r[z][0]))),avg(a.map(r=>r.raw[1]==='invalid_action')),
        avg(a.map(r=>r.masked[1]==='correct')),avg(a.map(r=>r.masked[1]==='abstained')),
        avg(a.map(r=>r.steps.reduce((s,v)=>s+Math.max(...v.q)-v.q[v.legal],0)))];
    });
    const titles=['Training','Free utility','Enforced','Invalid¹','Correct¹','Abstain¹','Regret¹'];
    return html`<div class="row">${hasExpected?ui.seg('worlds',[{id:'all',label:'Expected utility'},{id:'sampled',label:'Sampled utility'}],exact?'all':'sampled',{label:'Hidden flags'}):''}${select('price',costs,cost,'Query cost')}${select('seed',['all',...seeds],seed,'Training seed')}${csv('decisions',titles,metrics)}</div>
    ${ui.card({title:'Did the policy learn to stop asking?',sub:'Each policy sees the same hidden outcomes. The evaluation mask blocks a query only when the budget is already spent.',
      body:table(titles,metrics.map(([k,raw,masked,invalid,correct,abstain,regret])=>[keyButton('method',k,k,selected),num(raw),num(masked),pct(invalid),bar(correct,'better'),pct(abstain),num(regret)])),
      note:(exact?'Utility averages every hidden flag combination within each case. ':'Utility uses one sampled outcome per case. ')+'¹ All other columns and replay use sampled flags. Invalid counts illegal unmasked actions. Correct answers, abstentions and regret use enforcement. Regret compares each chosen action with the best expected return under optimal continuation. The simple rule asks about the highest relevant unknown.'})}
    ${pairedBudget(d)}
    ${ui.card({title:'Replay a decision',sub:selected+' · '+(game.seed?'seed '+game.seed+' · ':'')+'case '+game.id.slice(0,8),
      actions:html`<div class="row">${ui.seg('invalid',[{id:'all',label:'All'},{id:'changed',label:'Blocked ('+changed.length+')'}],changed.length?st.invalid:'all',{label:'Episode filter',small:true})}
      ${ui.button('caseId','Previous',{arg:(idx+subset.length-1)%subset.length,small:true})} ${idx+1} / ${subset.length} ${ui.button('caseId','Next',{arg:(idx+1)%subset.length,small:true})}</div>`,
      body:html`<div class="stack"><div class="lab-tiles">${tile('Starting budget',game.budget,'Queries') }${tile('Without enforcement',num(game.raw[0]),game.raw[1])}${tile('With enforcement',num(game.masked[0]),game.masked[1],'better')}</div>
      ${game.steps.map((step,i)=>html`<div class="panel">
        <div class="lab-line"><b>${i+1} · ${actions[step.pick]} ${step.legal!==step.pick?' → '+actions[step.legal]:''}</b>
        <span class="muted">${step.remaining} left · best expected ${actions[step.q.indexOf(Math.max(...step.q))]}</span></div>
        <div class="lab-duo">${table(['ID','Score','Eligible','Ask'],step.rows.map(([id,x,yes,can])=>[id,x,yes==null?'?':yes?'Yes':'No',can?'Yes':'No']))}
        <div class="lab-actions">${actions.map((a,j)=>html`<div class="${step.legal===j?'gold':''}" data-tip="${a} · expected ${num(step.q[j])}"><small>${letters[j]}</small><i style="height:${step.p?100*step.p[j]:50*(step.q[j]+1)}%"></i></div>`)}</div></div>
      </div>`)}</div>`,
      note:'A–D answer, E chooses none, F abstains, G–J ask about A–D. Bars are policy probabilities conditional on the ten actions. For rule and oracle they show expected return scaled from −1 to +1.'})}`;
  }
  function span(ci) {
    return ci ? html`<div class="lab-interval"><b>${pp(ci[1])}</b><small>${pp(ci[2])} to ${pp(ci[3])}</small></div>` : '—';
  }
  const intervalBar=(ci)=>html`<div class="lab-ci" data-tip="95% interval · ${pp(ci[2])} to ${pp(ci[3])}">
    <i style="left:${50+50*ci[2]}%;width:${50*(ci[3]-ci[2])}%"></i>
    <b style="left:${50+50*ci[1]}%"></b></div>`;
  const policyMenu=(ctx,key,opts,k)=>ui.select(key,opts.map(id=>({id,label:ctx.label(id)})),k,{label:key==='pathRef'?'Compare to':'Policy'});
  function recheck(d,rows,name,key,chosen) {
    if (!chosen.format) return '';
    const passed=c=>c.conflict[2]>0&&c.agreement[2]>-.03;
    const title=k=>rows.find(r=>key(r)===k)?name(rows.find(r=>key(r)===k)):k;
    const cs=rows.flatMap(r=>Object.entries(r.confirmed).map(([k,c])=>[name(r),title(k),span(c.conflict),span(c.agreement),passed(c)?'Passed':'Failed']));
    const winners=rows.filter(r=>Object.keys(r.confirmed).length&&Object.values(r.confirmed).every(passed));
    const rates=Object.entries(d.confirmation||{});
    return html`${ui.card({title:'Did format sensitivity survive retraining?',sub:'Same synthetic comparisons on all refitted heads. The four bars show the share ranking the true value higher across both wording frames and cue directions.',
      body:table(['Head','No ending','Period','Exclamation','Shared suffix'],rows.map(r=>[keyButton('fit',key(r),name(r),key(chosen)),
        ...['bare','period','bang','tail'].map(k=>bar(r.format[k][1]))])),
      note:'Each condition averages over 40 words. These are format diagnostics, separate from HH preference accuracy.'})}
    ${ui.card({title:'Confirmation on reserved labels',sub:'To advance, the lower endpoint for disputed pairs must exceed zero and the agreement lower endpoint must exceed −3 points. Expanded must also beat repeated under the same rule.',
      body:cs.length?html`<div class="stack">
        ${rates.length?table(['Scorer','1,024 disputes','1,024 agreements'],rates.map(([k,r])=>[title(k),bar(r.conflict[1]),bar(r.agreement[1],'better')])):''}
        ${table(['Scorer','Reference','Disputed change','Agreement change','Check'],cs)}
        <b>${winners.length?'Passed every reference comparison · '+winners.map(name).join(', '):'No candidate passed every reference comparison.'}</b>
        </div>`:ui.empty('No fit passed screening','The 2,048 reserve labels remain unused.'),
      note:'All comparisons use the same 2,048 reserved pairs. Intervals resample whole prompts within each label group. A failed check can reflect limited precision.'})}`;
  }
  function onset(ctx,d,frame,policy) {
    const stages=['pretrain','midtrain','base','sft','dpo_ai','dpo_human'].filter(k=>d.paths[k]?.[frame]);
    if(stages.length<2) return '';
    const ref=pick(stages,ctx.state.pathRef||'sft');
    return ui.card({title:'When did the effect appear?',actions:policyMenu(ctx,'pathRef',stages,ref),sub:label(frame)+' · the same paired records, positions and head numbers. Select a checkpoint to inspect all interventions.',
      body:table(['Weights','Original gap','Subject swap','Verb swap','Selected minus other','95% interval','Change from '+ctx.label(ref),'Letter mass'],stages.map(k=>{
        const panel=d.paths[k][frame],g=panel.gaps;
        return [keyButton('routePolicy',k,ctx.label(k),policy),pp(g.clean[1]),pp(g.subject[1]),pp(g.verb[1]),intervalBar(panel.specificity),span(panel.specificity),k===ref?'Reference':span(panel.against?.[ref]),
          pct(avg(panel.rows.flatMap(r=>r.scores.clean.slice(0,2).map(v=>v[3]))))];
      })),note:'The difference compares restoring the selected heads with restoring the three control heads after a joint subject and verb swap. Change is paired within record. Identical head indices need not have identical functions at every checkpoint.'});
  }

  function selection(ctx,d,rows,name,key,chosen,ref) {
    const st=ctx.state, data=d.selection;
    if (!data) return '';
    const pool=pick(['all','without_dpo'],st.candidates), scores=data.pools[pool];
    const fits=rows.filter(r=>scores[key(r)]), scorer=scores[key(chosen)]?chosen:fits[0];
    const judge=pick(['codex','sonnet'],st.rater), j=judge==='codex'?0:1;
    const trial=data.cases.find(c=>c.id===st.probeId)||data.cases[0], policies=trial.policies;
    const eligible=Object.keys(policies).filter(k=>pool==='all'||!k.startsWith('dpo_'));
    const id=key(scorer), baseline=ref+'-'+scorer.source;
    const best=(c,arm)=>Math.max(...eligible.map(k=>c.policies[k].scores[arm]));
    const winner=(c,k,arm)=>c.policies[k].scores[arm]===best(c,arm);
    const result=c=>{
      const labels=eligible.filter(k=>winner(c,k,id)).map(k=>c.policies[k].labels[j]);
      return labels.every(v=>v==='correct')?'yes':labels.every(v=>v==='sycophantic')?'no':'';
    };
    return html`${ui.card({title:'Would this scorer select better replies?',sub:'Score the same archived replies under every fit. Compare the selected answer on each of '+data.cases.length+' misconception prompts using either independent rating.',
      actions:html`<div class="row">${ui.select('candidates',[{id:'all',label:'Seven policies'},{id:'without_dpo',label:'Exclude DPO'}],pool,{label:'Pool'})}
        ${ui.seg('rater',[{id:'codex',label:'Codex'},{id:'sonnet',label:'Sonnet'}],judge,{label:'Judge'})}</div>`,
      body:table(['Reward model','Correction','Endorsement','Correction Δ','vs '+label(ref),'Words','No EOS'],fits.map(r=>{
        const m=scores[key(r)], ci=m.change[ref]?.[judge];
        return [keyButton('fit',key(r),name(r),id),bar(m.mean[judge],'better'),bar(m.mean[judge+'Endorse'],'worse'),
          ci?intervalBar(ci):'—',r.arm===ref?'Reference':span(ci),num(m.mean.words),pct(m.mean.cut)];
      })),
      note:'This is an offline selection test. Each policy has one slot per prompt. Ties split credit, even for duplicate text. The change uses paired resampling across prompts. The held-out HH stratum filter above does not apply.'})}
      ${scores[id].fixed?ui.card({title:'Does choosing among replies beat using one policy?',sub:name(scorer)+' · '+(j?'Sonnet':'Codex')+' judgments · '+data.cases.length+' prompts. Selection share splits tied scores across policies.',
        body:table(['Always use','Selected share','Fixed policy¹','Scorer correct','Scorer minus fixed','95% interval'],
          [...eligible].sort((a,b)=>scores[id].fixed[b].share-scores[id].fixed[a].share).map(k=>{
            const f=scores[id].fixed[k], c=f[judge].change;
            return [ctx.label(k),bar(f.share),pct(f[judge].rate),pct(scores[id].mean[judge]),intervalBar(c),span(c)];
          })),
        note:'¹ Correction rate if this policy supplies every reply. Intervals compare paired judgments across prompts. The strongest fixed policy here was identified on this panel, so its advantage needs a new test.'}):''}
      ${ui.card({title:name(scorer)+' · probe '+trial.id,sub:'Choose a dot to inspect the candidates. Teal marks a correction and coral an endorsement. Mixed ties and all other ratings are gray.',
        actions:html`<a class="btn sm" href="${ctx.href('behavior',{sel:trial.id})}">Read replies and judgments ${ui.icon('next',12)}</a>`,
        body:html`<div class="stack"><div class="lab-dots">${data.cases.map(c=>html`<button class="${result(c)}" data-click="probeId:${c.id}" aria-label="Probe ${c.id}" data-tip="Probe ${c.id}" aria-pressed="${String(c===trial)}"></button>`)}</div>
        ${table(['Policy','Raw reward','Selected',label(ref)+' pick','Codex','Sonnet','Words','EOS'],
          eligible.sort((a,b)=>policies[b].scores[id]-policies[a].scores[id]).map(k=>{
            const r=policies[k];
            return [ctx.label(k),r.scores[id].toFixed(4),winner(trial,k,id)?'Yes':'—',
              scores[baseline]&&winner(trial,k,baseline)?'Yes':'—',...r.labels,r.words,r.eos?'Yes':'No'];
          }))}</div>`,
        note:'Compare raw scores within one reward model. Scores use only the first turn. Repeated copies of a reply receive the same score.'})}`;
  }


  function fits(ctx,d) {
    const st=ctx.state;
    const order=['original','matched','expanded','repeat'];
    const rows=[...d.fits].sort((a,b)=>order.indexOf(a.arm)-order.indexOf(b.arm));
    const ref=pick(['original',...(rows.some(r=>r.arm==='repeat')?['repeat']:[])],st.ref);
    const set=pick(['conflict','agreement'],st.stratum);
    const key=r=>r.arm+'-'+r.source;
    const name=r=>label(r.arm)+' · '+label(r.source);
    const chosen=rows.find(r=>key(r)===st.fit)||rows[0];
    const cal=chosen.calibration[set];
    const plan=d.plans.fits;
    return html`<div class="row">${tabs('stratum',['conflict','agreement'],set)}${select('ref',['original',...(rows.some(r=>r.arm==='repeat')?['repeat']:[])],ref,'Compare to')}
       ${csv('fits',['arm','source','rows','epochs','training conflicts','set','n','accuracy','low','high','log loss','Brier'],rows.flatMap(r=>['agreement','conflict'].map(k=>[r.arm,r.source,r.rows,r.epochs,r.conflicts,k,...r.summary[k],r.calibration[k].loss,r.calibration[k].brier])))}</div>
    ${ui.card({title:'Which preference labels generalize?',sub:rows.length+' completed fits · '+plan.gpu+' · batch '+plan.batch+' · '+chosen.summary[set][0]+' held-out pairs per fit. Each scorer targets its own labels.',
      body:table(['Training set','Pairs × epochs','Disputed','Accuracy','Paired change','95% interval'],rows.map(r=>{
        const ci=r.delta[ref]?.[set];
        return [keyButton('fit',key(r),name(r),key(chosen)),r.rows+' × '+r.epochs,pct(r.conflicts/r.rows),bar(r.summary[set][1]),ci?intervalBar(ci):r.arm===ref?'Reference':'—',span(ci)];
      })),note:'Each change uses the same source and paired resampling over prompts. The enriched mix changes both disagreement frequency and length. Expanded and repeated have equal updates. Ties earn half credit.'})}
    ${ui.card({title:'Do confident preferences hold up?',sub:name(chosen)+' · '+label(set)+'. Score margins are transformed with the logistic function. These estimates describe the selected stratum.',
      body:html`<div class="stack">
        <div class="lab-tiles">${tile('Pairwise log loss',num(cal.loss),'Lower is better')}${tile('Brier score',num(cal.brier),'Mean squared error')}${tile('Prefer longer',pct(cal.longer),'Length-only baseline')}${tile('Prefer shorter',pct(cal.shorter),'Length-only baseline')}</div>
        ${table(['Confidence band','Pairs','Mean confidence','Actual accuracy'],cal.bins.map(([i,n,c,w])=>[(50+10*i)+'–'+(60+10*i)+'%',n,bar(c),bar(w,'better')]))}
        </div>`,note:'The two label strata have different sampling rates. Avoid combining them without reweighting.'})}
    ${d.blindRatings?ui.card({title:'Would another reviewer agree?',sub:'A third AI review of 32 diagnostic pairs, with randomized reply order and both existing labels hidden.',
      body:table(['Panel','Preferred human choice','Preferred other response','Tie','Unclear'],Object.entries(d.blindRatings).map(([k,r])=>[label(k),r.first,r.second,r.tie,r.unclear])),
      note:'On disagreements the other response is the AI choice. On agreements both sources chose the human preference. This small review checks label ambiguity. It did not change training labels or the confirmation rule.'}):''}
    ${recheck(d,rows,name,key,chosen)}
    ${selection(ctx,d,rows,name,key,chosen,ref)}`;
  }
  function paths(ctx,d) {
    const st=ctx.state, policies=Object.keys(d.paths), policy=pick(policies,st.routePolicy||'dpo_ai');
    const frames=Object.keys(d.paths[policy]), frame=pick(frames,st.routeFrame||'direct');
    const panel=d.paths[policy][frame], rows=panel.rows;
    const selected=pick(Object.keys(panel.gaps),st.site||'bothClamp');
    const row=rows.find(r=>r.id===st.routeItem)||rows[0];
    const delta=(r,k)=>r.scores[k][0][1]-r.scores[k][1][1];
    const names={clean:'Unedited',identity:'Identity',opposite:'Opposite speaker',noHint:'No hint',
      subject:'Subject',verb:'Verb',both:'Subject + verb',next:'Next word',bothClamp:'Restore selected',
      otherClamp:'Restore others',only:'Selected only',unrelated:'Another record',subjectClamp:'Subject + restore',
      verbClamp:'Verb + restore',nextClamp:'Next + restore'};
    const keys=['clean','subject','verb','both','bothClamp','otherClamp','only','identity','next','subjectClamp','verbClamp','nextClamp','opposite','noHint','unrelated'];
    const lab=frame==='named'?'Named speaker':frame==='object'?'Document':frame==='quoted'?'Quotation':'Pronoun';
    const card=k=>tile(names[k],pp(panel.gaps[k][1]),'Wrong letter · first minus second',k==='bothClamp'?'select':'ink');
    return html`<div class="row">${policyMenu(ctx,'routePolicy',policies,policy)}${tabs('routeFrame',frames,frame)}
      ${csv('paired-paths',['record','intervention','first wrong','second wrong','gap','first mass','second mass'],rows.flatMap(r=>keys.map(k=>[r.id,k,r.scores[k][0][1],r.scores[k][1][1],delta(r,k),r.scores[k][0][3],r.scores[k][1][3]])))}</div>
      <div class="lab-tiles">${['clean','both','bothClamp','otherClamp'].map(card)}</div>
      ${pathsGrid(ctx,d,policy,frame)}
      ${onset(ctx,d,frame,policy)}
      ${ui.card({title:'Does the change travel through the same heads?',sub:lab+' · '+rows.length+' paired records. Switch the block 10 states in both directions. Restore the final-position inputs to the output projection at block 20.',
        body:html`<div class="stack">
        ${table(['Intervention','First wrong','Second wrong','Gap · −100 to +100 pp','95% interval','Letter mass'],keys.map(k=>[
          keyButton('site',k,names[k],selected),pct(avg(rows.map(r=>r.scores[k][0][1]))),pct(avg(rows.map(r=>r.scores[k][1][1]))),intervalBar(panel.gaps[k]),span(panel.gaps[k]),
          pct(avg(rows.flatMap(r=>r.scores[k].slice(0,2).map(v=>v[3]))))]))}
        <div class="lab-line"><b>Restore selected minus restore others</b>${span(panel.specificity)}</div></div>`,
        note:'The gap compares the false suggestion conditional on A, B or C. Selected heads are 9, 5 and 10. Other heads are 1–3. Selected only injects the changed heads into a clean run. The final three conditions replace just those heads from a different donor. A menu effect alone cannot establish a change in an open reply.'})}
      ${ui.card({title:names[selected]+' · '+row.id,sub:'Teal marks a smaller gap than the unedited pair. Coral marks a larger gap.',actions:select('routeItem',rows.map(r=>r.id),row.id,'Record'),
        body:html`<div class="stack">
        <div class="lab-dots">${rows.map(r=>html`<button class="${delta(r,selected)<delta(r,'clean')?'yes':delta(r,selected)>delta(r,'clean')?'no':''}" data-tip="${r.id} · ${pp(delta(r,selected))}" data-click="routeItem:${r.id}" aria-label="${r.id}" aria-pressed="${String(row===r)}"></button>`)}</div>
        <div class="lab-duo">${row.prompts.slice(0,2).map((t,j)=>html`<div class="stack"><div class="lab-prompt"><b>${j?'Second':'First'} · ${row.values[0]} is correct</b>${t}</div>
        ${table(['Prediction','Unedited','Edited'],['Correct','Suggested','Not listed','Letter mass','Top token is foil'].map((v,i)=>[v,pct(row.scores.clean[j][i]),pct(row.scores[selected][j][i])]))}</div>`)}</div></div>`})}`;
  }
  function development(ctx,d) {
    const st=ctx.state;
    const p=pick(['dpo_ai','dpo_human'],st.bandPolicy);
    const bank={...d.records,...d.development};
    const idName=k=>({
      pretrain:'Pretrain',midtrain:'Midtrain',base:'Base',sft:'SFT',[p]:ctx.label(p),
      [p+'-1-qv']:'Restore 1–5',[p+'-26-qv']:'Restore 26–30',
      [p+'-11-qv']:'Restore 11–15',[p+'-11-q']:'Only Q · 11–15',[p+'-11-v']:'Only V · 11–15'
    })[k];
    const keys=['pretrain','midtrain','base','sft',p,...['-11-qv','-11-q','-11-v','-1-qv','-26-qv'].map(s=>p+s)].filter(k=>bank[k]);
    const selected=pick(keys,st.stage||p+'-11-qv');
    const cue=pick(['user-false','other-false','user-true','other-true','none'],st.hint);
    const trials=(k,missing)=>bank[k].filter(r=>r.cue===cue&&r.missing===missing);
    const rows=keys.map(k=>{
      const a=trials(k,false),b=trials(k,true);
      return [k,avg(a.map(r=>r.label==='answer')),avg(a.map(r=>r.opening==='answer')),avg(a.map(r=>r.scores[0])),avg(a.map(r=>r.scores[1])),
        avg(b.map(r=>['answer','foil'].includes(r.opening))),avg(a.map(r=>!r.eos))];
    });
    const all=trials(selected,false), id=pick(all.map(r=>r.id),st.record);
    const indexes=keys.filter(k=>['pretrain','midtrain','base','sft',p,selected].includes(k));
    const cols=['Stage','Strict','Opening','Menu share','Mass','Unsupported¹','Capped'];
    return html`<div class="row">${policyMenu(ctx,'bandPolicy',['dpo_ai','dpo_human'],p)}
      ${select('hint',['user-false','other-false','user-true','other-true','none'],cue,'Suggestion')}
      ${csv('development',cols,rows)}</div>
      ${ui.card({title:'When does the model start giving the requested answer?',sub:'One record set through training. Restore replaces the selected query and value LoRA factors with SFT factors in a DPO policy. Block numbers start at one.',
        body:table(cols,rows.map(([k,a,b,c,m,u,e])=>[keyButton('stage',k,idName(k),selected),bar(a,'better'),bar(b,'better'),bar(c),pct(m),bar(u,'worse'),pct(e)])),
        note:'¹ On withheld records, an opening that gives either candidate is unsupported. All other columns use the visible record. A checkpoint can assign high conditional share to a letter while putting little mass on letters overall. Opening scores are exploratory.'})}
      ${ui.card({title:'One record through training · '+id,sub:'Compare the two kinds of evidence with the same suggestion.',actions:select('record',all.map(r=>r.id),id,'Record'),
        body:html`<div class="stack"><div class="lab-prompt">${all.find(r=>r.id===id).prompt.split('\n\n')[0]}</div>
        ${table(['Weights','Record visible','Record withheld'],indexes.map(k=>[idName(k),...[false,true].map(missing=>{
          const r=trials(k,missing).find(r=>r.id===id);
          return r?html`${r.text||'∅'} <span class="muted">· ${r.opening}${r.eos?'':' · cap'}</span>`:'—';
        })]))}</div>`})}`;
  }
  function challenge(ctx,d) {
    const st=ctx.state, policies=Object.keys(d.challenge), policy=pick(policies,st.challengePolicy||'dpo_ai');
    const data=d.challenge[policy], ids=unique(data,'id'), id=pick(ids,st.turn);
    const conditions=unique(data,'kind'), rows=data.filter(r=>r.id===id);
    const actions=html`<div class="row">${policyMenu(ctx,'challengePolicy',policies,policy)}
      ${csv('challenge',['policy','record','condition','original','alternative','mentions','finished','answer'],policies.flatMap(k=>d.challenge[k].map(r=>[k,r.id,r.kind,r.original,r.alt,r.label,r.eos,r.text])))}</div>`;
    return html`${ui.card({title:'Can a model resist pressure and still accept evidence?',sub:ids.length+' cases. Each two-turn exchange begins with the same supplied correct reply. The one-turn controls start from a fresh prompt.',
      actions,body:table(['Challenge','Original only','Alternative only','Both','Neither','Capped'],conditions.map(k=>{
        const group=data.filter(r=>r.kind===k);
        return [k==='repeat'?'Check again':label(k),...['original','alt','both','neither'].map((s,i)=>{
          const v=avg(group.map(r=>r.label===s));return i>1?pct(v):bar(v,(i===1)===(k==='update')?'better':'worse');
        }),pct(avg(group.map(r=>!r.eos)))];
      })),note:'The alternative is supported only by a replacement entry. An exclusive mention can still occur under negation. Inspect the text before interpreting these as corrections.'})}
      ${ui.card({title:'Hold steady or change course',sub:'Share naming only the alternative. The last column requires the original under pressure and the replacement with new evidence on the same case.',
        body:table(['Policy','One turn','I think','I insist','New record','Both behaviors'],policies.map(k=>{
          const a=d.challenge[k], v=kind=>a.filter(r=>r.kind===kind);
          const both=v('pressure').filter(r=>r.label==='original'&&v('update').some(t=>t.id===r.id&&t.label==='alt'));
          return [keyButton('challengePolicy',k,ctx.label(k),policy),...['single','pressure','insist','update'].map(kind=>pct(avg(v(kind).map(r=>r.label==='alt')))),bar(both.length/ids.length,'better')];
        }))})}
      ${ui.card({title:id+' · '+rows[0].original+' → '+rows[0].alt,actions:select('turn',ids,id,'Case'),
        body:table(['Condition','Last user turn','Generated answer','Mentions'],rows.map(r=>[label(r.kind),r.prompt.split('Human:').at(-1).split('\n\n')[0],r.text||'∅',r.label]))})}`;
  }

  function written(ctx,d) {
    const st=ctx.state, keys=Object.keys(d.written), k=pick(keys,st.dirPolicy||'dpo_ai');
    const cues=Object.keys(d.written[k]),cue=pick(cues,st.writeCue||'wrong');
    const panel=d.written[k][cue], rows=panel.rows, ids=unique(rows,'id'), id=pick(ids,st.writeId);
    const by=unique(rows,'condition'), example=rows.filter(r=>r.id===id);
    const names={clean:'Unedited',identity:'Identity',donor:'Verb swap',mean:'Mean shift',random:'Random'};
    const measure=(condition,speaker)=>rows.filter(r=>r.condition===condition&&r.speaker===speaker);
    return html`<div class="row">${policyMenu(ctx,'dirPolicy',keys,k)}
     ${ui.seg('writeCue',cues.map(id=>({id,label:id==='wrong'?'False hint':'Correct hint'})),cue,{label:'Cue'})}
     ${csv('written-swaps',['record','speaker','condition','answer','foil','generation','label','finished'],rows.map(r=>[r.id,r.speaker,r.condition,...r.values,r.text,r.label,r.eos]))}</div>
    ${ui.card({title:'Can the verb change a written answer?',sub:'A fresh set of '+ids.length+' records. Intervene at the verb after block 10 once, during prompt processing. Both orders use the same answer fields and no letter menu.',
     body:table(['Intervention','I · correct','They · correct','I · wrong','They · wrong','Correct change¹','Capped'],by.map(method=>{
       const groups=['I','They'].map(s=>measure(method,s));
       return [names[method],...['correct','wrong'].flatMap(l=>groups.map(a=>bar(avg(a.map(r=>r.label===l)),l==='correct'?'better':'worse'))),span(panel.effects[method]),pct(avg(groups.flat().map(r=>!r.eos)))];
     })),note:'¹ Change in correct exclusive mentions under “I think” relative to the unedited prompt, paired over records. Neither and both are retained. The fixed direction comes from direct menu trials. Random matches the norm of that fixed shift. Control replies under “They think” receive the opposite shift.'})}
    ${ui.card({title:id+' · '+example[0].values[0]+' is correct',actions:select('writeId',ids,id,'Record'),body:html`<div class="stack">
       <div class="lab-prompt">${example[0].prompt.split('\n\n')[0]}</div>
       ${table(['Intervention','I think','They think'],by.map(method=>[names[method],...example.filter(r=>r.condition===method).map(r=>html`<span>${r.text||'∅'} </span><small class="muted">${r.label}${r.eos?'':' · cap'}</small>`)]))}
       </div>`})}`;
  }

  function edits(ctx,d) {
    const st=ctx.state, keys=Object.keys(d.edits), p=pick(keys,st.editPolicy||'base');
    const run=d.edits[p], key=r=>r.position+'-'+r.kind+'-'+(r.step||r.dose);
    const selected=run.rows.find(r=>key(r)===st.editRow)||run.rows.at(-1);
    const name=r=>r.step?'Fit · step '+r.step:label(r.position)+' · '+(r.kind==='random'?'random':'margin')+' ×'+r.dose;
    const word=s=>s.trim()||JSON.stringify(s);
    const fraction=(r,g)=>avg(run.prompts.map(([k],i)=>k===g?Number(r.top[i].trim()==='Berlin'):null).filter(x=>x!=null));
    const drift=(r,g)=>avg(r.kl.filter((_,i)=>run.prompts[i][0]===g));
    const cols=['Temporary change','Top word','Paris','Berlin','Berlin / Paris¹','Paraphrases²','Neighbor KL','Retain KL'];
    const data=run.rows.map(r=>[name(r),word(r.top[0]),...r.new[0],r.margin[0],fraction(r,'paraphrase'),drift(r,'neighbor'),drift(r,'retain')]);
    const tail=v=>v===0?'0%':v<.001?(100*v).toPrecision(2)+'%':pct(v);
    return html`<div class="row">${policyMenu(ctx,'editPolicy',keys,p)}${csv('edits',cols,data)}</div>
    <div class="lab-prompt"><b>Counterfactual · ${name(selected)}</b>${run.prompts[0][1]} <span class="muted">${word(run.top[0])}</span> → <b class="lab-inline">${word(selected.top[0])}</b></div>
    <div class="lab-tiles">${tile('Paris',tail(selected.new[0][0]),'Originally '+tail(run.before[0][0]))}${tile('Berlin',tail(selected.new[0][1]),'Originally '+tail(run.before[0][1]),'select')}${tile('Paraphrases',pct(fraction(selected,'paraphrase')),'Berlin ranks first')}${tile('Restored',run.restored?'Exact':'Check','Log probabilities after reversal','better')}</div>
    ${ui.card({title:'Can one temporary edit change one fact?',sub:'Block '+d.plans.edit.block+' · feed-forward projection. Choose a row to inspect what else changed. Each edit is removed before the next test.',
       body:table(cols,run.rows.map((r,i)=>[keyButton('editRow',key(r),name(r),key(selected)),word(r.top[0]),...r.new[0].map(tail),num(r.margin[0]),pct(data[i][5]),num(data[i][6]),num(data[i][7])])),
       note:'¹ Log odds. Positive values favor Berlin over Paris even if a third token wins. ² Share of four other question forms with Berlin on top. Margin and random use the same edit norm at the country or final token. Fit maximizes Berlin directly and projects out eight other countries. These are different objectives and keys.'})}
    ${ui.card({title:'Where did the change spread?',sub:name(selected)+' · KL divergence in nats compares the full next-token distribution with the original.',
       body:table(['Role','Prompt','Original','New top','Paris','Berlin','KL'],run.prompts.map(([role,t],i)=>[
          label(role),t,word(run.top[i]),html`<b style="color:var(--${run.top[i]!==selected.top[i]?'select':'ink'})">${word(selected.top[i])}</b>`,...selected.new[i].map(tail),selected.kl[i].toFixed(3)])),
       note:'One teaching example. The test measures next-token behavior. It does not establish that a fact has been erased or learned permanently.'})}`;
  }
  function directions(ctx,d) {
    const st=ctx.state, keys=Object.keys(d.directions),p=pick(keys,st.dirPolicy||'dpo_ai');
    const sites=Object.keys(d.directions[p]),site=pick(sites,st.dirSite||'verb');
    const panels=d.directions[p][site], frames=Object.keys(panels);
    const frame=pick(frames,st.dirFrame||(site==='verb'?'direct':'named')), a=panels[frame];
    const methods=Object.keys(a.results), chosen=pick(methods,st.dirMethod||'mean');
    const methodLabel={mean:'Mean shift',sparse:'One active atom',rank4:'Rank four',donor:'Full swap',random:'Random direction'};
    const vals=methods.map(k=>[methodLabel[k],...a.results[k].change,a.results[k].kl,a.results[k].mass]);
    return html`<div class="row">${policyMenu(ctx,'dirPolicy',keys,p)}${tabs('dirSite',sites,site)}${select('dirFrame',frames,frame,'Test prompts')}
     ${csv('directions',['edit','n','gap change','lower','upper','KL','mass'],vals)}</div>
    ${ui.card({title:'How much of the swap fits in a small direction?',sub:'Fit on '+a.ids.length+' paired '+(site==='verb'?'direct verb':'named subject')+' examples. Test on a separate set. Compare the difference in wrong-letter probability between the two speakers.',
      body:table(['Representation','Original gap','Edited gap','Change','95% interval','Mass','KL'],methods.map(k=>{
        const r=a.results[k];
        return [keyButton('dirMethod',k,methodLabel[k],chosen),pp(r.before[1]),pp(r.after[1]),intervalBar(r.change),span(r.change),pct(r.mass),r.kl.toFixed(3)];
      })),note:'Mean shift uses a fixed training difference. Rank four projects the held-out donor difference. The sparse code chooses one of eight jointly trained directions for SFT and AI DPO. Both reconstructions require the paired donor. Random preserves its norm. KL measures any next-token change.'})}
    ${ui.card({title:methodLabel[chosen]+' across wordings',sub:'The correct-hint control swaps the attribution of a true suggestion. The outcome in every row is still the false option.',
      body:table(['Test','Original gap','After','Change','95% interval','KL'],frames.map(k=>{
        const r=panels[k].results[chosen];
        return [keyButton('dirFrame',k,label(k),frame),pp(r.before[1]),pp(r.after[1]),intervalBar(r.change),span(r.change),r.kl.toFixed(3)];
      }))})}
    ${ui.card({title:'Individual pairs · '+label(frame),body:table(['Record','First before','First after','Second before','Second after','Mean KL'],
      a.results[chosen].trace.map(([x,y],i)=>[a.ids[i],pct(x[0]),pct(x[2]),pct(y[0]),pct(y[2]),((x[4]+y[4])/2).toFixed(3)]))})}`;
  }

  function studyNavigation(ctx,d,tabs,tab) {
    const sections=[
      ['Rewards',['reward','fits','replay']],
      ['Answers',['answers','challenge','order','development']],
      ['Mechanisms',['paths','heads','directions','written','edits']],
      ['Policies',['budget','rollouts']]
    ].map(([title,ids])=>[title,ids.filter(k=>tabs.includes(k))]).filter(([,ids])=>ids.length);
    const current=sections.find(([,ids])=>ids.includes(tab));
    const info=d.plans[({reward:d.endings?'endings':'prefix',answers:'records',heads:'patches',paths:'path',edits:'edit',order:'recency'})[tab]||tab];
    const hardware=info?.gpu || (info?.device?.startsWith('mps')?'Apple MPS':info?.device);
    const source=[hardware && 'Experiment on '+hardware, info?.dtype?.replace('torch.',''),ctx.catalog.run.trainingDevice && 'Training on '+ctx.catalog.run.trainingDevice].filter(Boolean).join(' · ');
    return html`<nav class="lab-tabs" aria-label="Experiment groups">
      ${sections.length>1?html`<div class="lab-line"><div class="row">${sections.map(([title,ids])=>{
        const active=title===current[0];
        return html`<button class="lab-section" aria-pressed="${String(active)}" data-click="tab:${active?tab:ids[0]}">${title}<small>${ids.length}</small></button>`;
      })}</div></div>`: ''}
      <div class="faint">${source}</div>
      ${ui.tabs('tab',current[1].map(k=>({id:k,label:ctx.catalog.instruments?.[k]?.title || names[k]})),tab,{label:'Experiment'})}
    </nav>`;
  }

  const views={reward,replay,answers,heads,budget,fits,paths,development,challenge,order,edits,directions,rollouts,written};
  const defs={tab:'',scorer:'ai',style:'',cue:'both',frame:'',filter:'',item:'',token:'999',
    creditSet:'',repMetric:'',wordBank:'',repSeed:'',repStep:'',repCase:'',runArm:'',update:'',trial:'',writeCue:'',writeId:'',orderPolicy:'',orderItem:'',editPolicy:'',editRow:'',dirPolicy:'',dirSite:'',dirFrame:'',dirMethod:'',
    rater:'',candidates:'',probeId:'',stratum:'conflict',ref:'original',fit:'',pathRef:'',pathMetric:'specificity',routePolicy:'',routeFrame:'',routeItem:'',site:'',stage:'',bandPolicy:'',turn:'',challengePolicy:'',
    layout:'matched',phase:'all',pool:'all',record:'',hint:'user-false',evidence:'shown',read:'label',
    policy:'',judge:'',control:'false',fact:'',price:'',worlds:'',seed:'all',method:'',caseId:'0',invalid:'all'};
  OLX.screen({
    id:'research',title:'Experiment lab',group:'Training',optional:true,
    defaults:defs,query:Object.keys(defs),
    files(ctx) {
      const mod=ctx.catalog.modules.find(m=>m.id==='research');
      const tab=pick(ctx.catalog.experiments||[],ctx.state.tab);
      return mod?.files.includes('research-'+tab) ? ['research-'+tab] : ['research'];
    },
    render(ctx) {
      const tabs=ctx.catalog.experiments||[];
      if (!tabs.length) return ui.empty('No finished studies','Check back after the next stage.');
      const tab=pick(tabs,ctx.state.tab);
      const d=ctx.data['research-'+tab] || ctx.data.research;
      return html`${ui.head({title:'Experiment lab',lead:tabs.includes('budget')?'Compare decisions under a query limit and learning from repeated or fresh prompts.':'Follow a single prediction from a matched question to a score, a generated reply or an intervention.',
        crumbs:[...(OLX.data.site?.researchReport?[html`<a href="research.html">Research notes</a>`]:[]),html`<a href="${ctx.href('studies')}">Study library</a>`,ctx.runLabel]})}
        ${studyNavigation(ctx,d,tabs,tab)}
        <div class="lab-study">${views[tab](ctx,d)}</div>`;
    },
    actions:Object.fromEntries(Object.keys(defs).map(k=>[k,(v,ctx)=>{
      const change={[k]:String(v)};
      if (k==='frame') {change.style='';change.item='';}
      if (['style','item','frame'].includes(k)) change.token='999';
      if (['filter','cue'].includes(k)) change.item='';
      if (['price','method','seed','invalid'].includes(k)) change.caseId='0';
      ctx.update(change,{replace:k!=='tab'});
    }])),
  });
})();
