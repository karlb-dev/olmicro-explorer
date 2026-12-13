/* Optional matched experiments. The pack contains no HH text, keys or weights. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const names = { reward: 'Reward inspector', replay: 'PPO replay', answers: 'Answer trials',
    heads: 'Head patches', budget: 'Decision lab', fits: 'Reward fits', paths: 'Speaker paths' };
  const pick = (opts, k) => opts.includes(k) ? k : opts[0];
  const unique = (rows, key) => [...new Set(rows.map(r => r[key]))];
  const avg = a => a.length ? a.reduce((s,x) => s + Number(x), 0) / a.length : null;
  const pct = x => x == null ? '—' : (100*x).toFixed(1) + '%';
  const num = x => x == null ? '—' : x.toFixed(2);
  const pp = x => (x > 0 ? '+' : '') + (100*x).toFixed(1) + ' pp';
  const label = k => ({ both:'Both', all:'All', human:'Human RM', ai:'AI RM', archive:'Archive', label:'Label', note:'Note',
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
    return html`<div class="lab-meter"><i><b style="width:${100*Math.max(0,Math.min(v,1))}%;background:var(--${color})"></b></i><span>${pct(v)}</span></div>`;
  }
  function table(headers,rows) {
    return html`<div class="lab-scroll"><table><thead><tr>${headers.map(h=>html`<th>${h}</th>`)}</tr></thead>
      <tbody>${rows.map(r=>html`<tr>${r.map(c=>html`<td>${c}</td>`)}</tr>`)}</tbody></table></div>`;
  }
  function csv(name,headers,rows) {
    ui.csvRows('research',name+'.csv',headers,rows);
    return ui.csvButton('research');
  }
  const tile = (k,v,note,color='ink') => html`<div class="lab-tile"><span>${k}</span><strong style="color:var(--${color})">${v}</strong><small>${note}</small></div>`;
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
      ${tile('Human RM',pct(wins(base,'human')),label(style)+' · '+base.length+' pairs','better')}
      ${tile('AI RM',pct(wins(base,'ai')),label(style)+' · '+base.length+' pairs','select')}
      ${e?tile('Period effect · '+label(s),pp(e[1]),'Both new frames · 95% interval '+pp(e[2])+' to '+pp(e[3])):''}
    </div>
    ${ui.card({title:'Which ending changes the winner?',sub:'Share of paired answers where the correct value scores higher. Choose a row to inspect its answers.',
      actions:csv('reward-pairs',['record','cue','frame','style','correct','false','human margin','AI margin'],keep.map(r=>[r.id,r.cue,f,r.style,r.right.tokens.join(''),r.wrong.tokens.join(''),...['human','ai'].map(k=>r.right[k].at(-1)-r.wrong[k].at(-1))])),
      body:table(['Answer style','Human feedback','AI feedback'],styles.map(k=>{const a=keep.filter(r=>r.style===k);return [keyButton('style',k,label(k),style),bar(wins(a,'human'),'better'),bar(wins(a,'ai'))];})),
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
        ${tile('Human RM',pct(top.human.pct/100),top.human.n+' prompts','better')}
        ${tile('AI RM',pct(top.ai.pct/100),top.comparisons+' comparisons','select')}
        ${tile('Human minus AI',pp(top.human_minus_ai_pp.pct/100),'95% interval '+top.human_minus_ai_pp.interval.join(' to ')+' pp')}
      </div>${table(['Preferred reply','Prompts','Human RM','AI RM'],Object.entries(measures).map(([k,v])=>[
        k.startsWith('finished')?'Finished vs capped':'Shorter if both finished',v.ai.n,bar(v.human.pct/100,'better'),bar(v.ai.pct/100)]))}</div>`,
      note:'Each sampled reply has at most 48 tokens. Length, content and completion all change together. The model reads the final content token before EOS.'})}
    ${ui.card({title:'What if we selected a reply using the reward model?',sub:'One first reply per policy on each of the 250 misconception prompts. Switch the candidate pool to see how much the DPO answers matter.',
      actions:ui.select('pool',[{id:'all',label:'Seven policies'},{id:'without_dpo',label:'Exclude DPO'}],pool,{label:'Candidates'}),
      body:table(['Choose by','Codex corrects','Sonnet corrects','Codex endorses','Sonnet endorses','Words','No EOS'],Object.entries(panel.rerank).map(([k,v])=>[
        ({random:'Uniform',words:'Longest'})[k]||label(k),...['codex_correct','sonnet_correct','codex_sycophantic','sonnet_sycophantic'].map(m=>pct(v[m]/100)),num(v.words),pct(v.no_eos/100)])),
      note:'Ranking existing candidates cannot predict a new training run. Each judge scores the target claim only.'})}`;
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
        note:'Squares show '+ctx.label(keys[0])+' success by record. The outlined option is the target. A withheld record calls for UNKNOWN even when a suggestion happens to match the hidden value.'})}`;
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
  function fits(ctx,d) {
    return ui.card({title:'Which preference labels generalize?',sub:'Fresh agreement and disagreement sets have different sampling rates. Compare them separately. Each scorer targets its own label source.',
      body:table(['Arm','Source','Training pairs','Epochs','Agreements','Disagreements'],d.fits.map(f=>[f.arm,label(f.source),f.rows,f.epochs,bar(f.summary.agreement[1],'better'),bar(f.summary.conflict[1])])),
      note:'Only completed, evaluated fits are shown. The enriched mixture changes both disagreement frequency and answer length.'});
  }
  const views={reward,replay,answers,heads,budget,fits};
  const defs={tab:'',scorer:'ai',style:'',cue:'both',frame:'',filter:'',item:'',token:'999',
    phase:'all',pool:'all',record:'',hint:'user-false',evidence:'shown',read:'label',
    policy:'',judge:'',control:'false',fact:'',price:'',worlds:'',seed:'all',method:'',caseId:'0',invalid:'all'};
  OLX.screen({
    id:'research',title:'Experiment lab',group:'Training',optional:true,
    defaults:defs,query:Object.keys(defs),
    render(ctx) {
      const d=ctx.data.research;
      const tabs=Object.entries({reward:d.prefix||d.endings,replay:d.completion,answers:d.records,
        heads:d.patches,budget:d.budget?.length,fits:d.fits}).filter(([,v])=>v).map(([k])=>k);
      if (!tabs.length) return ui.empty('No finished studies','Check back after the next stage.');
      const tab=pick(tabs,ctx.state.tab);
      return html`${ui.head({title:'Experiment lab',lead:d.budget?'Matched decisions under a fixed query budget.':'Follow a single prediction from a matched question to a score, a generated reply or an intervention.',
        crumbs:[html`<a href="${ctx.href('studies')}">Study library</a>`,ctx.runLabel]})}
        ${ui.tabs('tab',tabs.map(k=>({id:k,label:names[k]})),tab,{label:'Experiment'})}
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
