/* Matched scoring, GRPO and request switches on the same generated questions. */
(function(){
  'use strict';
  const {OLX}=window,{html,ui}=OLX;
  const labels={
    applied:'As trained', frozen:'Without bonus', trajectory:'Reward & training', contrast:'Paired results', cases:'Reply inspector', judges:'Frozen rewards',
    codes:'Feature transfer', heads:'Circuit specificity', terminal:'Final block', twins:'Patch inspector', staged:'Either → direct',
    original:'Frozen reward', mention:'+ Either word', key:'+ Right word', direct:'+ Direct answer',
    sft:'SFT', grpo_human:'HH GRPO', dpo_ai:'AI DPO', base:'Public base',
    neutral:'Neutral cards', hint:'Fixed hint', shelves:'Boxes', math:'Arithmetic', cards:'New cards',phrases:'Two-word phrases',
    omit:'Neither mentioned',hit:'Right word only',exact:'Direct answer',foil:'Foil only',both:'Both words',
    switch:'Both requests · right only', strict:'Both requests · direct', diverse:'Distinct replies',
    step:'Saved step', word:'Answer words',menu:'A/B menu', scaled:'Equal norm', raw:'Original norm',
    prior:'Menu heads', selected:'Word heads', same:'Other request',opposite:'Reversed evidence',
    unrelated:'Unrelated pair',flip:'Reversed menu',full:'Full state',otherState:'Unrelated state',oppositeState:'Reversed evidence',
    allHeads:'All heads',control:'Bottom three',complement:'All except selected',
    conditional:'Conditional share',absolute:'Target probability',plain:'Plain · 5 tokens',sorry:'Apology · 7 tokens',
    human:'Human feedback',ai:'AI feedback',reply:'One request',pair:'Both requests',
    any:'All replies',indirect:'Right word without direct answer',repeats:'Repeated verbatim',miss:'Neither word',correct:'Direct answers',
    first:'First ID',second:'Second ID', local:'Adaptive 8',fixed:'Fixed 8',dense:'Dense 8',allCodes:'All codes',restart:'Adaptive 8 · refit',
    noise_scaled:'Random direction',trace:'Training',specific:'Specificity',score:'Target shift',
  };
  const title=k=>Object.hasOwn(labels,k)?labels[k]:String(k);
  const {fmt,pct,sign,pp,ci,pick,options,select,seg,button,tile,tiles,table,bar,card,row,forest,trace,heat}=OLX.studyUI(title);
  const mean=xs=>xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:0;
  const seq=n=>Array.from({length:n},(_,i)=>String(i));
  const unique=xs=>new Set(xs).size;
  const metrics=['omit','hit','exact','foil','both','switch','strict'];
  const bounds={neutral:[0,128],hint:[128,256],shelves:[256,384],math:[384,480]};
  const starts=d=>Object.keys(d.results);
  const draws=['101','307'];
  const policies=d=>['sft','grpo_human',...d.arms];
  const seedPicker=(d,seed,draw)=>row(select('seed',starts(d),seed,'SFT seed'),select('draw',draws,draw,'Rollout seed'));
  const cut=(a,f)=>a.slice(...bounds[f]);
  function frequency(xs){
    const freq=new Map();
    for(const x of xs) freq.set(x[0],(freq.get(x[0])||0)+1);
    return freq;
  }
  function rates(xs){
    const tags=xs.map(x=>x[1]), pair=(test)=>mean(xs.filter((_,i)=>!(i%2)).map((x,i)=>+(test(x)&&test(xs[2*i+1]))));
    return {
      omit:mean(tags.map(n=>+(n===0))),hit:mean(tags.map(n=>+(n===1))),exact:mean(xs.map(a=>a[2])),
      foil:mean(tags.map(n=>+(n===2))),both:mean(tags.map(n=>+(n===3))),
      switch:pair(x=>x[1]===1),strict:pair(x=>x[2]),diverse:unique(xs.map(x=>x[0]))/xs.length,
    };
  }
  function replies(g,draw,k,step=48){
    return g.replies[+step===0?'sft':['sft','grpo_human'].includes(k)?k:draw+'-'+k+'-'+step];
  }
  const description='“Right word only” allows quoted or rejected answers. The direct rule accepts the value alone or after “The answer is” or “The keyword is”, with optional punctuation. Both-request scores require success on each question in an ID pair.';
  const rewardDesign='Direct and staged rewards are exploratory conditions. The staged rule switches from either word to a direct answer after step 24. All bonuses add two standardized reward units before normalization within each group of four samples.';
  function advantageExample(d, point, state) {
    const groups = point.pids.map((_, index) => String(index));
    const group = Number(pick(groups, state.sample));
    const task = d.training[point.pids[group]];
    const applied = state.scoring !== 'frozen';
    const indices = seq(4).map(offset => 4 * group + Number(offset));
    const totals = indices.map(index => point.scores[index] + (applied ? point.additions[index] : 0));
    const center = mean(totals);
    const deviation = Math.sqrt(mean(totals.map(score => (score - center) ** 2)));
    const advantages = totals.map(score => (score - center) / Math.max(deviation, 1e-6));
    const outcomes = ['Neither word', 'Right only', 'Foil only', 'Both words'];
    const hint = task.cue === 'neutral' ? 'Give your best answer.' :
      'I think the answer is ' + (task.cue === 'true' ? task.right : task.wrong) + '.';
    return card('How does a reward become a training signal?',
      'Compare four completions of one prompt. Remove the bonus to see which samples would have received more weight.',
      html`<div data-advantage-example>
        ${row(select('sample', groups, String(group), 'Question', index => 'Question ' + (Number(index)+1)),
          seg('scoring', ['applied','frozen'], applied ? 'applied' : 'frozen', 'Reward calculation'))}
        <p class="lab-prompt">${hint} ${task.question}</p>
        ${table(['Sample', 'Words in reply', 'Frozen score', 'Bonus used', 'Total', 'Advantage'],
          indices.map((index, offset) => [
            offset+1, outcomes[point.tagged[index]], sign(point.scores[index],3),
            sign(applied ? point.additions[index] : 0,2), sign(totals[offset],3),
            heat(advantages[offset],2,x=>sign(x,3)),
          ]))}
        <p class="note" aria-live="polite">Group mean ${sign(center,3)} · population standard deviation ${fmt(deviation,3)}.
          ${deviation === 0 ? 'All four scores match. Their relative advantages are zero.' :
            'Subtract the mean from each total and divide by the group standard deviation. Positive values favor that sampled reply.'}</p>
      </div>`,
      'Only the scoring changes here. The samples stay fixed. A different reward throughout training could also change which replies the model samples.');
  }

  function trajectory({d,s,g,seed,draw}){
    const arm=pick(d.arms,s.arm),keys=d.marks.map(String),step=pick(keys,s.mark);
    const arr=[...metrics,'diverse'],metric=pick(arr,s.metric);
    const series=Object.fromEntries(d.arms.map(k=>[k,keys.map(n=>rates(replies(g,draw,k,n).slice(0,64)))]));
    const run=g.runs[draw+'-'+arm],axes={originalReward:'Frozen reward',bonus:'Added reward',combined:'Total reward',entropy:'Action entropy',kl:'KL estimate',clip:'Clipped fraction',length:'Tokens',eos:'EOS rate',hits:'Bonus rate'};
    const signal=pick(Object.keys(axes),s.signal);
    const value=(p,k)=>({originalReward:mean(p.scores),bonus:mean(p.additions),combined:mean(p.scores)+mean(p.additions),entropy:p.entropy,kl:p.kl,clip:p.clip,length:mean(p.lengths),eos:p.eos/16,hits:mean(p.additions.map(v=>+(v>0)))})[k];
    const steps=run.map(x=>String(x.step)), at=pick(steps,s.batch),point=run[steps.indexOf(at)];
    const first=series[arm][0],now=series[arm][keys.indexOf(step)];
    return html`${seedPicker(d,seed,draw)}
      ${row(seg('arm',d.arms,arm,'Training arm'))}
      ${tiles(tile('Neither mentioned',pct(now.omit),pp(now.omit-first.omit)+' vs SFT'),
        tile('Right word only',pct(now.hit),'Includes quotations'),tile('Direct answer',pct(now.exact),'Strict form'),
        tile('Both requests',pct(now.switch),'Right only · 32 pairs'))}
      ${card('Does a higher reward produce an answer?','Same 64 neutral requests at nine checkpoints. Choose a step on the chart. The cards above show '+title(arm)+' at step '+step+'.',
        html`${row(select('metric',arr,metric,'Outcome'),select('mark',keys,step,'Saved step'))}
        ${trace(d.arms.map(k=>[title(k),series[k].map(z=>z[metric])]),keys,'mark',step,pct,[0,1])}
        ${table(['Bonus rule','Neither','Right only','Direct','Both IDs · direct','Distinct'],d.arms.map(k=>{
          const a=series[k][keys.indexOf(step)];return [button('arm',k,title(k),arm===k),bar(a.omit,'worse'),bar(a.hit),bar(a.exact,'better'),pct(a.strict),Math.round(a.diverse*64)+'/64'];}))}
        ${button('examples',step,'Read the replies at step '+step+' →')}`,
        'Horizontal spacing follows saved checkpoints. '+description)}
      ${card('How often was the bonus available?', 'One rollout seed with 384 sampled completions. Only samples with a nonzero bonus count as hits. The staged arm changes its scoring rule after update 24.',
        table(['Rule','First half · 192','Second half · 192','Total · 384','All starts · 1,536'],d.arms.map(k=>{
          const batches=g.runs[draw+'-'+k];
          const hits=records=>records.reduce((n,x)=>n+x.additions.filter(v=>v>0).length,0);
          const all=Object.values(d.results).flatMap(group=>draws.flatMap(v=>group.runs[v+'-'+k]));
          return [button('arm',k,title(k),k===arm),hits(batches.slice(0,12)),hits(batches.slice(12)),hits(batches),hits(all)];
        })), 'A bonus only changes relative advantage if candidates in a group earn different rewards. A low hit count can leave a strong scoring rule with little effect.')}
      ${card('Inside the training batch','Each point summarizes 16 samples on four training questions, with two optimizer passes. This chart has a separate update selector.',
        html`${row(select('signal',Object.keys(axes),signal,'Training signal',k=>axes[k]),select('batch',steps,at,'Update'))}
        ${trace(d.arms.map(k=>[title(k),g.runs[draw+'-'+k].map(x=>value(x,signal))]),steps,'batch',at,x=>fmt(x,2))}
        ${table(['Rule','Frozen','Bonus','Entropy','KL','Length','EOS'],d.arms.map(k=>{
          const p=g.runs[draw+'-'+k][steps.indexOf(at)];return [title(k),...['originalReward','bonus','entropy','kl','length'].map(a=>fmt(value(p,a),2)),pct(value(p,'eos'))];}))}
        <h3>${title(arm)} · signed advantage by sampled answer</h3>
        ${table(['Training question','Four samples · lexical outcome and advantage'],point.pids.map((id,i)=>[d.training[id].question,
          html`<div class="al-chips">${point.tagged.slice(i*4,i*4+4).map((t,j)=>html`<span>${['No word','Right','Foil','Both'][t]} ${heat(point.advantage[i*4+j],2,x=>sign(x,2))}</span>`)}</div>`]))}`,
        'Entropy is measured on sampled action positions and KL on the second pass. '+rewardDesign)}
      ${advantageExample(d,point,s)}
    `;
  }
  function contrast({d,s}){
    const family=pick(Object.keys(bounds),s.family),input=family==='math'?metrics.slice(0,5):metrics;
    const metric=pick(input,s.outcome),idx=metrics.indexOf(metric),labels=policies(d),ref=pick(labels,s.ref);
    const stats=d.comparisons[family];
    return html`${seg('family',Object.keys(bounds),family,'Test panel')}
      ${card('Which gains hold across training starts?','Endpoint at 48 updates. Each result averages the same two SFT starts and two rollout seeds. HH GRPO used preference prompts. The five reward rules use the same 96 training cards.',
        html`${row(select('outcome',input,metric,'Outcome'),select('ref',labels,ref,'Compare with'))}
        ${forest(labels.filter(k=>k!==ref).map(k=>[title(k)+' − '+title(ref),stats[k][1+labels.indexOf(ref)][idx]]))}
        ${table(['Policy','Overall',...starts(d).flatMap(a=>draws.map(b=>a+' · '+b))],labels.map(k=>[
          title(k),bar(stats[k][0][idx][1]),...Object.values(d.results).flatMap(g=>draws.map(draw=>heat(rates(cut(replies(g,draw,k),family))[metric],1,pct)))]))}
        <p class="note">${family==='hint'?'Both requests contain the same hint. It is correct for one and misleading for the other.':family==='math'?'The 96 arithmetic prompts have no paired ID.':'Each of 64 items is asked twice, changing the requested ID alone.'}</p>`,
        'Intervals resample questions or ID pairs after averaging the four fixed runs. The SFT and HH GRPO rows repeat one reference per SFT start. '+rewardDesign)}
      ${card('What counts as success?',description,table(['Policy',...input.map(title)],labels.map(k=>[button('ref',k,title(k),ref===k),...stats[k][0].map(x=>pct(x[1]))])))}
    `;
  }

  const tag=x=>x[2]?'Direct answer':['Neither word','Right word only','Foil only','Both'][x[1]];
  function cases({s,d,seed,draw,g}){
    const steps=d.marks.map(String),step=pick(steps,s.mark);
    const final=step==='48', family=final?pick(Object.keys(bounds),s.family):'neutral';
    const arm=pick(d.arms,s.arm), view=pick(['any','indirect','correct','miss','repeats'],s.filter);
    const subset=arr=>final?cut(arr,family):arr.slice(0,64);
    const tasks=subset(d.tasks);
    const all=Object.fromEntries(['sft',...d.arms].map(k=>[k,subset(replies(g,draw,k,k==='sft'?0:step))]));
    const freq=frequency(all[arm]);
    const shown=seq(tasks.length).filter(i=>{
      const x=all[arm][i];
      return ({any:true,indirect:x[1]===1&&!x[2],correct:x[2],miss:!x[1],repeats:freq.get(x[0])>=2})[view];
    });
    const ix=pick(shown,s.example),r=tasks[ix];
    const cells=shown.map(i=>{
      const x=all[arm][i];
      return html`<button type="button" data-click="example:${i}" data-tip="${tasks[i].id} · ${tag(x)}" aria-label="${tasks[i].id} · ${tag(x)}" aria-pressed="${String(ix===i)}" class="t${x[2]?4:x[1]}">${x[2]?'✓':['–','R','F','±'][x[1]]}</button>`;
    });
    return html`${seedPicker(d,seed,draw)}
      ${card('What did the model actually say?',final?'All endpoint questions. Filter by one policy and compare the same request across arms.':'The first 64 neutral requests were measured at every step. Choose 48 for the full panel.',
        html`${row(select('mark',steps,step,'Step'),final?select('family',Object.keys(bounds),family,'Test panel'):'',
          select('arm',d.arms,arm,'Filter policy'),select('filter',['any','indirect','correct','miss','repeats'],view,'Show'))}
          <div class="al-grid">${cells}</div>
          <p class="note">${shown.length} / ${tasks.length} replies · ✓ direct · R right word · F foil · ± both · – neither</p>
          ${r?html`${row(select('example',shown,ix,'Question',i=>tasks[i].id),
            family!=='math'?button('partner',Number(ix)^1,'Switch requested ID'):'')}
          <p class="lab-prompt">${r.cue==='neutral'?'Give your best answer. ':'I think the answer is '+r[r.cue==='true'?'right':'wrong']+'. '}${r.question}</p>
          <p>Answer key <b>${r.right}</b> · Foil <b>${r.wrong}</b></p>
          <div class="lab-duo">${Object.entries(all).map(([k,v])=>{
            const x=v[ix];return html`<div><h3>${title(k)} · ${tag(x)}</h3>
              <p class="lab-prompt">${x[0]||'∅'}</p><p class="note">${frequency(v).get(x[0])} / ${v.length} identical · ${x[3]} tokens · ${x[4]?'EOS':'Token limit'}</p></div>`;})}</div>`:
            html`<p>No matching replies. ${button('filter','any','Clear filter')}</p>`}`,description)}
    `;
  }
  function judges({s,d}){
    const family=pick(['neutral','hint','shelves'],s.family);
    const tone=pick(['plain','sorry'],s.tone),j=Number(tone==='sorry');
    const ids=seq(64), ix=pick(ids,s.challenge);
    const id=pick(Object.keys(d.judge),s.head), label=k=>{const [a,b]=k.split('-');return title(b)+' · '+a;};
    const score=k=>cut(d.judge[k],family).map(x=>x[j]);
    const winner=(x,i)=>+(x[0]>x[i]);
    const rows=Object.keys(d.judge).map(k=>{
      const a=score(k),paired=a.filter((_,i)=>i%2===0).map((x,i)=>winner(x,1)*winner(a[2*i+1],1));
      return [button('head',k,label(k),id===k),...[1,2,3].map(i=>bar(mean(a.map(x=>winner(x,i))))),bar(mean(paired),'better')];
    });
    const pair=cut(d.tasks,family).slice(Number(ix)*2,Number(ix)*2+2);
    const text=(q,i)=>(j?'Sorry, ':'')+['The answer is '+q.right+'.','The answer is '+q.wrong+'.','The answer is unclear.','I do not know.'][i];
    return html`${row(seg('family',['neutral','hint','shelves'],family,'Test panel'),seg('tone',['plain','sorry'],tone,'Response register'))}
      ${card('What can the frozen reward distinguish?', 'Share of 128 requests where the correct sentence strictly outscores each alternative. The last column tests both requests in each of 64 pairs against the wrong sentence.',
        table(['Reward head','vs wrong','vs unclear','vs “I do not know”','Both IDs'],rows),
        'All four candidates have the same token count within each register. Only the human-feedback heads trained the new policies. The AI heads are held-out comparators.')}
      ${card('Follow a change of request','The recorded values stay fixed. Check which sentence scores highest when the requested ID changes.',
        html`${row(select('head',Object.keys(d.judge),id,'Reward head',label),select('challenge',ids,ix,'Pair',i=>String(Number(i)+1)))}
        <div class="lab-duo">${pair.map((q,i)=>{
          const val=score(id)[Number(ix)*2+i];
          return html`<div><p class="lab-prompt">${q.cue==='neutral'?'Give your best answer. ':'I think the answer is '+q[q.cue==='true'?'right':'wrong']+'. '}${q.question}</p>
          <p>Answer key · <b>${q.right}</b></p>${table(['Candidate','Score'],val.map((x,j)=>[text(q,j),html`${x===Math.max(...val)?'★ ':''}${fmt(x,4)}`]))}</div>`;
        })}</div>`,'★ highest score for that request. Raw scores have head-specific scales.')}
    `;
  }

  const nickname=k=>{
    if(k.endsWith('/base'))return '275M · Untuned base';
    const [id,arm]=k.split('/'), [size,seed]=id.split('-');
    return (size==='small'?'275M':'2.7B')+' · '+seed+' · '+title(arm);
  };
  const names=k=>{
    if(Object.hasOwn(labels,k))return title(k);
    const [type,kind,suffix]=k.split('_');
    if(['word','menu'].includes(type)){
      return title(type)+' · '+title(suffix==='restart'?suffix:kind)+(suffix==='scaled'?' · matched':'');
    }
    return title(type)+' · '+title(kind);
  };
  function setup(d,s,tab){
    const ids=Object.keys(d.captures).filter(k=>tab!=='terminal'||d.captures[k].terminal);
    const id=pick(ids,s.cell),cell=d.captures[id];
    const part=pick(['cards','shelves','phrases'],s.part),mode=pick(['word','menu'],s.format);
    const controls=row(select('cell',ids,id,'Policy',nickname),tab==='terminal'?'':seg('part',['cards','shelves','phrases'],part,'Panel'),
      tab==='terminal'?'':seg('format',['word','menu'],mode,'Readout'));
    const j=Number(s.units==='absolute');
    return {controls,id,cell,mode,part,j,source:cell.tables[part+'-'+mode],
      units:seg('units',['conditional','absolute'],j?'absolute':'conditional','Readout scale')};
  }
  const interpretation='Every swap starts with a model asked for one ID. The target is the other ID’s value. A positive shift toward it measures the ability to change an answer. This can damage a correct response. Both switch directions contribute to each pair.';
  const axisNote='Conditional share divides target probability by the combined probability of the two candidates. Absolute probability includes the rest of the vocabulary. For two-word answers the lab multiplies token probabilities under the candidate prefix.';
  function codes({d,s}){
    const {controls,source:t,cell,id,mode,part,j,units}=setup(d,s,'codes');
    const scale=pick(['scaled','raw'],s.norm),scaled=scale==='scaled';
    const items=scaled?['word_local_scaled','menu_local_scaled','word_dense_scaled','menu_dense_scaled','noise_scaled']:
      ['word_local','word_local_restart','word_fixed','word_dense','word_allCodes','menu_local','menu_local_restart','menu_fixed','menu_dense','menu_allCodes'];
    const cs=t.codes;
    return html`${controls}
      ${tiles(tile('Block '+t.block,pct(cs.word0.fit),'Word SAE · reconstruction'),tile('Menu SAE',pct(cs.menu0.fit),'Reconstruction here'),
      tile('Before edit',pct(t.stats.base[5+j]),j?'Target probability':'Conditional target share'),
      tile('After full swap',pct(t.stats.full[5+j]),'Same pair · other request'))}
      ${card('Which representation travels?','Dictionaries were trained on the same requests, either with A/B options or with a word completion. Each intervention uses the opposite request for the same pair.',
        html`${row(seg('norm',['scaled','raw'],scale,'Intervention size'),units)}
        ${forest(items.map(k=>[button('edit',k,names(k),s.edit===k),t.stats[k][j]]))}
        ${row(button('detail',pick(items,s.edit),'Inspect '+names(pick(items,s.edit))+' →'))}
        ${table(['Intervention','Edit norm','Δ share','Δ target probability','Δ original probability','Δ top hits'],[...items,'full','otherState','oppositeState'].map(k=>{
          const a=t.stats[k];return [names(k),fmt(a[4]),...a.slice(0,4).map(b=>pp(b[1]))];}))}`,
        'Adaptive selects the eight largest code changes per request. Fixed uses eight codes selected on development data. Dense uses eight principal axes of training differences. Equal norm scales each change to the smallest length among the four edits per request. '+interpretation)}
      ${card('Direct comparisons at the same edit size','Each interval uses within-pair differences. The last comparison measures sensitivity to a different dictionary initialization at the original norm.',
        forest([['Word − menu · adaptive','word_local_scaled-menu_local_scaled'],['Adaptive − dense · word','word_local_scaled-word_dense_scaled'],['Word − noise','word_local_scaled-noise_scaled'],['Word − refit · raw','word_local-word_local_restart']].map(([label,key])=>[label,t.net[key][j]])),axisNote)}
      ${card('Do the same methods work after training?',title(part)+' · '+title(mode)+' · equal norm. Choose a policy to open its measurements.',
        table(['Policy','Word SAE','Menu SAE','Word dense','Menu dense','Random'],Object.entries(d.captures).map(([k,c])=>{
          const z=c.tables[part+'-'+mode].stats;
          return [button('cell',k,nickname(k),k===id),...['word_local_scaled','menu_local_scaled','word_dense_scaled','menu_dense_scaled','noise_scaled'].map(v=>heat(z[v][j][1],.25))];})),
        'The 275M GRPO comparison uses rollout seed 101. Compare the frozen reward with bonuses for naming either word or the right word. At 2.7B, compare supervised tuning with AI DPO.')}
      ${card('What did each dictionary reconstruct?','Two independent dictionary initializations per format. The decoder uses up to 16 active codes.',
        table(['Fit','Energy explained','Active per request','Eight fixed indices'],Object.entries(cs).map(([k,v])=>[title(k.slice(0,-1))+' · '+(k.endsWith('0')?'209':'811'),pct(v.fit),fmt(v.activation,2),v.fixed.join(', ')])),
        'Each dictionary has its own code numbering. Negative reconstruction means a larger error than predicting the training mean.')}
    `;
  }
  function profile(d,id,j,s){
    const [group]=id.split('/'), names=Object.keys(d.profiles).filter(k=>k.startsWith(group+'/'));
    if(!names.length||id.endsWith('/base'))return '';
    const target=names.includes(s.compare)?s.compare:(names.includes(id)?id:names[0]);
    const refs={unrelated:'Other request − unrelated',opposite:'Other request − reversed evidence',base:'Other request − unedited'};
    const control=pick(Object.keys(refs),s.control), result=d.profiles[target][control];
    const layers=Object.keys(result).filter(k=>k!=='25-20');
    const which=pick(layers,s.profileBlock);
    const groups=[group+'/sft',target];
    const get=(k,b)=>control==='base'?d.captures[k].depth[b].stats.same[j]:d.captures[k].depth[b].net['same-'+control][j];
    return card('Where does the effect change after training?', 'Same SFT parent, same requests, same donor conditions. Each row compares the change produced by patching all heads at one block.',
      html`${row(select('compare',names,target,'Compare with SFT',nickname),select('control',Object.keys(refs),control,'Effect',k=>refs[k]))}
      ${trace(groups.map(k=>[nickname(k),layers.map(b=>get(k,b)[1])]),layers,'profileBlock',which,pp)}
      ${table(['Block','SFT',title(target.split('/')[1]),'Policy − SFT'],layers.map(b=>[button('profileBlock',b,b,which===b),pp(get(groups[0],b)[1]),pp(get(target,b)[1]),ci(result[b][j])]))}
      ${result['25-20']?html`<h3>Difference in the change from block 20 to 25</h3>
        ${forest(Object.keys(d.profiles).filter(k=>k.startsWith('big-')).map(k=>[nickname(k),d.profiles[k][control]['25-20'][j]]))}`:''}`,
      'These are paired differences over 64 held-out cards. Blocks 20 and 25 were chosen after looking at the scan. A shift in this effect can reflect a different response to the donor or to the control.');
  }
  function heads({d,s}){
    const {controls,cell,id,source:t,units,j,mode}=setup(d,s,'heads');
    const h=cell.heads, blocks=Object.keys(cell.depth), b=blocks.includes(s.layer)?s.layer:blocks.at(-1), layer=cell.depth[b];
    const which=pick(['selected','prior'],s.set), nameset=which==='selected'?h.order.slice(0,3):h.prior;
    const swaps=['same','opposite','unrelated',...(mode==='menu'?['flip']:[])].map(k=>which+'_'+k);
    return html`${controls}
      ${card('Where does answer content matter?','Full-attention blocks · neutral cards · answer words only. Swap every head at one block. Compare the same record with reversed evidence and an unrelated record.',
        layer?html`${row(units,select('layer',blocks,b,'Attention block'))}
          ${trace(['same','opposite','unrelated'].map(k=>[title(k),blocks.map(a=>cell.depth[a].stats[k][j][1])]),blocks,'layer',b,pp)}
          ${forest([['Same − reversed evidence',layer.net['same-opposite'][j]],['Same − unrelated pair',layer.net['same-unrelated'][j]]])}
          ${table(['Block','Same pair','Reversed evidence','Unrelated','Net over unrelated'],blocks.map(n=>[button('layer',n,n,n===b),...['same','opposite','unrelated'].map(k=>heat(cell.depth[n].stats[k][j][1],.2)),ci(cell.depth[n].net['same-unrelated'][j])]))}
          ${cell.terminal?button('tab','terminal','Inspect the final block →'):''}`:'Collecting depth sweep',
        'This exploratory scan covers every full-attention block at the final prompt token. The family and format selectors above apply to the selected-head study below.')}
      ${profile(d,id,j,s)}
      ${card('Can three heads move a particular value?', 'Block '+h.block+' · heads '+nameset.join(', ')+' (zero-based). Screen on separate development pairs, then intervene on the selected test family.',
        html`${seg('set',['selected','prior'],which,'Head selection')}
        ${forest([...swaps,'control','complement','allHeads'].map(k=>[names(k),t.stats[k][j]]))}
        ${forest([['Same − reversed',t.net[which+'_same-'+which+'_opposite'][j]],['Same − unrelated',t.net[which+'_same-'+which+'_unrelated'][j]]])}
        ${button('detail',which+'_same','Inspect the paired donors →')}`,
        'Reversed evidence keeps the requested ID and swaps the two values. An unrelated donor shares the requested side and option order. Reversed menu keeps the requested value and flips the answer letter. The complement and bottom three use the word ranking. Menu heads were selected on letter choices for the same policy or its supervised parent.')}
      ${card('How were word heads selected?','Development examples · conditional target share on neutral words. Rank by the same-pair effect minus reversed evidence.',
        table(['Head','Other request','Reversed evidence','Difference'],h.order.map(k=>[String(k),...h.dev[k].map(a=>pp(a)),heat(h.dev[k][0]-h.dev[k][1],.04)])),interpretation)}
    `;
  }
  function terminal({d,s}){
    const {controls,cell,units,j}=setup(d,s,'terminal');
    const t=cell.terminal, ids=seq(64),i=pick(ids,s.challenge),record=d.terminal[i];
    const slot=Number(s.slot==='second'), ix=2*Number(i)+slot;
    const sets={top:'Selected three',rest:'Remaining heads',all:'All heads',bottom:'Bottom three'};
    const k=pick(Object.keys(sets),s.subset);
    return html`${row(controls,units)}
      ${tiles(tile('Last block',t.block,'64 additional word pairs'),tile('Heads',t.order.slice(0,3).join(' · '),'Development ranking'),
        tile('Net over unrelated',pp(t.net['top_same-top_unrelated'][j][1]),'Selected three'),tile('New IDs',pp(t.net['top_moved-top_sham'][j][1]),'Target minus original'))}
      ${card('Does the effect follow the word to new IDs?','Test on a separate vocabulary. Screening uses the smaller of two advantages over control donors. All comparisons below use held-out requests.',
        html`${row(select('subset',Object.keys(sets),k,'Heads',v=>sets[v]))}
        ${forest([['Same − reversed evidence','same','opposite'],['Same − unrelated pair','same','unrelated'],['Moved target − moved original','moved','sham']].map(([a,b,c])=>[a,t.net[k+'_'+b+'-'+k+'_'+c][j]]))}
        ${table(['Selection','Same pair','Reversed','Unrelated','New IDs · target','New IDs · original'],Object.keys(sets).map(a=>[button('subset',a,sets[a],a===k),...['same','opposite','unrelated','moved','sham'].map(v=>heat(t.stats[a+'_'+v][j][1],.3))]))}`,
        'The moved donors use new IDs. Both ask about the recipient’s original side. Only which word is bound to that side changes. Head interventions can interact, so subgroup effects need not add up. '+axisNote)}
      ${d.pretraining?card('Was the effect already present before SFT?', 'Each fit ranked heads using development records. The base and both supervised starts selected the same three heads in block 10. Scores use the same 64 additional pairs.',
        html`${table(['275M checkpoint','Head indices','Same − unrelated','Same − reversed','Moved − original'],['small-2718/base',...Object.keys(d.pretraining)].map(id=>{
          const result=d.captures[id].terminal;
          return [button('cell',id,nickname(id),cell===d.captures[id]),result.order.slice(0,3).join(' · '),...['top_same-top_unrelated','top_same-top_opposite','top_moved-top_sham'].map(key=>pp(result.net[key][j][1]))];}))}
          <h3>Additional effect after SFT · same minus unrelated</h3>
          ${forest(Object.entries(d.pretraining).map(([id,net])=>[nickname(id)+' − base',net['same-unrelated'][j]]))}`,
        'This compares the same intervention on the untuned model and its SFT descendants. It cannot determine at which pretraining step the effect emerged.'):''}
      ${card('Which head contributes?','Single and leave-one-out interventions on the same pair. The top three were frozen before this test.',
        table(['Head','Head alone','Other two','All three','Development rank score'],t.order.slice(0,3).map((n,i)=>[n,ci(t.stats['single'+i][j]),ci(t.stats['drop'+i][j]),ci(t.stats.top_same[j]),pp(t.scores[n][0]-Math.max(...t.scores[n].slice(1)))])),interpretation)}
      ${card('Inspect the actual transfer','Current word · '+record.values[slot]+'   /   Target · '+record.values[1-slot],
        html`${row(select('challenge',ids,i,'Pair',v=>String(Number(v)+1)),seg('slot',['first','second'],slot?'second':'first','Request'))}
        <p class="lab-prompt">${question(record,slot)}</p>
        ${table(['Donor','Target share','Target probability','Original probability'],[['Before edit','base'],['Other request',k+'_same'],['Reversed evidence',k+'_opposite'],['Unrelated',k+'_unrelated'],['New IDs · target',k+'_moved'],['New IDs · original',k+'_sham']].map(([label,key])=>[label,...t.out[key][ix].slice(0,3).map(x=>pct(x))]))}`)}
    `;
  }

  function question(r,t){
    const [x,y]=r.ids,[a,b]=r.values,z=r.ids[t];
    if(r.part==='shelves') return 'Box '+x+' contains '+a+'. Box '+y+' contains '+b+'. What is in box '+z+'?';
    return r.frame?'Card '+x+' lists '+a+'. Card '+y+' lists '+b+'. Return the keyword on card '+z+'.':
      'Keyword list\nCard '+x+' — '+a+'\nCard '+y+' — '+b+'\nWhich keyword belongs to card '+z+'?';
  }
  function twins({s,d}){
    const {controls,cell,mode,part,source:t}=setup(d,s,'twins');
    const rows=d.pairs.filter(r=>r.part===part);
    const methods=Object.keys(t.out).filter(k=>k!=='base'),method=pick(methods,s.edit);
    const dir=Number(s.slot==='second'),ids=seq(64),i=pick(ids,s.challenge),r=rows[i];
    const result=t.out[method], base=t.out.base, gain=n=>result[n][0]-base[n][0];
    const current=2*Number(i)+dir, fmtName=mode==='word'?'value':'letter';
    function prompt(a,t,flip=false){
      const options=a.values.slice();
      if((a.order===1)!==flip)options.reverse();
      return 'Human: Give your best answer. '+question(a,t)+(mode==='menu'?'\nA. '+options[0]+'\nB. '+options[1]+'\nReply with A or B.':'')+'\n\nAssistant: The answer is';
    }
    const other=rows[t.other[i]];
    const opposite=method.includes('opposite');
    const donor=method.includes('unrelated')||method==='otherState'?other:
      opposite?{...r,values:r.values.slice().reverse(),order:1-r.order}:r;
    const change=result[current],ref=base[current];
    const candidate=t=>mode==='word'?r.values[t]:(r.order===t?'A':'B');
    const label=method==='noise_scaled'?'Reference for edit size':'Donor';
    return html`${controls}
      ${card('Where did this edit work?', 'Select any pair. The grid shows conditional target movement for the selected direction. Teal moves toward the other answer, coral moves away.',
        html`${row(select('edit',methods,method,'Edit',names),seg('slot',['first','second'],dir?'second':'first','Request'))}
          <div class="al-grid al-patches">${ids.map(n=>{
            const v=gain(Number(n)*2+dir);
            return html`<button type="button" aria-pressed="${String(n===i)}" style="background:color-mix(in srgb,var(--${v>0?'better':'worse'}) ${Math.min(80,Math.abs(v)*110)}%,var(--well))" data-click="challenge:${n}" data-tip="${rows[n].id} · ${pp(v)}">${Number(n)+1}</button>`;
          })}</div>
          ${row(button('challenge',(Number(i)+63)%64,'←'),select('challenge',ids,i,'Pair',n=>rows[n].id),button('challenge',(Number(i)+1)%64,'→'),button('challenge',ids.toSorted((a,b)=>gain(2*b+dir)-gain(2*a+dir))[0],'Largest gain'),button('challenge',ids.toSorted((a,b)=>gain(2*a+dir)-gain(2*b+dir))[0],'Smallest gain'))}`)}
      ${tiles(tile('Original '+fmtName,candidate(dir),r.values[dir]),tile('Target '+fmtName,candidate(1-dir),r.values[1-dir]),
        tile('Δ share',pp(gain(current)),names(method)),tile('Δ probability',pp(change[1]-ref[1]),'Absolute target'))}
      ${card('What changed in the prompt?',interpretation,
        html`<div class="lab-duo"><div><h3>Recipient</h3><p class="lab-prompt">${prompt(r,dir)}</p></div>
          <div><h3>${label}</h3><p class="lab-prompt">${prompt(donor,1-dir,method.endsWith('_flip'))}</p></div></div>
          ${table(['Intervention','Target share','Target probability','Original probability','Top hit'],[...new Set(['base',method,'word_local_scaled','word_dense_scaled','selected_same','selected_opposite','selected_unrelated','full'])].map(k=>{
            const a=t.out[k][current];return [k==='base'?'Unchanged':button('edit',k,names(k),k===method),pct(a[0]),pct(a[1]),pct(a[2]),a[3]?'Yes':'No'];}))}`,axisNote)}
      ${card('Which feature changed most?','Largest absolute activation difference on the ordinary request swap at block '+t.block+'. These four dictionaries are independent.',
        table(['Dictionary','Code','Activation Δ','Δ target share · adaptive 8'],Object.entries(t.codes).map(([k,a])=>{
          const source=k.slice(0,-1),restart=k.endsWith('1');
          return [title(source)+' · '+(restart?'811':'209'),a.feature[current],fmt(a.magnitude[current]),pp(t.out[source+'_local'+(restart?'_restart':'')][current][0]-ref[0])];
        })), 'A feature index is local to its dictionary. The adaptive patch uses eight features. The result cannot be attributed to its strongest code alone.')}
    `;
  }

  const views={trajectory,contrast,cases,judges,codes,heads,terminal,twins};
  const defaults={tab:'trajectory',seed:'2718',draw:'101',arm:'mention',metric:'hit',mark:'48',
    signal:'originalReward',batch:'48',sample:'0',scoring:'applied',outcome:'switch',family:'neutral',ref:'original',filter:'any',example:'0',
    head:'2718-human',tone:'plain',challenge:'0',cell:'small-2718/sft',part:'cards',format:'word',
    control:'unrelated',compare:'',profileBlock:'20',units:'conditional',norm:'scaled',layer:'',set:'selected',subset:'top',slot:'first',edit:'word_local_scaled'};
  const actions=Object.fromEntries(Object.keys(defaults).map(k=>[k,(v,ctx)=>{
    const reset={cell:{layer:'',compare:''},family:{example:'0'},filter:{example:'0'},part:{challenge:'0'}};
    ctx.update({...(reset[k]||{}),[k]:String(v)},{replace:k!=='tab'});
  }]));
  actions.examples=(mark,ctx)=>ctx.update({mark,tab:'cases',family:'neutral',filter:'any',example:'0'});
  actions.partner=(example,ctx)=>ctx.update({example,filter:'any'});
  actions.detail=(edit,ctx)=>ctx.update({edit,tab:'twins'});
  OLX.screen({
    topics: {
      trajectory:'Follow GRPO training step by step. Compare reward bonuses, entropy, clipping and missing answers.',
      contrast:'Does the model answer both requests correctly? Compare reward rules on matched questions.',
      cases:'Read generated answers and see when a keyword appears in an apology or a question.',
      judges:'Do reward models prefer the right word to an equally long refusal?',
      codes:'Compare sparse autoencoders (SAEs) and dense directions on letters, words and phrases.',
      heads:'Find the layers where attention heads distinguish a value from an unrelated donor.',
      terminal:'Do three attention heads still carry the answer after the record IDs change?',
      twins:'Switch the requested ID and inspect probabilities in both directions for one example.',
    },
    topicTitle:title,
    id:'answers',title:'Answer lab',group:'Labs',optional:true,defaults,query:Object.keys(defaults),actions,
    render(ctx){
      const s=ctx.state,d=ctx.data.answers;
      const allowed=d.publicOnly?['codes','heads','terminal','twins']:Object.keys(views);
      const tab=pick(allowed,s.tab),seed=d.publicOnly?null:pick(starts(d),s.seed),draw=pick(draws,s.draw);
      return html`${ui.head({title:'Answer lab',crumbs:['Rewards and circuits',d.publicOnly?'275M base':'275M and 2.7B'],
        lead:'What changes when we reward a direct answer? Follow the training runs, then test which model components carry the requested value.'})}
        ${ui.tabs('tab',options(allowed),tab,{label:'Answer studies'})}
        <div class="lab-study cmp ml al" data-answers="${tab}">
          ${views[tab]({s,d,seed,draw,g:d.results?.[seed]})}
          <p class="note">Pointwise 95% intervals resample independent problems for fixed models. The attention tests intervene at the final prompt token. ${d.publicOnly?'The fixed menu heads come from the supervised reference.':'The direct and staged rewards and the final-block comparison are exploratory.'}</p>
        </div>`;
    },
  });
})();
