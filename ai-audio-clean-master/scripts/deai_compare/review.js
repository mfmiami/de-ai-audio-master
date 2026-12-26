const $=id=>document.getElementById(id);
const data=JSON.parse($('data').textContent);
const {shootout,groups}=data;
const labels={loudness:'Level',drums:'Drum impact',vocals:'Vocal detail',width:'Stereo width'};
const section=g=>g.focus[0].toUpperCase()+g.focus.slice(1);
function clock(seconds){
  const ms=Math.round(seconds*100);
  const two=n=>String(n).padStart(2,'0');
  return Math.floor(ms/6000)+':'+two(Math.floor(ms/100)%60)+'.'+two(ms%100);
}
function button(text,action,sub){
  const b=document.createElement('button');
  b.textContent=text;
  b.onclick=action;
  if(sub){
    const s=document.createElement('small');s.textContent=sub;b.append(s);
  }
  return b;
}
function shuffle(items){
  const out=items.slice(),b=new Uint8Array(1);
  for(let i=out.length;i>1;i--){
    do{crypto.getRandomValues(b)}while(b[0]>=256-256%i);
    const j=b[0]%i;
    [out[i-1],out[j]]=[out[j],out[i-1]];
  }
  return out;
}
// Share the same adequately populated readings across all three candidates.
// Votes take priority. Typical change breaks close votes only with clear evidence.
function rank(votes){
  const common=[];
  for(const group of groups)for(const [kind,min] of Object.entries(data.minimum)){
    const ms=group.items.map(t=>t.metrics[kind]);
    if(ms.every(m=>m.count>=min&&Number.isFinite(m.db)))common.push(ms.map(m=>m.db));
  }
  const rows=groups[0].items.map(({name,version},i)=>{
    const items=groups.map(g=>g.items[i]);
    const v=common.map(c=>c[i]).sort((a,b)=>a-b);
    const typical=v.length?(v[v.length>>1]+v[(v.length-1)>>1])/2:null;
    const ok=items.every(t=>!t.clips&&Number.isFinite(t.peak)&&t.peak<=0&&Number.isFinite(t.lufs));
    return {name,version,ok,typical,peak:Math.max(...items.map(t=>t.peak)),tip:items.find(t=>t.tip)?.tip,
            votes:votes.filter(r=>r.pick?.version===version).length};
  });
  const eligible=rows.filter(r=>r.ok);
  const high=Math.max(...eligible.map(r=>r.votes));
  const tied=eligible.filter(r=>r.votes===high).sort((a,b)=>a.typical-b.typical);
  let choice=tied[0],why='Your votes decided this comparison.';
  if(!choice)why='Check the peak levels before choosing a preset.';
  else if(tied.length===1&&!high)why='Only one preset passed the preview peak checks.';
  else if(tied.length>1){
    if(common.length>=2&&tied[1].typical-choice.typical>=.05-1e-10){
      why='Votes tied. This preset had the smallest typical change from the original across the shared measurements.';
    }else{
      choice=tied.find(t=>t.version===data.suggested);
      why=choice?'Votes tied and measurements were close or limited. This is the original import suggestion.':
        'No clear preference. Choose a preset or try another round.';
    }
  }
  return {rows,choice,why};
}
let group,order=[],index=0,heard,interval,matched=true,loop=true,votes=[];
const entries=groups.flatMap(g=>g.items.map(track=>{
  const audio=track.audio=new Audio();
  audio.preload='metadata';
  audio.onerror=()=>{if(order.includes(track))fail()};
  audio.src=track.url;
  return {audio,track};
}));
const resumeMonitor=linkPlayback(entries);
function fail(){
  $('notice').textContent='Cannot play this sample. Keep all the local WAVs beside this page.';
}
function current(){return order[index].audio}
function play(){
  resumeMonitor();
  const a=current();
  if(a.ended)a.currentTime=0;
  a.play().catch(e=>{if(e.name!=='AbortError'&&current()===a)fail()});
}
function toggle(){current().paused?play():current().pause()}
function select(i,listen=false){
  const prev=current(),pos=prev.currentTime,playing=!prev.paused;
  if(i!==index){
    prev.pause();index=i;
    current().currentTime=pos;
  }
  if(listen||playing)play();
  [...$('samples').children].forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)));
}
function levels(){
  const target=Math.min(...order.map(t=>t.lufs));
  for(const t of order)t.audio.volume=matched?10**((target-t.lufs)/20):1;
  $('match').setAttribute('aria-pressed',String(matched));
}
function step(){
  const a=current(),at=a.currentTime;
  $('seek').value=at;
  $('clock').value=clock(group.start+at)+' / '+clock(group.start+group.duration);
  $('play').textContent=a.paused?'Play':'Pause';
  if(!shootout||a.paused||a.seeking||a.readyState<2||heard[index]>=5)return;
  heard[index]++;
  if(heard[index]===5){
    $('samples').children[index].classList.add('heard');
    const left=heard.filter(n=>n<5).length;
    $('voteHint').textContent=left?'Listen to '+left+' more '+(left===1?'sample':'samples')+' before voting.':'Which sample would you keep?';
    if(!left)for(const b of $('picks').children)b.disabled=false;
  }
}
function begin(i){
  clearInterval(interval);
  if(order.length)current().pause();
  group=groups[i];index=0;
  order=shootout?shuffle(group.items):group.items;
  for(const t of order){t.audio.currentTime=0;t.audio.loop=loop}
  heard=order.map(()=>0);
  $('compare').hidden=false;$('notice').textContent='';
  $('counter').textContent=(i+1)+' of '+groups.length;
  $('passage').textContent=(shootout?'':group.name+' · ')+section(group)+' · '+
    clock(group.start)+' – '+clock(group.start+group.duration);
  $('seek').max=group.duration;
  $('samples').replaceChildren(...order.map((t,j)=>button(shootout?'Sample '+(j+1):['Preview','Final'][j],
    ()=>select(j,true),shootout?null:t.lufs.toFixed(2)+' LUFS')));
  if(shootout){
    $('voteHint').textContent='Listen to all three samples to unlock voting.';
    const picks=['Prefer 1','Prefer 2','Prefer 3','No preference'].map((s,k)=>button(s,()=>vote(k)));
    for(const b of picks)b.disabled=true;
    $('picks').replaceChildren(...picks);
  }else{
    [...$('list').children].forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)));
    $('jump').replaceChildren(...group.cues.map(c=>button(labels[c.kind]+' · '+clock(c.song_seconds),
      ()=>{current().currentTime=Math.max(0,c.time-2);play()})));
  }
  levels();select(0);step();interval=setInterval(step,100);
}
function vote(k){
  if(heard.some(n=>n<5))return;
  current().pause();
  votes.push({order,pick:order[k]||null});
  if(votes.length<groups.length){
    begin(votes.length);$('passage').focus();return;
  }
  clearInterval(interval);
  $('compare').hidden=true;$('results').hidden=false;
  const {rows,choice,why}=rank(votes);
  $('resultHeadline').textContent=choice?'Suggested preset · '+choice.name:'No clear winner';
  $('reason').textContent=why+' You can choose any eligible preset.';
  $('history').replaceChildren(...votes.map(({order,pick},j)=>{
    const p=document.createElement('p');
    p.textContent=section(groups[j])+' · '+order.map((t,i)=>(i+1)+' '+t.name+(t===pick?' ✓':'')).join(' · ')+
      (pick?'':' · No preference');
    return p;
  }));
  function choose(row){
    [...$('choices').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(rows[i]===row)));
    $('next').hidden=!row?.ok;
    $('args').textContent=row?.ok?'--mode full --fidelity '+(row.version===101?'rap':row.version)+
      ' --bpm '+data.bpm+' --check-preview "PATH_TO_SHOOTOUT"':'';
    $('quality').textContent=row?row.name+' · Highest preview peak '+row.peak.toFixed(2)+' dBTP. '+
      (row.ok?(row.tip||'Listen to the full export before deciding.'):'Check the levels first.'):'';
  }
  $('choices').replaceChildren(...rows.map(r=>button(r.name,()=>choose(r),
    r.ok?r.votes+(r.votes===1?' vote':' votes'):'Check peaks')));
  choose(choice);
  $('resultHeadline').focus();
}
function reading(k,n){
  if(n==null)return '—';
  const unit=k==='loudness'?' LU':' dB',limit=data.limits[k],a=Math.abs(n);
  if(a>0&&a<.005)return (k==='loudness'?(n<0?'↓ ':'↑ '):'')+'<0.01'+unit;
  if(a<limit-1e-8&&Number(a.toFixed(2))===limit)return (k==='loudness'?(n<0?'↓ ':'↑ '):'')+'<'+limit+unit;
  return (k==='loudness'&&n>0?'+':'')+n.toFixed(2)+unit;
}
function showChecks(){
  // Browsers can ignore download on a link to a neighboring file: URL.
  // Use exactly the UTF-8 report written by the CLI, local to this page.
  $('checksDownload').href=URL.createObjectURL(new Blob([data.measurements],{type:'application/json'}));
  $('measurements').hidden=false;
  const marked=groups.filter(g=>g.flags.length).length;
  const limited=groups.filter(g=>g.limited.length).length;
  $('counts').textContent=marked+' of '+groups.length+' comparisons flagged for listening. '+
    (limited?limited+' with limited readings.':'');
  const l=data.limits;
  $('limits').textContent='Review changes of '+l.loudness+' LU in level, '+l.drums+
    ' dB in drum impact or vocal detail, or '+l.width+
    ' dB in stereo width. A dash means fewer than three usable events or six stereo windows. These thresholds are listening cues.';
  for(const [i,g] of groups.entries()){
    const b=button('',()=>{begin(i);$('passage').focus()});
    const title=document.createElement('b'),time=document.createElement('small');
    title.textContent=g.name+' · '+section(g);
    time.textContent=clock(g.start)+' · '+(g.flags.length?'Review':g.limited.length?'Limited':'Within limits');
    time.className=g.flags.length?'flag':g.limited.length?'':'ok';
    title.append(time);b.append(title);
    for(const [k,n] of Object.entries(g.readings)){
      const cell=document.createElement('span'),key=document.createElement('small');
      key.textContent=labels[k];cell.append(key,reading(k,n));
      if(g.flags.includes(k))cell.className='flag';
      if(k!=='loudness')cell.title=g.counts[k]+' usable observations';
      b.append(cell);
    }
    $('list').append(b);
  }
}
$('play').onclick=toggle;
$('seek').oninput=()=>{current().currentTime=Number($('seek').value)};
$('match').onclick=()=>{matched=!matched;levels()};
$('repeat').onclick=()=>{
  loop=!loop;for(const t of order)t.audio.loop=loop;
  $('repeat').setAttribute('aria-pressed',String(loop));
};
$('again').onclick=()=>{
  votes=[];$('results').hidden=true;$('history').replaceChildren();begin(0);$('passage').focus();
};
document.addEventListener('keydown',e=>{
  if($('compare').hidden||e.ctrlKey||e.metaKey||e.altKey||e.repeat||
    e.target.tagName==='SELECT'||e.target.type==='file')return;
  if(e.key===' '&&e.target.tagName!=='BUTTON')toggle();
  else if(e.key.toLowerCase()==='x')select((index+1)%order.length,true);
  else if(/^[123]$/.test(e.key)&&Number(e.key)<=order.length)select(Number(e.key)-1,true);
  else return;
  e.preventDefault();
});
$('heading').textContent=shootout?'Smart Preset Shootout':'Preview to final';
$('vote').hidden=!shootout;$('match').hidden=shootout;
$('prompt').textContent=shootout?
  'Press 1, 2 or 3 to listen at the same position. Levels are matched. The order changes independently for each passage.':
  'Switch with 1, 2 or X. Turn off Match levels to hear the loudness difference. Select a cue to hear it in context.';
$('privacy').textContent=shootout?
  data.bpm+' BPM · Detail off. Votes stay in this tab until you restart or reload. Only your CLI command creates a full render.':
  'These are short copies from the printed WAVs. Use the full 24-bit WAV in the parent folder for delivery.';
if(!shootout)showChecks();
begin(0);
