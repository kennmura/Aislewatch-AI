import {$,$$,html as h,icon,action,day,hm,kind,status,pill,media,option,blank,state as s,owner,request,toast,submit,dialog,footer,confirmAction,modal,seconds} from './core.js';

import {launcher,stageLine,track} from './journey.js';
const version=e=>[e.id,e.revision,e.flow_rev,e.evidence,e.duration,e.unit_root,e.disposition,e.linked_to].join('-');
const primary=e=>!e.demo&&!e.linked_to&&(!e.unit_root||e.unit_root===e.id);
const hasProposal=e=>e.kind==='item_track'||e.kind==='pilot_review';
function unplaced(){
  // One entry per pickup, independent of whether its clip has already been reviewed.
  const paths=new Map();
  for(const e of s.db.events){
    if(primary(e)&&(e.disposition==='pending'||(hasProposal(e)&&!e.disposition&&e.stage!=='closed'&&e.status!=='dismissed'))&&!paths.has(e.id))paths.set(e.id,e);
  }
  return [...paths.values()];
}
function destination(e){
  if(!primary(e)||!['pending','basket','shelf'].includes(e.disposition))return '';
  const label={pending:'Check placement',basket:'In basket or cart',shelf:'Back on shelf'}[e.disposition];
  return `<small class="destination ${e.disposition==='pending'?'open':'placed'}">${label}</small>`;
}

export function clearFilters(){
  Object.assign(s,{camera:'',kind:'',order:'recent',filter:'',source:'',current:null});
}
function rows(openPaths){
  const events=s.tab==='unplaced'?openPaths:s.db.events;
  const list=events.filter(e=>(
    (s.tab==='all'||s.tab==='unplaced'||(s.tab==='pending')===(e.status==='pending'))&&
    (!s.camera||e.camera_id===s.camera)&&(!s.kind||s.kind===e.kind)&&
    (!s.filter||s.filter===e.status)&&(!s.source||(s.source==='sample')===e.demo)
  ));
  if(s.order==='urgent'){
    const rank={high:0,immediate:1,normal:2};
    list.sort((a,b)=>(rank[a.urgency]??3)-(rank[b.urgency]??3));
  }
  if(s.order==='oldest')list.reverse();
  if(s.order==='priority')list.sort((a,b)=>(b.priority??-1)-(a.priority??-1));
  return list;
}
function groups(events){
  let prev='';
  return events.map(e=>{
    const d=s.order==='priority'?'Review order':day(e.created_at);
    const g=prev!==d?`<h3>${d}</h3>`:'';
    prev=d;
    return `${g}<button class="event ${e.id===s.current?'current':''}" data-id="${h(e.id)}" aria-pressed="${e.id===s.current}">
      <img alt="" loading="lazy" src="${media(e,'poster')}"><span><strong>${h(kind(e.kind))}</strong><span>${h(e.camera_name)}</span>
      ${destination(e)}
      <small>${e.stage&&e.status==='pending'&&(!e.disposition||e.urgency!=='normal')?'<span class="urgency '+h(e.urgency)+'">'+h(stageLine(e))+'</span> · ':''}${hm(e.created_at)}${e.status!=='pending'?' · '+status(e.status):''}</small></span></button>`;
  }).join('');
}
export function inbox(){
  $('#content').innerHTML=`<div id="inbox"><section class="queue"><nav class="tabs" aria-label="Event status">
  ${['pending','unplaced','reviewed','all'].map(k=>`<button data-tab="${k}" aria-pressed="${k===s.tab}" class="plain ${k===s.tab?'current':''}">${status(k)}${k==='unplaced'?' <span id="unplacedCount"></span>':''}</button>`).join('')}</nav>
  ${s.tab==='unplaced'?'<p class="placement-help fine">Check each pickup for a basket placement or a return to any shelf. Reviewed clips stay here until the item is accounted for.</p>':''}
  <div class="filter"><select id="cameraFilter" aria-label="Filter by camera"></select>${action('filters','funnel','','','More filters')}</div>
  <div id="list"></div></section><section id="detail" aria-label="Event details"></section></div>`;
  $('#cameraFilter').onchange=ev=>{s.camera=ev.target.value;refreshInbox()};
  refreshInbox();
}
export function refreshInbox(){
  if(!$('#inbox'))return;
  const cams=new Map(s.db.cameras.map(c=>[c.id,c.name]));
  for (const e of s.db.events)if(!cams.has(e.camera_id))cams.set(e.camera_id,e.camera_name+' (removed)');
  if(!cams.has(s.camera))s.camera='';
  const sel=$('#cameraFilter');sel.innerHTML=option('','All cameras',s.camera)+Array.from(cams,([id,name])=>option(id,name,s.camera)).join('');
  const openPaths=unplaced();
  $('#unplacedCount').textContent='('+openPaths.length+')';
  const list=rows(openPaths);if(!list.find(e=>e.id===s.current))s.current=list[0]?.id;
  const active=!!(s.kind||s.filter||s.order!=='recent'||s.source);
  $('[data-action="filters"]').classList.toggle('tinted',active);
  const link=active||s.camera?action('clear-filter','rotate-ccw','Reset filters','small'):'';
  const more=s.db.total_events>s.db.events.length?'<p class="fine">Showing the latest 1,000 events.</p>':'';
  const empty=s.tab==='unplaced'&&!openPaths.length?
    blank('circle-check','No unplaced items in this view','New pickups appear here when their destination needs verification.'):
    blank('inbox',s.db.events.length?'No matching events':'No events yet',s.db.events.length?'Try another view or filter.':'New clips will appear here.',link);
  $('#list').innerHTML=more+(list.length?groups(list):empty);
  const e=list.find(e=>e.id===s.current);
  if(!e){
    $('#inbox').classList.remove('focused');
    const newStore=!s.db.cameras.length&&owner();
    $('#detail').innerHTML=newStore?blank('cctv','Connect your first camera','Use a local RTSP stream, or try the included shelf-test.mp4 through Import video.',action('add','plus','Add camera','dark')):blank('circle-check',s.tab==='pending'?'Queue clear':'No clip selected','Choose a different view to browse events.');
    delete $('#detail').dataset.version;
  }else if($('#detail').dataset.version!==version(e))detail(e);
}
function detail(e){
  const el=$('#detail');el.scrollTop=0;el.dataset.version=version(e);
  const isRecording=s.db.cameras.find(c=>c.id===e.camera_id&&!c.demo&&!c.live);
  const note=s.drafts.get(e.id)??e.notes;
  el.innerHTML=`<button class="plain back" data-action="back">${icon('arrow-left')} Inbox</button>
    <div class="headline"><h2>${h(kind(e.kind))}</h2>${pill(e.status)}<div class="flex"></div>${action('event-menu','ellipsis','','plain','Event options')}</div>
    <p class="meta">${h(e.camera_name)} · ${day(e.created_at)}, ${hm(e.created_at)}${isRecording?' · Video '+seconds(e.offset):''} ${destination(e)}</p>
    <div class="player">${e.demo?'<span class="sample">Test pattern · sample data</span>':''}<video controls playsinline preload="metadata" poster="${media(e,'poster')}" src="${media(e,'clip')}" aria-label="Review video, ${h(e.camera_name)}"></video></div>
    ${hasProposal(e)?'<div class="trackOverlayBar" hidden><button type="button" class="small" id="jumpPickup">Jump to pickup</button><button type="button" class="small" id="toggleTrack" aria-pressed="true">Hide outline</button><span class="fine" id="trackLabel"></span></div>':''}
    <div class="reason">${icon('scan',21)}<span class="flex">${h(e.reason)}</span>${Number.isFinite(e.clip_start)&&!e.demo&&!['interaction_ml','placement_hint','item_track','pilot_review','shelf_check'].includes(e.kind)?action('peak','focus','','plain small','Jump to peak motion'):''}</div>
    ${e.reviewer?`<p class="reviewed">${icon('history',16)} ${h(e.reviewer)} · ${day(e.reviewed_at)}, ${hm(e.reviewed_at)}</p>`:''}
    ${e.evidence==='extending'?'<p class="fine">Saving more context…</p>':e.evidence==='short'?'<p class="fine">Only the initial clip is available.</p>':''}
    ${e.kind==='pilot_review'&&isRecording?.status!=='complete'?'<p class="fine">This replay is incomplete or its source has been removed. Check the original recording before interpreting this clip.</p>':''}
    ${launcher(e)}
    ${e.status==='pending'&&(e.stage==='closed'||e.linked_to||e.unit_root)?'<p class="fine">This clip still needs a staff decision. Item history and clip reviews are separate.</p>':''}
    <textarea aria-label="Review note"  id="notes" rows="2" maxlength="2000" placeholder="Add a review note…">${h(note)}</textarea>
    <div class="decisions">${action('review-dismissed','','Dismiss')}${action('review-uncertain','','Unsure')}${action('review-flagged','flag','Flag for follow-up','red')}</div>`;
  $('#notes').oninput=ev=>s.drafts.set(e.id,ev.target.value);
  if(hasProposal(e))showProposal(e,el,$('video',el));
  $('video',el).onerror=()=>toast('Clip unavailable. Check retention and video playback support.');
}
async function showProposal(e,el,video){
  const bar=$('.trackOverlayBar',el);
  let result;
  try{result=await request('/events/'+e.id+'/journey')}catch{return}
  const path=result.proposal;
  if(!path?.points?.length||!video.isConnected)return;
  const mark=document.createElement('div');
  mark.className='productBox';
  mark.setAttribute('aria-hidden','true');
  mark.hidden=true;
  video.parentElement.append(mark);
  let enabled=true;
  bar.hidden=false;
  const inClip=path.start>=e.clip_start&&path.start<e.clip_start+e.duration;
  $('#jumpPickup',bar).hidden=!inClip;
  $('#trackLabel',bar).textContent='Item '+path.id+' · '+path.start.toFixed(1)+' s · '+(path.destination?'Check '+path.destination:'Destination open');
  function draw(){
    mark.hidden=true;
    if(!enabled||!video.isConnected)return;
    const t=video.currentTime+(e.clip_start||0);
    // Avoid drawing a box across missing observations.
    const pt=path.points.find(a=>a[0]<=t+.0001&&a[0]>t-.19999);
    if(!pt)return;
    const w=Math.min(video.clientWidth,video.clientHeight*16/9),h=w*9/16;
    const [,x,y,dx,dy]=pt;
    Object.assign(mark.style,{left:((video.clientWidth-w)/2+x*w)+'px',top:((video.clientHeight-h)/2+y*h)+'px',width:(w*dx)+'px',height:(h*dy)+'px'});
    mark.hidden=false;
  }
  $('#jumpPickup',bar).onclick=()=>{video.currentTime=Math.max(0,path.start-(e.clip_start||0));draw()};
  $('#toggleTrack',bar).onclick=ev=>{
    enabled=!enabled;
    ev.currentTarget.textContent=enabled?'Hide outline':'Show outline';
    ev.currentTarget.setAttribute('aria-pressed',String(enabled));draw();
  };
  const tick=()=>{if(!video.isConnected||video.paused)return;draw();requestAnimationFrame(tick)};
  video.addEventListener('play',tick);
  for(const key of ['seeked','timeupdate','loadedmetadata','resize','pause'])video.addEventListener(key,draw);
  draw();
  if(!video.paused)tick();
}
function filters(){
  const types=new Set([...s.db.events.map(e=>e.kind),...(s.kind?[s.kind]:[])]);
  dialog('Filter events',`<form>
    <label>Activity<select name="kind">${option('','All activity',s.kind)}${[...types].map(k=>option(k,kind(k),s.kind)).join('')}</select></label>
    ${s.tab==='pending'?'':`<label>Decision<select name="filter">${option('','All decisions',s.filter)}${['flagged','uncertain','dismissed'].map(k=>option(k,status(k),s.filter)).join('')}</select></label>`}
    <label>Source<select name="source">${option('','All sources',s.source)}${option('real','Camera and imported footage',s.source)}${option('sample','Samples only',s.source)}</select></label>
    <label>Sort by<select name="order">${option('recent','Newest first',s.order)+option('urgent','Urgent reviews first',s.order)}${option('oldest','Oldest first',s.order)}${s.db.model_trained?option('priority','Local review priority',s.order):''}</select></label>
    <footer>${action('clear-filter','','Reset')}${action('','','Apply filters','dark','','submit')}</footer>
  </form>`);
  $('form',modal).onsubmit=ev=>submit(ev,f=>{Object.assign(s,Object.fromEntries(new FormData(f)));modal.close();refreshInbox()});
}
export async function handleInbox(key,el,refresh){
  if(el.dataset.tab){
    if(el.dataset.tab==='unplaced')clearFilters();
    s.tab=el.dataset.tab;s.current=null;s.filter='';return inbox()
  }
  if(el.dataset.id){
    s.current=el.dataset.id;$('#inbox').classList.add('focused');
    $$('.event').forEach(b=>{b.classList.toggle('current',b===el);b.setAttribute('aria-pressed',String(b===el))});
    return detail(s.db.events.find(e=>e.id===s.current));
  }
  if(key==='back')return $('#inbox').classList.remove('focused');
  if(key==='filters')return filters();
  if(key==='clear-filter'){clearFilters();modal.close();return refreshInbox()}
  const e=s.db.events.find(e=>e.id===s.current);if(!e)return;
  if(key==='track')return track(e.id,refresh);
  if(key==='peak'){
    const player=$('#detail video');
    player.currentTime=Math.max(0,e.offset-e.clip_start);player.pause();return;
  }
  if(key==='event-menu'){
    return dialog('Event options',`<div class="options">
      <a class="button" href="${media(e,'clip')}" download="${e.demo?'sample-':''}event-${h(e.id)}.mp4">${icon('download')} Download clip</a>
      ${e.status!=='pending'?action('review-pending','rotate-ccw','Return to pending'):''}
      ${owner()?action('delete-event','trash-2','Delete event','danger'):''}
      </div><p class="fine">${e.demo?'Sample records use one geometric test pattern. ':''}A flag requests further review. Video cues alone cannot establish theft.</p>`);
  }
  if(key==='delete-event')return confirmAction('Delete this event?','The clip, notes and decision will be removed permanently.','Delete event',async()=>{
    await request('/events/'+e.id,'DELETE');s.drafts.delete(e.id);await refresh();toast('Event deleted.');
  });
  if(!key.startsWith('review-')||s.saving)return;
  s.saving=true;
  try{
    const next=key.slice(7);
    await request('/events/'+e.id+'/review','POST',{status:next,notes:$('#notes').value,revision:e.revision});
    s.drafts.delete(e.id);modal.close();
    await refresh();toast(next==='pending'?'Returned to pending.':status(next)+' · Review saved.');
  }catch(err){if(err.status===409)await refresh();throw err}finally{s.saving=false}
}
