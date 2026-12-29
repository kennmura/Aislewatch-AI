import {$,action,cap,dialog,html as h,hm,icon,modal,owner,report,request,state as s,toast} from './core.js';
import {clearFilters} from './inbox.js';

const supported=()=>typeof Notification!=='undefined'&&window.isSecureContext;
const preference=()=>'alerts-'+s.user.id;
const valid=id=>/^[a-f0-9]{32}$/.test(id);
const seen=new Set();
let stream,refreshState,goPage,active=false;

function enabled(){
  try{return supported()&&Notification.permission==='granted'&&localStorage.getItem(preference())==='on'}
  catch{return false}
}
function sample(){
  dialog('Test clip',`<div class="player"><video controls playsinline preload="metadata"
    aria-label="Synthetic shelf change" src="/api/alerts/sample"></video></div>
    <p class="sample-description">Synthetic shelf change at 0:03. This test has no customer footage or review record.</p>`,'wide');
}
async function openClip(id){
  if(id==='test')return sample();
  if(!valid(id))return;
  if($('#alertBar')?.dataset.event===id)$('#alertBar').hidden=true;
  await refreshState();
  const event=s.db.events.find(e=>e.id===id);
  if(!event){
    const result=await request('/events/'+id);
    dialog('Review clip',`<div class="player"><video controls playsinline preload="metadata" src="/api/events/${id}/clip"></video></div>
      <p class="sample-description">${h(result.camera_name)} · ${hm(result.created_at)} · Outside the latest 1,000 events.</p>`,'wide');
    return;
  }
  modal.close();
  clearFilters();
  s.current=id;s.tab=event.status==='pending'?'pending':'reviewed';
  goPage('inbox');
  $('#inbox').classList.add('focused');
  $('.event.current')?.scrollIntoView({block:'nearest'});
}
function desktop(id,urgency){
  if(!enabled())return;
  const test=id==='test';
  try{
    const pop=new Notification(test?'Aislewatch · TEST':urgency==='high'?'Aislewatch · High priority':urgency==='immediate'?'Aislewatch · Review now':'Aislewatch · Review needed',{
      body:test?'Open the sample shelf video. No incident.':'New camera activity. Open the clip to review.',
      tag:'aislewatch-'+id,icon:'/static/mark.svg'
    });
    pop.onclick=()=>{window.focus();pop.close();openClip(id).catch(report)};
    pop.onerror=()=>toast('Desktop alert failed. Check browser and system permissions.');
  }catch{toast('Desktop alerts are unavailable in this browser.')}
}
function banner(id,urgency){
  const box=$('#alertBar');
  box.hidden=false;box.dataset.event=id;
  box.innerHTML=`${icon('bell')}<b>${urgency==='high'?'High priority':urgency==='immediate'?'Review now':'New activity'}</b>${action('open-clip','','View clip','small')}${action('hide-alert','x','','plain small','Dismiss notice')}`;
}
export function announce(item){
  const key=item.id+':'+(item.urgency||'normal')+':'+(item.flow_rev||0);
  if(item.kind==='pilot_review'||item.demo||item.quiet||!valid(item.id)||seen.has(key))return;
  seen.add(key);
  if(seen.size>2500)seen.delete(seen.values().next().value);
  if(item.live){
    banner(item.id,item.urgency);
    desktop(item.id,item.urgency);
  }else toast('A clip from your import is ready.');
}
export function connectAlerts(refresh,go){
  if(stream)stream.close();
  active=false;refreshState=refresh;goPage=go;
  seen.clear();
  for(const row of s.db.events)seen.add(row.id+':'+(row.urgency||'normal')+':'+(row.flow_rev||0));
  if(!owner()||typeof EventSource==='undefined')return;
  try{stream=new EventSource('/api/alerts')}catch{return}
  stream.addEventListener('ready',()=>{
    active=true;
    refresh().catch(()=>{});
  });
  stream.onerror=()=>{active=false};
  stream.addEventListener('alert',ev=>{
    try{announce(JSON.parse(ev.data))}catch{ /* Reconcile from the store below. */ }
    refresh().catch(()=>{});
  });
}
export function disconnectAlerts(){stream?.close();active=false}

function phoneDetails(p){
  if(!p.configured)return `<p>${p.state==='invalid'?'Check the phone settings and restart.':'Phone alerts are off.'} Set up Pushover and a private video address on the store computer. See docs/PHONE.md.</p>`;
  const result=p.latest?`Last request · ${h(cap(p.latest))} · ${h(new Date(p.updated_at).toLocaleString())}`:'No requests yet';
  return `<p>${p.linked?'Live camera alerts include a private video link. Owner sign-in required.':'Text only. Set a private video address to include a clip link.'}</p>
    <p class="fine">${result} · ${p.pending} queued</p>
    ${action('test-phone','bell','Send phone test')}
    <p class="fine">Sends a labeled test to the configured recipient. ${p.linked?'Open the link and check the sample video.':''}</p>
    <p id="phoneResult" role="status" hidden></p>`;
}
export async function alertAction(key,el){
  if(key==='hide-alert'||key==='open-clip'){
    const box=$('#alertBar');box.hidden=true;
    if(key==='open-clip')await openClip(box.dataset.event);
  }
  if(key==='notices'){
    const allowed=supported()&&Notification.permission!=='denied';
    const phone=owner()?await request('/alerts/status'):null;
    dialog('Notifications',`<div class="notify-panel"><h3>Store computer</h3>
      <p>${active?'Live alert stream connected.':'Checking the inbox periodically.'} Keep this tab open and signed in. Click an alert to open its clip.</p>
      ${allowed?`<div class="row wrap">${action('toggle-notices',enabled()?'bell-off':'bell',enabled()?'Disable desktop alerts':'Enable desktop alerts','dark')}${enabled()?action('test-desktop','','Test desktop'):''}</div>`:'<p class="fine">Desktop alerts are blocked or unavailable. Check this browser’s permissions.</p>'}
      ${phone?`<h3>Owner’s phone</h3>${phoneDetails(phone)}`:''}</div>`);
  }
  if(key==='toggle-notices'){
    if(enabled()){localStorage.removeItem(preference());toast('Desktop alerts disabled.')}
    else if(await Notification.requestPermission()==='granted'){localStorage.setItem(preference(),'on');toast('Desktop alerts enabled.')}
    else toast('Permission was not granted.');
    return alertAction('notices');
  }
  if(key==='test-desktop'){
    modal.close();toast('Check for a desktop notification. Click it to play the sample.');
    desktop('test');
  }
  if(key==='test-phone'&&owner()){
    el.disabled=true;
    const node=$('#phoneResult');node.hidden=false;node.textContent='Sending test…';
    try{
      const r=await request('/alerts/phone-test','POST');
      node.textContent=r.accepted?'Pushover accepted the test. Check the phone to confirm delivery.':
        `Test did not send (${r.outcome}). ${['busy','throttled'].includes(r.outcome)?'Wait 15 seconds and try again.':'Check phone setup and network access.'}`;
    }catch(err){node.textContent=err.message}
    finally{el.disabled=false}
  }
}
