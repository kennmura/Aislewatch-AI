import {$,$$,html as h,icon,brand,action,initials,blank,state as s,owner,request,submit,modal,toast,report,data,userFields} from './core.js';
import {inbox,refreshInbox,handleInbox} from './inbox.js';
import {cameras,updateFrames,handleCameras} from './cameras.js';
import {manage,handleManage} from './manage.js';
import {announce,connectAlerts,disconnectAlerts,alertAction} from './alerts.js';

const pages={
  inbox:['inbox','Inbox','Review inbox'],cameras:['video','Cameras','Cameras'],
  activity:['activity','Activity','Activity'],team:['users','Team','Team'],settings:['settings','Settings','Settings']
};
const root=$('#app');
let serial=0,latest=0,disconnected=false,visibilityTimer;
function account(first){
  root.innerHTML=`<main class="welcome"><div class="welcome-inner">${brand}
    <h1>${first?'Set up your store':'Welcome back'}</h1>
    <p>${first?'Create the owner account on this computer.':'Sign in to review store activity.'}</p>
    <form id="auth">
      ${first?'<label>Store name<input autocomplete="organization" required name="store" placeholder="Market Street" maxlength="80"></label>':''}
      ${userFields(first)}
      ${first?`<label class="tick"><input type="checkbox" name="demo"><span><b>Include sample clips</b><small>Use fictional review records with the same geometric test pattern. Remove them in Settings.</small></span></label>`:''}
      <p class="error" role="alert" hidden></p>
      ${action('','arrow-right',first?'Create store':'Sign in','dark reverse','','submit')}
    </form>
  </div></main>`;
  $('#auth').onsubmit=ev=>submit(ev,async form=>{
    const body=data(form);if(first)body.demo=!!body.demo;
    const session=await request(first?'/setup':'/login','POST',body);
    await start(session);
  });
}
function shell(){
  const u=s.user;
  root.innerHTML=`<div id="alertBar" role="status" hidden></div><div class="shell"><button aria-label="Close navigation" data-action="hide" class="scrim"></button>
    <aside>${brand}
    <button class="store" data-page="settings">${icon('store',20)}<span></span>${icon('chevron-down',17)}</button>
    <nav aria-label="Workspace">${Object.entries(pages).filter(([id])=>owner()||!['activity','team'].includes(id)).map(([id,[ic,label]])=>
    `<button data-page="${id}">${icon(ic,21)}${label}${id==='inbox'?'<span id="total"></span>':''}</button>`).join('')}</nav>
    <div class="flex"></div>
    <button id="demoLink" class="plain" data-page="settings">${icon('database')} Sample data</button>
    <div class="me"><div class="avatar">${initials(u.name)}</div><div class="flex"><b>${h(u.name)}</b><small>${h(u.role==='owner'?'Owner':'Reviewer')}</small></div>${action('logout','log-out','','plain small','Sign out')}</div>
    </aside>
    <main><header id="top"></header><div id="lost" role="alert" hidden></div><div id="content"></div></main>
  </div>`;
  summary();
}
function summary(){
  const count=s.db.events.filter(e=>e.status==='pending').length;
  $('#total').textContent=count>99?'99+':count||'';
  $('#demoLink').hidden=!s.db.demo;
  $('.store span').textContent=s.db.store;
  const rights=s.db.entitlement;
  $('#lost').hidden=!disconnected&&rights.allowed;
  $('#lost').textContent=disconnected?'Connection interrupted. Retrying…':!rights.allowed?'Processing is paused. Check your subscription in Settings.':'';
  document.title=`${count?'('+count+') ':''}${pages[s.page][2]} · Aislewatch`;
}
function go(page){
  if(!Object.hasOwn(pages,page)||(!owner()&&['activity','team'].includes(page)))page='inbox';
  s.page=page;
  $('.shell').classList.remove('open');
  if(location.hash!=='#'+page)history.pushState(null,'','#'+page);
  $$('aside nav button').forEach(el=>el.classList.toggle('current',el.dataset.page===page));
  const utility=owner()?({
    team:action('team-add','user-plus','Add member','dark'),
    activity:`<a class="button" download href="/api/export.csv">${icon('download')} Export CSV</a>`,
    settings:'',
  }[page]??(action('upload','upload','Import video','import','Import video')+action('add','plus','Add camera','dark add','Add camera'))):'';
  $('#top').innerHTML=`${action('menu','menu','','plain navmenu','Open navigation')}<h1>${pages[page][2]}</h1>
  <div class="flex"></div>${action('notices','bell','','','Notifications')}${utility}`;
  $('#content').scrollTop=0;
  summary();
  if(page==='inbox')return inbox();
  if(page==='cameras')return cameras();
  $('#content').innerHTML='';
  manage(page,refresh).catch(report);
}
async function refresh(){
  const id=++serial;
  const db=await request('/state');if(latest>id)return;
  const old=s.db;latest=id;s.db=db;disconnected=false;summary();
  const prior=new Map(old.events.map(e=>[e.id,e]));
  for(const e of [...db.events].reverse()){
    const last=prior.get(e.id),cam=db.cameras.find(c=>c.id===e.camera_id);
    const urgent=['immediate','high'].includes(e.urgency);
    if(e.kind==='pilot_review'||e.status!=='pending'||e.linked_to||e.unit_root||e.stage==='closed')continue;
    if((!last&&(!cam?.analysis||cam.analysis==='standard'||urgent))||(last&&urgent&&last.urgency!==e.urgency))
      announce({...e,live:!!(e.live??cam?.live)});
  }
  if(s.page==='inbox'&&(JSON.stringify(db.events)!==JSON.stringify(old.events)||JSON.stringify(db.cameras.map(c=>[c.id,c.name]))!==JSON.stringify(old.cameras.map(c=>[c.id,c.name]))))refreshInbox();
  if(s.page==='cameras'){
    const shape=list=>JSON.stringify(list.map(({updated_at,...rest})=>rest));
    if(shape(old.cameras)!==shape(db.cameras)||old.events.length!==db.events.length)cameras();
    else updateFrames();
  }
}
async function poll(){
  if(!s.user)return;
  try{await refresh()}catch{disconnected=true;if($('#lost'))summary()}
  visibilityTimer=setTimeout(poll,document.hidden?7500:3000);
}
async function start(session){
  if(!session.user)return account(session.setup_required);
  s.user=session.user;
  s.db=await request('/state');
  shell();go(location.hash.slice(1)||'inbox');
  connectAlerts(refresh,go);
  clearTimeout(visibilityTimer);visibilityTimer=setTimeout(poll,3000);
}
document.addEventListener('click',async ev=>{
  const el=ev.target.closest('button');if(!el||el.disabled||(el.form&&el.type==='submit'))return;
  const key=el.dataset.action||'';
  try{
    if(key==='retry')return location.reload();
    if(!s.user)return;
    if(el.dataset.page)return go(el.dataset.page);
    if(key==='close')return modal.close();
    if(key==='menu'||key==='hide')return $('.shell').classList.toggle('open',key==='menu');
    if(key==='logout'){await request('/logout','POST');disconnectAlerts();location.replace('/');return}
    if(key==='add'||key==='upload'||key.startsWith('cam-'))return await handleCameras(key,el,refresh,go);
    if(['notices','toggle-notices','open-clip','hide-alert','test-phone','test-desktop'].includes(key))return await alertAction(key,el);
    if(['password','train','team-add','remove-user','clear-demo'].includes(key))return await handleManage(key,el,refresh,go);
    if(s.page==='inbox')await handleInbox(key,el,refresh);
  }catch(err){report(err)}
});
window.addEventListener('keydown',e=>{if(e.key==='Escape')$('.shell')?.classList.remove('open')});
window.addEventListener('popstate',()=>{if(s.user){modal.close();go(location.hash.slice(1)||'inbox')}});
window.addEventListener('pageshow',e=>{if(e.persisted)location.reload()});
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&s.user)refresh().catch(()=>{})});
request('/session').then(start).catch(err=>{root.innerHTML=blank('triangle-alert','Cannot open Aislewatch',err.message,action('retry','refresh-cw','Retry'))});
