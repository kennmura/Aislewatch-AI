import assert from "node:assert/strict";
// Minimal element stubs validate templates and handlers, not layout or browser behavior.
const mem = new Map();
const handlers={};
class Stub{
  constructor(){this.value="";this.dataset={};this.style={};this.innerHTML='';this.classList={toggle(){},add(){},remove(){}}}
  querySelector(q){return dom.querySelector(q)}
  querySelectorAll(q){return []}
  addEventListener(){}
  close(){this.open=false}
  showModal(){this.open=true}
  scrollIntoView(){}
}
const dom={querySelector(q){if(!mem.has(q))mem.set(q,new Stub());return mem.get(q)},querySelectorAll(){return []},addEventListener(k,fn){handlers[k]=fn}};
Object.assign(globalThis,{document:dom,location:{hash:''},history:{pushState(a,b,c){location.hash=c}},window:{addEventListener(){}},setTimeout:()=>0});
const $=dom.querySelector;
const click=async(action,dataset={})=>handlers.click({target:{closest(){return {type:'button',dataset:{action,...dataset}}}}});
const wait=()=>new Promise(r=>setImmediate(r));
{
 const {state,html,kind,action,media}=await import('../web/core.js');
 const {inbox,handleInbox,refreshInbox}=await import('../web/inbox.js');
 const {cameras}=await import('../web/cameras.js');
 const {manage}=await import('../web/manage.js');
 state.user={id:'1',name:'Tester',role:'owner'};
 const e={id:'e1',kind:'hand_to_body',notes:'</textarea><script>',reason:'<img>',camera_id:'cam',camera_name:'Aisle 1',status:'pending',created_at:new Date().toISOString(),revision:0};
 state.db={store:'Shop',cameras:[{id:'cam',status:'online',name:'Aisle 1',live:true,enabled:true,updated_at:e.created_at}],events:[e],total_events:1,entitlement:{plan:'growth',managed:true,status:'active',camera_limit:8}};
 inbox();assert.ok($('#detail').innerHTML.includes('Wrist near torso'));assert.ok(!$('#detail').innerHTML.includes('<script>'));assert.ok($('#list').innerHTML.includes('Aisle 1'));
 let saved;globalThis.fetch=async(url,options)=>{saved=[url,options];return {ok:true,json:async()=>({})}};
 $('#notes').value='test';await handleInbox('review-flagged',{dataset:{}},async()=>{});
 assert.equal(saved[0],'/api/events/e1/review');assert.deepEqual(JSON.parse(saved[1].body),{revision:0,status:'flagged',notes:'test'});
 cameras();assert.ok($('#content').innerHTML.includes('Edit camera and zone'));
 state.user.role='reviewer';cameras();assert.ok(!$('#content').innerHTML.includes('Edit camera and zone'));
 state.page='settings';await manage('settings');assert.ok(!$('#content').innerHTML.includes('Save settings'));
 state.user.role='owner';await manage('settings');assert.ok($('#content').innerHTML.includes('Save settings'));
 console.log('PASS UI module checks');
}

{
 const {state}=await import('../web/core.js');
 const {handleInbox,refreshInbox}=await import('../web/inbox.js');
 const template=state.db.events[0];
 const row=(id,status='pending',extra={})=>({...template,id,status,stage:'removed',
   kind:'item_removed',urgency:'normal',disposition:'pending',...extra});
 const first=row('p1');
 state.db.events=[first,row('p2','dismissed'),row('p3','uncertain'),row('p4','flagged'),
   row('second-angle','pending',{linked_to:'p1'}),row('sighting','pending',{unit_root:'p1'}),
   row('sample','pending',{demo:true}),row('unknown','pending',{disposition:null}),
   row('on-shelf','dismissed',{disposition:'shelf',stage:'closed',closed_reason:'returned'}),
   row('in-cart','pending',{disposition:'basket',stage:'basket'}),first];
 state.db.total_events=state.db.events.length;
 Object.assign(state,{filter:'dismissed',kind:'shelf_pattern',camera:'other',source:'sample'});
 const tab=name=>handleInbox('',{dataset:{tab:name}},async()=>{});
 await tab('unplaced');
 assert.match($('#content').innerHTML,/data-tab="unplaced" aria-pressed="true"/);
 assert.equal($('#unplacedCount').textContent,'(4)');
 const shown=()=>Array.from($('#list').innerHTML.matchAll(/data-id="([^"]+)"/g),m=>m[1]);
 assert.deepEqual(shown(),['p1','p2','p3','p4']);
 assert.match($('#list').innerHTML,/Check placement/);
 assert.match($('#detail').innerHTML,/Check placement/);
 first.disposition='basket';first.stage='basket';refreshInbox();
 assert.equal($('#unplacedCount').textContent,'(3)');
 assert.deepEqual(shown(),['p2','p3','p4']);
 assert.equal(state.current,'p2');
 await tab('reviewed');
 assert.deepEqual(shown(),['p2','p3','p4','on-shelf']);
 assert.match($('#list').innerHTML,/Back on shelf/);
 await tab('pending');
 assert.match($('#list').innerHTML,/In basket or cart/);
 assert.ok(!shown().includes('p2'));
 state.db.events=state.db.events.filter(e=>e.disposition!=='pending');
 await tab('unplaced');
 assert.equal($('#unplacedCount').textContent,'(0)');
 assert.match($('#list').innerHTML,/No unplaced items in this view/);
 state.db.events=[row('track-a','pending',{kind:'item_track',stage:'review',disposition:null}),
   row('track-b','dismissed',{kind:'item_track',stage:'review',disposition:null}),
   row('gap','pending',{kind:'shelf_check',stage:'observed',disposition:null})];
 await tab('unplaced');
 assert.deepEqual(shown(),['track-a']);
 assert.match($('#detail').innerHTML,/Jump to pickup/);
 state.db.events=[template];state.db.total_events=1;await tab('pending');
 console.log('PASS Unplaced tab, deduplication, destinations and cross-status updates');
}

{
 const {state}=await import('../web/core.js');
 const {announce,connectAlerts,disconnectAlerts,alertAction}=await import('../web/alerts.js');
 const sent=[],prefs=new Map();
 globalThis.localStorage={getItem:k=>prefs.get(k),setItem:(k,v)=>prefs.set(k,v),removeItem:k=>prefs.delete(k)};
 window.isSecureContext=true;
 window.focus=()=>{};
 globalThis.Notification=class {
   static permission='granted';
   static requestPermission=async()=>'granted';
   constructor(title,params){sent.push({title,params,instance:this})}
   close(){this.closed=true}
 };
 let connection;
 globalThis.EventSource=class {
   constructor(url){this.url=url;connection=this;this.listeners={}}
   addEventListener(name,fn){this.listeners[name]=fn}
   close(){this.closed=true}
 };
 let calls=0,lastPage;
 const refresh=async()=>{calls++};
 globalThis.fetch=async url=>({ok:true,json:async()=>url.endsWith('phone-test')?
  {accepted:true,outcome:'accepted'}:{configured:true,linked:true,pending:0,state:'ready'}});
 connectAlerts(refresh,page=>{lastPage=page});
 assert.equal(connection.url,'/api/alerts');
 connection.listeners.ready();assert.equal(calls,1);
 const fake=id=>({id:id.repeat(32),live:true,kind:'shelf_change',camera_id:'cam',status:'pending'});
 announce(fake('1'));assert.equal(sent.length,0,'must opt in first');
 await alertAction('toggle-notices');
 assert.match($('#modal').innerHTML,/Send phone test/);
 assert.match($('#modal').innerHTML,/Live alert stream connected/);
 await alertAction('test-phone',{disabled:false});
 assert.match($('#phoneResult').textContent,/Check the phone/);
 for(const hidden of [false,true]){
   document.hidden=hidden;
   const row=fake(hidden?'3':'2');
   const before=sent.length;
   state.db.events.unshift(row);
   connection.listeners.alert({data:JSON.stringify(row)});
   announce(row); // polling fallback raced with the stream
   assert.equal(sent.length,before+1);
   const notice=sent.at(-1);
   assert.equal(notice.params.tag,'aislewatch-'+row.id);
   assert.equal($('#alertBar').dataset.event,row.id);
   assert.doesNotMatch(notice.params.body,/theft|guilt|http|camera_id|mp4/i);
   notice.instance.onclick();
   await wait();
   assert.equal(state.current,row.id);
   assert.equal(lastPage,'inbox');
   assert.ok(notice.instance.closed);
 }
 announce({...fake('4'),live:false});announce({...fake('5'),demo:true});
 assert.equal(sent.length,2);
 await alertAction('test-desktop');assert.match(sent.at(-1).title,/TEST/);
 sent.at(-1).instance.onclick();await wait();
 assert.match($('#modal').innerHTML,/api\/alerts\/sample/);
 connection.onerror();await alertAction('notices');
 assert.match($('#modal').innerHTML,/periodically/);
 disconnectAlerts();assert.ok(connection.closed);
 state.user.role='reviewer';connection=null;
 connectAlerts(refresh,()=>{});assert.equal(connection,null);
 await alertAction('notices');assert.doesNotMatch($('#modal').innerHTML,/Send phone test/);
 console.log('PASS alert handler checks with simulated browser interfaces');
}
