import {$,$$,html as h,action,icon,kind,hm,day,request,dialog,submit,modal,toast,owner,report,state as s} from './core.js';

const stages={observed:'Check the item', removed:'Check where the item went',basket:'In a basket or cart',
  review:'Review movement', checkout:'At checkout',monitoring:'Payment unclear',exit_review:'Check exit footage',closed:'Closed'};
const labels={removed:'Item removed',returned:'Back on any shelf',basket:'In basket or cart',pocket:'Near pocket',
  placement_unclear:'Basket placement unclear',
  bag:'Near personal bag',clothing:'Near clothing',checkout:'At checkout',unclear:'Payment unclear',
  exit:'Exit observed',paid:'Payment verified',reopen:'Reopen',pos_paid:'Matched POS sale',pos_void:'POS void',
  bind:'Connect item',unbind:'Remove item link',link:'Link angle',unlink:'Remove angle',linked:'Linked as another view',unlinked:'Removed view',
  paid_exit:'Exit after payment',paid_return:'Return after payment',clip_removed:'Related clip removed'};
export const resolved=e=>e.stage==='closed'||e.status!=='pending';
export const headline=e=>e.stage==='closed'?(e.closed_reason==='paid'?'Payment verified':'Item returned'):stages[e.stage]||'Review';
export const stageLine=e=>e.urgency==='high'?'High priority':e.urgency==='immediate'?'Review now':headline(e);
const guidance=e=>e.disposition==='pending'?'Look for this item in a shopping basket or back anywhere on a shelf. Leave it open if the view is blocked.':
  e.disposition==='shelf'?'Shelf placement recorded. A later pickup starts a new path.':
  e.disposition==='basket'?'Basket placement recorded. Check payment separately.':'';
export function launcher(e){
  if(e.demo||!e.stage)return '';
  return `<button class="track-entry ${e.urgency}" data-action="track">
    ${icon('scan',21)}<span class="flex"><b>${h(headline(e))}${e.tag_id!=null?' · Tag '+e.tag_id:''}</b>
    <small>${e.linked_to?'Linked angle':e.unit_root?'Linked unit':e.urgency==='high'?'High priority · Verify the exit and payment':e.urgency==='immediate'?'Immediate review · Check the footage':guidance(e)||'Item history, camera angles and checkout'}</small></span>
    <strong>Review path</strong>${icon('arrow-right')}</button>`;
}
const safeId=id=>/^[a-f0-9]{32}$/.test(id);
const button=(a,extra='')=>`<button type="button" class="small ${['exit','pocket','bag','clothing'].includes(a)?'tinted':''}" data-step="${a}" ${extra}>${h(labels[a])}</button>`;
const clip=(id,name,role)=>`<div><video controls playsinline preload="metadata" data-track="${role}" src="/api/events/${id}/clip" aria-label="${h(name)}"></video><small>${h(name)}</small></div>`;
const ownerOnly=['link','unlink','paid','reopen','bind','unbind'];

export function syncPair(first,second,delta){
  function align(){
    const t=first.currentTime+delta;
    if(!Number.isFinite(second.duration))return;
    if(t<0||t>=second.duration){second.pause();return}
    if(Math.abs(second.currentTime-t)>.14)second.currentTime=t;
    if(!first.paused&&second.paused)second.play().catch(()=>{});
  }
  second.muted=true;
  for(const event of ['play','seeking','timeupdate'])first.addEventListener(event,align);
  first.addEventListener('pause',()=>{second.pause();align()});
  first.addEventListener('ratechange',()=>{second.playbackRate=first.playbackRate});
  second.addEventListener('loadedmetadata',align);
  align();
}

export async function track(id,refresh){
  if(!safeId(id))return;
  const path='/events/'+id+'/journey';
  const item=s.db.events.find(e=>e.id===id)||await request('/events/'+id);
  const info=await request(path);
  if(info.linked_to||info.unit_root!==id)return track(info.linked_to||info.unit_root,refresh);
  const actions=info.actions.filter(a=>owner()||!ownerOnly.includes(a));
  const camera=info.camera_id,linked=new Set(info.links.map(x=>x.event_id));
  const candidates=s.db.events.filter(e=>!e.demo&&safeId(e.id)&&e.camera_id!==camera&&
    (e.live===undefined||!!e.live===info.live)&&!linked.has(e.id)&&!e.linked_to&&!e.unit_root&&
    (!info.live||Math.abs(new Date(e.created_at)-new Date(item.created_at))<=45000));
  const timeline=info.timeline.slice().reverse().map(t=>`<li><span><b>${h(labels[t.action]||kind(t.action))}</b>
    <small>${h(t.actor)} · ${h(day(t.at))}, ${h(hm(t.at))}</small></span></li>`).join('');
  const primary=info.actions.filter(x=>!['bind','unbind','link','unlink'].includes(x)&&actions.includes(x));
  const option=e=>`<option value="${e.id}">${h(e.camera_name)} · ${hm(e.created_at)} · ${h(kind(e.kind))} · ${e.id.slice(0,5)}</option>`;
  const linkedRows=info.links.map(l=>`<div class="row"><button type="button" data-angle="${l.event_id}" class="small">${h(l.camera_name)} · ${l.sync_seconds}s</button>
    ${actions.includes('unlink')?button('unlink',`data-other="${l.event_id}"`):''}</div>`).join('');
  const unit=info.sightings.length>1?`<h3>Same product marker</h3><p class="fine">Sequential clips. Verify that staff used one tag per unit.</p>
    <div class="row wrap">${info.sightings.map(v=>`<button type="button" class="small" data-sighting="${v.event_id}" title="${h(v.reason)}">${h(v.camera_name)} · ${h(kind(v.kind))}${!info.live?' · '+Number(v.offset).toFixed(1)+'s':''}</button>`).join('')}</div>`:'';
  $('#detail video')?.pause?.();
  dialog('Item review',`<div class="flow-head"><span class="flow-state ${info.priority}">${h(headline(info))}</span><small>${info.live?'Camera':'Recording'} · ${id.slice(0,8)}</small></div>
    <section id="flowMedia">${clip(id,item.camera_name,'primary')}</section>
    <div id="flowBody">
      <section>
        <h3>${info.stage==='closed'?'Resolution':'What can you confirm?'}</h3>
        ${guidance(info)?`<p>${h(guidance(info))}</p>`:''}
        <p class="fine">${info.stage==='closed'?'Source · '+h(info.payment_source==='pos'?'Register':info.payment_source==='manual'?'Staff verification':'Return observation'):'Record only what you see. A gesture or missing receipt cannot establish theft.'}</p>
        <div class="row wrap">${primary.map(a=>button(a)).join('')}</div>
        ${unit}
        <h3>Checkout match</h3>
        ${info.sku?`<p>${h(info.sku)} · ${h(info.item_ref)}</p>${actions.includes('unbind')?button('unbind'):''}`:
          actions.includes('bind')?`<form id="binding">
           <div class="pair"><label>SKU<input name="sku" required maxlength="64"></label><label>Unique unit or line ref<input name="item_ref" required maxlength="64"></label></div>
           <button class="small" type="submit">Connect item</button></form>`:'<p class="fine">Confirm the item removal before matching a register line. Only an owner can connect items.</p>'}
        <p class="fine">${!info.live?'Imported footage cannot receive live register updates.':info.pos_configured?'Register endpoint configured. Check the item and sale line.':'Register feed off. The owner can verify payment manually.'}</p>
      </section>
      <section>
        <h3>Camera angles</h3>
        ${linkedRows}
        ${actions.includes('link')&&candidates.length?`<form id="angles">
          <label>Compare with<select name="other_id" required><option value="">Choose a clip</option>${candidates.map(option).join('')}</select></label>
          <label>Second video offset (s)<input name="sync_seconds" type="number" value="0" step=".01" min="-3600" max="3600" required></label>
          <p class="fine">Use the first player to control both clips. Align a common movement and confirm the same event before linking.</p>
          <button type="submit" class="small">Link angle</button></form>`:!info.links.length?'<p class="fine">No other angle linked. An owner can connect another camera clip.</p>':''}
        <h3>History</h3><ol class="flow-history">${timeline}</ol>
      </section>
    </div><p id="flowAsk" hidden></p>`,'flow-modal');
  const media=$('#flowMedia');

  const pause=()=>$$('video',media).forEach(v=>v.pause());
  modal.addEventListener('close',pause,{once:true});
  let pending=false;
  async function save(action,fields={}){
    if(pending)return;
    pending=true;
    try{
      pause();
      await request(path,'POST',{action,revision:info.revision,...fields});
      await refresh();
      if(modal.open)await track(id,refresh);
      toast('Item history updated.');
    }finally{pending=false}
  }
  function preview(key,delta,playTogether=true){
    const other=s.db.events.find(e=>e.id===key);
    pause();
    media.innerHTML=clip(id,item.camera_name,'primary')+
      (key&&safeId(key)?clip(key,other?.camera_name||'Additional angle','secondary'):'');
    if(key&&playTogether)syncPair($('[data-track="primary"]',media),$('[data-track="secondary"]',media),delta);
  }
  $$('[data-step]',modal).forEach(btn=>btn.onclick=()=>{
    const a=btn.dataset.step;
    const ask=$('#flowAsk');ask.hidden=false;
    const prompt=a==='exit'?'Confirm this same item crossed the exit without verified payment. This may notify the owner.':
      a==='paid'?'Confirm a matching completed transaction from the register.':
      a==='returned'?'Confirm the same unit was put down anywhere on a shelf. It can be a different spot or shelf. This closes its path.':
      a==='basket'?'Confirm the same unit went into a store basket or cart. Payment remains separate.':
      a==='placement_unclear'?'Clear the basket observation and check the destination again?':
      `Record “${h(labels[a])}” for this item?${['bag','pocket','clothing'].includes(a)?' This may notify the owner.':''}`;
    ask.innerHTML=`<span>${prompt}</span><button type="button" class="small">Cancel</button><button type="button" class="small dark">Confirm</button>`;
    const [cancel,ok]=$$('button',ask);cancel.onclick=()=>ask.hidden=true;
    ok.onclick=()=>{ask.hidden=true;save(a,btn.dataset.other?{other_id:btn.dataset.other}:{}).catch(report)};
    ask.scrollIntoView({block:'nearest'});
  });
  $$('[data-angle]',modal).forEach(btn=>btn.onclick=()=>{
    const l=info.links.find(x=>x.event_id===btn.dataset.angle);preview(l.event_id,l.sync_seconds)
  });
  $$('[data-sighting]',modal).forEach(btn=>btn.onclick=()=>preview(btn.dataset.sighting===id?null:btn.dataset.sighting,0,false));
  const angles=$('#angles');
  if(angles){
    const second=angles.elements.other_id,delta=angles.elements.sync_seconds;
    const draw=()=>preview(second.value,Number(delta.value));
    second.onchange=()=>{
      const target=candidates.find(e=>e.id===second.value);
      delta.value=target&&!info.live?((item.clip_start||0)-(target.clip_start||0)).toFixed(2):'0';
      draw();
    };
    delta.onchange=draw;
    angles.onsubmit=e=>submit(e,()=>save('link',{other_id:second.value,sync_seconds:Number(delta.value)}));
  }
  const binding=$('#binding');
  if(binding)binding.onsubmit=e=>submit(e,f=>save('bind',Object.fromEntries(new FormData(f))));
  if(info.links.length)preview(info.links[0].event_id,info.links[0].sync_seconds);
}
