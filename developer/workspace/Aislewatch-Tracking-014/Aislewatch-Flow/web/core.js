import {icons} from './icons.js';
export const $ = (query,root=document)=>root.querySelector(query);
export const $$ = (query,root=document)=>Array.from(root.querySelectorAll(query));
export const html = v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const icon=(id,size=18)=>`<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none">${icons[id]}</svg>`;
export const brand=`<div class="brand"><img src="/static/mark.svg" alt="" width="32" height="32">Aislewatch</div>`;
export const action=(key,ic,title='',cl='',aria='',type='button')=>`<button type="${type}" class="${cl} ${title?'':'square'}" data-action="${key}" ${aria?`aria-label="${html(aria)}" title="${html(aria)}"`:''}>${ic?icon(ic):''}${title?`<span>${html(title)}</span>`:''}</button>`;
export const closeBtn = action('close','x','','plain','Close dialog');
export const cap = str=>str?str[0].toUpperCase()+str.slice(1).replaceAll('_',' '):'';
export const kind = k=>({pilot_review:'Experimental placement review',shelf_check:'Shelf change · path unclear',item_track:'Check product path',placement_hint:'Check item placement',interaction_ml:'Lab clip review',shelf_pattern:'Shelf motion review',wrist_path:'Wrist path review',handling_pattern:'Handling pattern · lab',hand_to_body:'Wrist near torso',hand_to_bag:'Wrist near bag',item_removed:'Tagged item removed',item_returned:'Tagged item returned',exit_crossing:'Exit zone entered',checkout_seen:'Checkout zone entered',basket_transfer:'Basket zone entered',shelf_change:'Shelf change',zone_activity:'Zone activity',rapid_activity:'Rapid activity',shelf_to_body:'Shelf to body',shelf_to_torso:'Shelf to torso'}[k]||cap(k));
export const status = k=>({uncertain:'Unsure',flagged:'Flagged',demo:'Sample'}[k]||cap(k));
export const pill = k=>`<span class="pill ${html(k)}">${html(status(k))}</span>`;
export const initials = name=>html(name.trim().split(/\s+/u).slice(0,2).map(x=>x[0]).join('').toUpperCase());
export const option=(id,name,sel)=>`<option value="${html(id)}" ${sel===id?'selected':''}>${html(name)}</option>`;
export const hm = t=>new Date(t).toLocaleTimeString(undefined,{hour:'numeric',minute:'2-digit'});
export const date = t=>new Date(t).toLocaleDateString(undefined,{month:'short',day:'numeric',year:'numeric'});
export const day=t=>{
  const now=new Date();if(date(t)===date(now))return 'Today';
  now.setDate(now.getDate()-1);return date(t)===date(now)?'Yesterday':date(t);
};
export const seconds=v=>Math.floor(v/60)+':'+String(Math.floor(v%60)).padStart(2,'0');
export const media=(e,part)=>`/api/events/${encodeURIComponent(e.id)}/${part}`;
export const blank=(ico,title,desc='',extra='')=>`<div class="blank">${icon(ico,34)}<h3>${html(title)}</h3><p>${html(desc)}</p>${extra}</div>`;
export const state={user:null,db:{events:[],cameras:[]},tab:'pending',page:'inbox',current:null,camera:'',kind:'',order:'recent',filter:'',source:'',drafts:new Map()};
export const owner=()=>state.user?.role==='owner';
export const data=form=>Object.fromEntries(new FormData(form));
export const userFields=(show=true)=>`${show?'<label>Full name<input required maxlength="80" name="name" autocomplete="name" placeholder="Your name"></label>':''}
<label>Username<input required name="username" autocomplete="username" minlength="3" maxlength="64" pattern="[a-zA-Z0-9._@+\\-]{3,64}" title="Use 3–64 letters, digits, dots, @, plus, hyphen or underscore"></label>
<label>Password<input required type="password" name="password" autocomplete="${show?'new':'current'}-password" minlength="${show?12:1}" maxlength="128" placeholder="${show?'At least 12 characters':'Your password'}"></label>`;

export async function request(path,method='GET',data){
  const headers={'X-Aislewatch':'1'};
  let body=data;
  if(data!==undefined&&!(data instanceof FormData)){headers['Content-Type']='application/json';body=JSON.stringify(data)}
  let r;
  try{r=await fetch('/api'+path,{method,headers,body,cache:'no-store'})}
  catch{throw Error('Connection lost. Check that Aislewatch is running.')}
  const j=await r.json().catch(()=>({}));
  if(!r.ok){
    if(r.status===401&&state.user){location.reload();throw Error('Please sign in again.')}
    throw Object.assign(new Error(typeof j.detail==='string'?j.detail:'Could not complete this request.'),{status:r.status})
  }
  return j;
}
let timer;
export function toast(message,ms=4000){
  const el=$('#toast');el.hidden=false;el.textContent=message;
  clearTimeout(timer);timer=setTimeout(()=>el.hidden=true,ms);
}
export function report(error){
  const el=$('#modal[open] .error') || $('#auth .error');
  if(!el)return toast(error.message,6000);
  el.textContent=error.message;el.hidden=false;
}
export const modal=$('#modal');
export function dialog(title,body,cls=''){
  if(modal.open)modal.close();
  modal.className=cls;modal.innerHTML=`<header><h2 id="dialogTitle">${html(title)}</h2>${closeBtn}</header>${body}<p class="error" role="alert" hidden></p>`;
  modal.showModal();
}
export const footer=(label,ico='',cl='dark')=>`<footer>${action('close','','Cancel')}${action('',ico,label,cl,'','submit')}</footer>`;
export function confirmAction(title,desc,label,run){
  dialog(title,`<form><p>${html(desc)}</p>${footer(label,'','red')}</form>`);
  $('form',modal).onsubmit=ev=>submit(ev,async()=>{await run();modal.close()});
}
export async function submit(ev,fn){
  ev.preventDefault();const form=ev.currentTarget;
  const btn=$('button[type=submit]',form);if(btn?.disabled)return;if(btn)btn.disabled=true;
  const err= form.querySelector('.error') || $('#modal .error'); if(err)err.hidden=true;
  try{await fn(form)}catch(e){report(e)}finally{if(btn)btn.disabled=false}
}
