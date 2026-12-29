"use strict";
const el=id=>document.getElementById(id);
let role="", target=null, busy=false, timer=0;
const owner=()=>role==="owner";
const label=event=>event.camera_name+" · "+new Date(event.created_at).toLocaleString();
function message(text,error=false){
  el("notice").textContent=text;
  el("notice").classList.toggle("error",error);
}
function clear(){
  el("events").replaceChildren();
  el("receipts").replaceChildren();
  for(const id of ["summary","history","retry","inspection"]) el(id).hidden=true;
  for(const id of ["headline","description","inspection"]) el(id).textContent="";
  clearTimeout(timer);
}
function signedOut(){
  role=""; target=null; clear(); el("auth").reset(); el("confirm").close();
  el("which").textContent="";el("title").textContent="Recordings";
  el("role").textContent=""; el("workspace").hidden=el("logout").hidden=true;
  el("auth").hidden=false; message("");
}
async function request(path,method="GET",body){
  const result=await fetch(path,{method,headers:{"X-Aislewatch":"1",...(body?{"Content-Type":"application/json"}:{})},
    body:body?JSON.stringify(body):undefined,credentials:"same-origin",cache:"no-store"});
  if(result.status===401){signedOut();throw Error("Please sign in again.");}
  if(!result.ok)throw Error("Storage status is unavailable. Refresh to check again.");
  const data=await result.json();
  if(result.status===202){
    if(data.cleanup!=="pending"||data.ok!==false)throw Error("Could not confirm the result. Refresh to check again.");
  }
  return data;
}
async function task(fn){
  if(busy)return;
  busy=true;document.querySelectorAll("button").forEach(b=>b.disabled=true);
  try{await fn();}
  catch(e){
    clear();
    if(role)el("events").textContent="Recording status unavailable.";
    message(role?"Could not verify storage. Refresh before retrying.":"Sign in failed or your session expired.",true);
  }finally{
    busy=false;document.querySelectorAll("button").forEach(b=>b.disabled=false);
  }
}
function row(parent,text,trailing){
  const item=document.createElement("div"),main=document.createElement("span");
  item.className="entry"; main.textContent=text;item.append(main);
  if(trailing)item.append(trailing);
  el(parent).append(item);
}
function renderSummary(info,history){
  if(!Number.isInteger(info.pending_events)||!Number.isInteger(info.untracked_events)||!Array.isArray(history))
    throw Error("Incomplete status");
  const pending=info.pending_events;
  const inspect=info.untracked_events>0||history.some(note=>!["pending","absent"].includes(note.state));
  const stalled=info.maintenance_error===true||info.maintenance_running!==true;
  el("summary").hidden=el("history").hidden=false;
  el("queue").dataset.state=stalled?"error":pending||inspect?"pending":"idle";
  el("headline").textContent=stalled?"Maintenance needs attention":pending?
    pending+" "+(pending===1?"recording":"recordings")+" pending removal":inspect?"Local files need review":"No queued removals";
  el("description").textContent=stalled?"Check local storage and permissions. "+pending+" pending.":
    pending?"Close open recordings, then retry. The store also retries automatically.":
    inspect?"Manual checks are needed even though the queue is empty.":"Check each recent request below for its local file status.";
  el("retry").hidden=pending===0;
  if(info.untracked_events){
    el("inspection").hidden=false;
    el("inspection").textContent=info.untracked_events===1?"One recording has untracked files. Retry leaves them untouched.":
      info.untracked_events+" recordings have untracked files. Retry leaves them untouched.";
  }
  const captions={absent:"Local files removed",pending:"Removal pending",inspect:"Check local files"};
  for(const note of history){
    const state=Object.hasOwn(captions,note.state)?note.state:"inspect";
    const tag=document.createElement("span");tag.className="badge";tag.dataset.state=state;
    tag.textContent=captions[state];row("receipts","Request "+note.request+" · "+new Date(note.requested).toLocaleString(),tag);
  }
  if(!history.length)row("receipts","No recent manual deletion requests.");
  if(pending||stalled)timer=setTimeout(poll,3000);
}
function poll(){
  if(!owner())return;
  if(!busy&&!el("confirm").open)task(load);
  else timer=setTimeout(poll,1500);
}
async function load(){
  const who=await request("/api/session");
  if(!who.user){signedOut();return;}
  role=who.user.role;
  const state=await request("/api/state");
  const details=owner()?await Promise.all([request("/api/storage/cleanup"),request("/api/storage/history")]):null;
  clear();message("");
  el("workspace").hidden=el("logout").hidden=false;el("auth").hidden=true;
  el("role").textContent=owner()?"Owner":"Reviewer";
  el("title").textContent=owner()?"Recording cleanup":"Recordings";
  if(details)renderSummary(...details);
  for(const event of state.events){
    let action;
    if(owner()){
      action=document.createElement("button");action.textContent="Delete recording";
      action.onclick=()=>{target=event;el("which").textContent=label(event);el("confirm").showModal();};
    }
    row("events",label(event),action);
  }
  if(!state.events.length)row("events","No recordings are available for review.");
}
el("auth").onsubmit=e=>{
  e.preventDefault();
  task(async()=>{
    const data=Object.fromEntries(new FormData(el("auth")));el("auth").reset();
    await request("/api/login","POST",data);await load();
  });
};
el("logout").onclick=()=>task(async()=>{await request("/api/logout","POST");signedOut();});
el("refresh").onclick=()=>task(load);
el("cancel").onclick=()=>el("confirm").close();
el("confirm").onclose=()=>{target=null;el("which").textContent="";};
el("remove").onclick=()=>{
  if(!target||!owner())return;
  const id=target.id;target=null;el("confirm").close();
  task(async()=>{
    const result=await request("/api/events/"+encodeURIComponent(id),"DELETE");
    await load();
    if(owner())message(result.cleanup==="pending"?
      "Review entry removed. File deletion was queued.":"Review entry removed. Check the local file status above.");
  });
};
el("retry").onclick=()=>task(async()=>{
  const result=await request("/api/storage/cleanup/retry","POST");
  await load();
  if(owner())message(result.cleanup==="pending"?"Retry requested. Some files were still open or unavailable.":"Retry finished. Check the local file status above.");
});
task(load);
