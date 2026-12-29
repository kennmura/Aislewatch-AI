import {$,$$,html as h,icon,action,day,date,hm,pill,cap,blank,state as s,owner,request,toast,submit,dialog,footer,confirmAction,modal,data,initials,userFields,report} from './core.js';
import {clearFilters} from './inbox.js';

export async function manage(page,refresh){
  const db=s.db;
  const content=$('#content');
  if(page==='team'){
    const members=await request('/team');if(page!==s.page)return;
    content.innerHTML=`<div class="area"><div class="block"><h3>Store access</h3>
    <p>Reviewers can play, download and review clips. Owners can also manage cameras, retention and accounts.</p>
    ${members.map(u=>`<div class="record"><div class="avatar">${initials(u.name)}</div><div class="flex"><b>${h(u.name)}${s.user.id===u.id?' (you)':''}</b><p>${h(u.username)}</p></div>
    ${pill(u.role)}${s.user.id===u.id?'':`<div data-member="${h(u.id)}">${action('remove-user','trash-2','','plain','Remove '+u.name)}</div>`}</div>`).join('')}
    </div></div>`;
  }
  if(page==='activity'){
    const log=await request('/audit');if(page!==s.page)return;
    const events=db.events;
    const counts=['pending','flagged','dismissed','uncertain'].map(k=>[cap(k==='uncertain'?'unsure':k),events.filter(e=>e.status===k).length]);
    content.innerHTML=`<div class="area"><div class="block"><h3>Review activity</h3>
      <p>${events.length<db.total_events?'Latest '+events.length+' of ':''}${db.total_events} retained events${db.demo?' · Includes samples':''}</p>
      <div class="counts">${counts.map(([n,v])=>`<div><strong>${v}</strong>${n}</div>`).join('')}</div>
      <h3>Last seven days</h3>
      <div class="week">${Array.from({length:7},(_,i)=>{
        const d=new Date();d.setDate(d.getDate()-6+i);
        const es=events.filter(e=>date(e.created_at)===date(d));
        return `<div class="bar"><span>${d.toLocaleDateString(undefined,{weekday:'short'})}</span><div><div style="width:${100*es.length/Math.max(1,events.length)}%"></div></div><b>${es.length}</b></div>`;
      }).join('')}</div>
      <h3>Audit log</h3><p>Latest 500 actions · up to 90 days</p>
      <input id="logQuery" type="search" aria-label="Search log" placeholder="Search actions, users or records">
      <div id="log"></div></div></div>`;
    const show=()=>{
      const q=$('#logQuery').value.toLowerCase();
      $('#log').innerHTML=log.filter(r=>[r.action,r.actor,r.target].join(' ').toLowerCase().includes(q)).map(r=>
        `<div class="record"><div class="flex"><b>${h(r.action)}</b><p>${h(r.actor)}${r.target?' · '+h(r.target):''}</p></div>
          <small>${day(r.created_at)} · ${hm(r.created_at)}</small></div>`).join('')||blank('search','No actions found');
    };$('#logQuery').oninput=show;show();
  }
  if(page==='settings'){
    const rights=db.entitlement;
    const count=db.cameras.filter(c=>c.enabled).length;
    const train=db.training_examples>=20&&db.flagged_examples>=5&&db.dismissed_examples>=5;
    content.innerHTML=`<div class="area"><div class="block">
    ${owner()?`<h3>Store and retention</h3>
    <form id="preferences">
      <div class="pair"><label>Store name<input name="store" maxlength="80" required value="${h(db.store)}"></label>
      <label>Keep events for (days)<input name="retention_days" type="number" min="1" max="90" required value="${db.retention_days}"></label></div>
      <p class="fine">Older events, review notes and clips expire automatically. Export anything you need first.</p>
      <div>${action('','check','Save settings','dark','','submit')}</div></form><hr>
      <h3>Processing</h3><p>${h(cap(rights.plan))} · ${rights.managed?h(cap(rights.status))+' · ':''}${count} of ${rights.camera_limit} active sources</p>
      <p>Clips are stored and analyzed here. Authorized playback can also reach a configured owner phone. Keep the server running while monitoring.</p>
      <hr><h3>Review priority</h3>
      <p>${db.model_trained?'Trained':'Untrained'} · ${db.training_examples} eligible reviews · ${db.flagged_examples} flagged · ${db.dismissed_examples} dismissed</p>
      <p>Train a local model to sort the inbox by your team’s past decisions. It needs 20 reviews, with at least 5 flagged and 5 dismissed. Samples and unsure decisions are excluded. Every event still needs review.</p>
      ${train?action('train','sliders-horizontal',db.model_trained?'Retrain ranking':'Train ranking'):''}<hr>`:''}
      <h3>Your account</h3><p>${h(s.user.name)} · ${h(s.user.username)} · ${cap(s.user.role)}</p>
      <div class="row wrap">${action('password','key-round','Change password')}${action('notices','bell','Notifications')}${action('logout','log-out','Sign out')}</div>
      ${db.demo&&owner()?`<hr><h3>Sample data</h3><p>Sample events use fictional records and one geometric test pattern. Remove them before monitoring a real store.</p>${action('clear-demo','trash-2','Remove samples')}`:''}
      </div></div>`;
    if($('#preferences'))$('#preferences').onsubmit=ev=>submit(ev,async f=>{
      const v=data(f);v.retention_days=Number(v.retention_days);
      const save=async()=>{await request('/settings','PATCH',v);await refresh();await manage('settings',refresh);toast('Settings saved.')};
      if(v.retention_days<db.retention_days)return confirmAction('Reduce retention?',`All events older than ${v.retention_days} day(s) will be permanently removed.`,'Save and delete',save);
      await save();
    });
  }
}
export async function handleManage(key,el,refresh,go){
  if(key==='team-add'){
    dialog('Add a team member',`<form>${userFields()}<label>Access<select name="role"><option value="reviewer">Reviewer</option><option value="owner">Owner</option></select></label>
    <p class="fine">Owners can manage all users and data. Share credentials privately and ask the new user to change their password.</p>
    ${footer('Add member','user-plus')}</form>`);
    $('form',modal).onsubmit=ev=>submit(ev,async f=>{await request('/team','POST',data(f));modal.close();await manage('team',refresh);toast('Account created.')});
  }
  if(key==='remove-user'){
    const id=el.closest('[data-member]').dataset.member;
    return confirmAction('Remove this account?','Their sessions will close. Existing review history stays in the store.','Remove',async()=>{
      await request('/team/'+id,'DELETE');await manage('team',refresh);toast('Account removed.');
    });
  }
  if(key==='password'){
    dialog('Change password',`<form>
    <label>Current password<input required name="current_password" type="password" autocomplete="current-password"></label>
    <label>New password<input required name="password" minlength="12" maxlength="128" type="password" autocomplete="new-password" placeholder="At least 12 characters"></label>
    ${footer('Update password','check')}</form>`);
    $('form',modal).onsubmit=ev=>submit(ev,async f=>{await request('/password','POST',data(f));modal.close();toast('Password changed. Other sessions closed.')});
  }
  if(key==='clear-demo'){
    return confirmAction('Remove all samples?','The four sample cameras and their events will be removed. Your recordings, real cameras and account settings will stay.','Remove samples',async()=>{
      await request('/clear-demo','POST');clearFilters();s.drafts.clear();await refresh();go('inbox');toast('Samples removed.');
    });
  }
  if(key==='train'){
    const r=await request('/train','POST');await refresh();await manage('settings',refresh);
    toast(r.trained?'Model trained. Choose Local review priority in the inbox filters.':'More reviews are needed.');
  }
}
