import {$,$$,html as h,icon,action,day,hm,pill,media,blank,state as s,owner,request,toast,submit,dialog,footer,confirmAction,modal,report,data} from './core.js';
import {clearFilters} from './inbox.js';

const preview=c=>'/api/cameras/'+c.id+'/preview';
const streaming=c=>c.preview_ready!==false&&['online','processing','demo'].includes(c.status);
const help={
  error:'Check the source, FFmpeg and disk space. Import a supported file to retry.',
  reconnecting:'Retrying automatically. Check the address, camera credentials and RTSP settings.',
  blocked:'Processing paused. Check the subscription and source limit in Settings.',
  connecting:'Waiting for the first frame…',
  paused:'Start monitoring to see a fresh frame.',
  complete:'Analysis complete. The uploaded copy was removed.',
  canceled:'The analysis was stopped.'
};
export function cameras(){
  const items=[...s.db.cameras].reverse().sort((a,b)=>Number(a.demo)-Number(b.demo));
  const c=$('#content');
  if(!items.length){c.innerHTML=blank('cctv','No cameras connected','Cameras and imported recordings will appear here.',owner()?action('add','plus','Add camera','dark'):'');return}
  const oldScroll=c.scrollTop;
  c.innerHTML=`<div class="area"><div class="camera-grid">${items.map(cam=>{
    const events=s.db.events.filter(e=>e.camera_id===cam.id);
    const src=streaming(cam)?preview(cam):events.length?media(events[0],'poster'):'';
    const label=cam.demo?'Sample':cam.live?'RTSP':'Recording';
    return `<article class="camera" data-camera="${h(cam.id)}">
      <div class="frame">${icon('video',32)}${src?`<img alt="${h(cam.name)}" src="${src}">`:''}
        <small>${label}${src&&!streaming(cam)?' · Last event':''}</small>
      </div>
      <div class="cardText">
        <div class="row"><h3>${h(cam.name)}</h3>${pill(cam.status)}</div>
        <p class="fine">${cam.location?h(cam.location)+' · ':''}${h(modes[cam.analysis]||'Shelf activity')} · ${day(cam.updated_at)}, ${hm(cam.updated_at)}</p>
        ${help[cam.status]?`<p class="fine">${help[cam.status]}</p>`:''}
        <div class="row cardActions">
          ${action('cam-events','inbox',events.length+' event'+(events.length===1?'':'s'),'small')}
          <div class="flex"></div>
          ${owner()&&!cam.demo?`${cam.live||cam.enabled?action(cam.enabled?'cam-stop':'cam-start',cam.enabled?'pause':'play','','small',cam.enabled?'Stop processing':'Start monitoring'):''}
          ${cam.analysis?.startsWith('pilot_')?action('cam-audit','history','','plain small','Replay summary'):''}
          ${cam.live?action('cam-edit','sliders-horizontal','','small','Edit camera and zone'):''}
          ${action('cam-delete','trash-2','','plain small','Remove source')}`:''}
        </div>
      </div></article>`;
  }).join('')}</div></div>`;
  $$('.frame img').forEach(img=>img.onerror=()=>{img.hidden=true});
  c.scrollTop=oldScroll;
}
export function updateFrames(){
  for (let cam of s.db.cameras.filter(c=>c.status==='online'||c.status==='processing')){
    const im=$(`[data-camera="${cam.id}"] img`);
    if(im){im.onload=()=>im.hidden=false;im.src=preview(cam)+'?t='+Date.now()}
  }
}
function editZone(start){
  let z=start.slice(0,4),origin,previous,route=false,current=0;
  let shelvesOnly=false,pilot=false,boundary=null;
  let single=start.length===4?z:[0,0,1,1], areas=[];
  if(start.length>4)for(let i=0;i<start.length;i+=4)areas.push(start.slice(i,i+4));
  const box=$('#zone'),area=$('#bounds'),values=$$('.coord');
  const picker=$('#areaPicker'),editor=$('#routeEditor'),reset=$('#resetZone');
  const name=i=>i===-1?'End of coverage':i===areas.length-1?'Basket':'Shelf '+(i+1);
  function rect(el,bounds){
    const [left,top,width,height]=bounds.map(n=>n*100+'%');
    Object.assign(el.style,{left,top,width,height});
  }
  function paint(){
    area.hidden=!z;
    if(z)rect(area,z);
    area.textContent=route?name(current):'';
    if(!z){values.forEach(el=>el.value='');return}
    values.forEach((el,i)=>el.value=+(100*z[i]).toFixed(2));
  }
  function saveCurrent(){
    if(route&&current===-1)boundary=z;else if(route)areas[current]=z;else single=z;
  }
  function show(i){
    current=i;z=route?(i===-1?boundary:areas[i]):single;
    editor.hidden=!route;
    $('#areaHelp').textContent=shelvesOnly?'Draw each monitored shelf. An item may return to any shelf. Basket placements will stay open in this mode.':'Draw one to five separate shelves and the fixed basket. A return anywhere on any monitored shelf counts.';
    if(pilot)$('#areaHelp').textContent+=' Mark the end of monitored coverage only if visible. Leave it blank to keep pickups internal. Draw each rectangle separately.';
    reset.textContent=route?'Clear area':'Full frame';
    area.classList.toggle('route-active',route);
    $$('.route-outline',box).forEach(el=>el.remove());
    if(route){
      picker.innerHTML=(shelvesOnly?areas.slice(0,-1):areas).map((b,n)=>`<option value="${n}">${name(n)}${b?'':' · Draw area'}</option>`).join('');
      if(pilot)picker.insertAdjacentHTML('beforeend','<option value="-1">End of coverage (optional)</option>');
      picker.value=String(i);
      if(pilot&&i!==-1&&boundary){
        const outline=document.createElement('div');
        outline.className='route-outline';outline.textContent=name(-1);
        rect(outline,boundary);box.append(outline);
      }
      $('#removeShelf').disabled=i===-1||areas.length===2||i===areas.length-1;
      $('#addShelf').disabled=areas.length>=6;
      areas.forEach((bounds,n)=>{
        if(n===i||!bounds||(shelvesOnly&&n===areas.length-1))return;
        const outline=document.createElement('div');
        outline.className='route-outline';outline.textContent=name(n);
        rect(outline,bounds);box.append(outline);
      });
    }
    paint();
  }
  picker.onchange=()=>{saveCurrent();show(Number(picker.value))};
  $('#addShelf').onclick=()=>{
    if(areas.length>=6)return;
    saveCurrent();areas.splice(-1,0,null);show(areas.length-2);
  };
  $('#removeShelf').onclick=()=>{
    if(current===-1||areas.length<=2||current===areas.length-1)return;
    areas.splice(current,1);show(0);
  };
  const bound=n=>Math.min(1,Math.max(0,n));
  function pt(ev){
    const r=box.getBoundingClientRect();
    return [bound((ev.clientX-r.x)/r.width),bound((ev.clientY-r.y)/r.height)];
  }
  function move(ev){
    if(!origin)return;
    const [a,b]=origin,[x,y]=pt(ev);
    z=[Math.min(a,x),Math.min(b,y),Math.abs(x-a),Math.abs(y-b)];paint();
  }
  box.onpointerdown=ev=>{previous=z;origin=pt(ev);box.setPointerCapture(ev.pointerId)};
  box.onpointermove=move;
  box.onpointerup=ev=>{
    if(!origin)return;
    move(ev);origin=null;
    if(z[2]<.05||z[3]<.05){z=previous;toast('Drag a rectangle at least 5% wide and high.')}
    saveCurrent();show(current);
  };
  box.onpointercancel=()=>{origin=null;z=previous;paint()};
  reset.onclick=()=>{z=route?null:[0,0,1,1];saveCurrent();show(current)};
  values.forEach((input,i)=>input.onchange=()=>{
    if(!z)z=[0,0,.1,.1];
    z[i]=Math.max(i>1?.05:0,Math.min(i>1?1:.95,Number(input.value)/100));
    z[2]=Math.min(z[2],1-z[0]);z[3]=Math.min(z[3],1-z[1]);saveCurrent();show(current);
  });
  const read=()=>{
    saveCurrent();
    const requested=shelvesOnly?areas.slice(0,-1):areas;
    if(route&&requested.includes(null)){
      show(requested.indexOf(null));
      throw Error('Draw the '+name(current).toLowerCase()+' before saving.');
    }
    return (route?requested.flat():z).map(n=>Math.round(n*100000)/100000);
  };
  read.boundary=()=>pilot&&boundary?boundary.map(n=>Math.round(n*100000)/100000):null;
  read.setRoute=(on,only=false,isPilot=false)=>{
    saveCurrent();route=on;shelvesOnly=only;pilot=isPilot;
    if(route&&!areas.length)areas=[single[2]===1&&single[3]===1?null:single.slice(),null];
    show(0);
  };
  return read;
}
const modes={standard:'Shelf activity',pilot_shelves:'Experimental replay · shelves',pilot_basket:'Experimental replay · shelves and basket',item_tracks:'Track products · shelves and basket',item_shelves:'Track products · shelves only',ensemble_ml:'Ensemble ML · lab comparison',temporal_ml:'Temporal ML · lab comparison',placement_hint:'Untagged item · placement hints',interaction_ml:'Motion ML · lab clip',interaction:'Reach, torso and bag cues',shelf_ml:'Shelf motion ML (local fit)',wrist_path:'Wrist path ML (inbox only)',wrist_fit:'Wrist path ML (local fit)',sequence:'Handling pattern · lab only',checkout:'Person entering checkout zone',exit:'Person entering exit zone',tag_route:'Tagged item · shelves and basket',tag_shelf:'Tagged item · shelf',tag_basket:'Tagged item · basket area',tag_checkout:'Tagged item · checkout',tag_exit:'Tagged item · exit'};
function cameraForm(mode,cam,refresh,go){
  const upload=mode==='upload',edit=!!cam;
  const title=upload?'Import video':edit?'Edit camera':'Add camera';
  dialog(title,`<form id="camform">
    ${upload?`<label>Recording<input type="file" name="file" required accept="video/*,.mkv,.avi,.ts"></label>
    <p class="fine">Use authorized footage up to 256 MiB. Analysis covers up to 30 minutes or 120 events. To test, select samples/shelf-test.mp4.</p>`:''}
    <div class="pair"><label>${upload?'Recording':'Camera'} name<input name="name" required maxlength="80" placeholder="Beverage aisle" value="${h(cam?.name)}"></label>
    <label>Location (optional)<input name="location" maxlength="80" placeholder="East wall" value="${h(cam?.location)}"></label></div>
    ${!edit&&!upload?`<label>Private RTSP address<input name="url" type="password" required maxlength="2048" autocomplete="off" placeholder="rtsp://192.168.1.10:554/stream"></label>
    <p class="fine">Use an authorized camera on your store network. Include read-only credentials if required. When connected, choose Edit camera to draw the shelf area.</p>`:''}
    ${edit||upload?`<div><div class="row"><b>Watch zone</b><button id="resetZone" type="button" class="plain small">Full frame</button></div>
      <div id="routeEditor" hidden>
        <label>Area to draw<select id="areaPicker"></select></label>
        <div class="row wrap"><button type="button" id="addShelf" class="small">Add shelf</button>
          <button type="button" id="removeShelf" class="small">Remove shelf</button></div>
        <p class="fine" id="areaHelp">Select each shelf and the fixed basket, then draw its rectangle. Keep areas separate. A return anywhere on any monitored shelf counts.</p>
      </div>
      <div id="zone"><span class="fine">${upload?'Choose a video to preview its first frame.':'No preview. Use coordinates or start the camera first.'}</span>
        ${edit&&cam.status==='online'?`<img src="${preview(cam)}" alt="Camera preview" draggable="false">`:'<video muted playsinline preload="auto"></video>'}
        <div id="bounds"></div>
      </div>
      <p class="fine" id="zoneHint">Drag over a shelf to focus detection. Clips still show the full frame.</p>
      <details><summary>Zone coordinates (%)</summary><div class="row">${['Left','Top','Width','Height'].map(v=>`<label>${v}<input type="number" class="coord" min="0" max="100" step="any"></label>`).join('')}</div></details>
    </div>`:''}
    <label>Analysis mode<select name="analysis">${Object.entries(modes).filter(([k])=>(!['pilot_shelves','pilot_basket','placement_hint','interaction_ml','ensemble_ml','temporal_ml','item_tracks','item_shelves'].includes(k)||upload)&&(!['wrist_fit','shelf_ml'].includes(k)||s.db.systems?.[k]||cam?.analysis===k)&&(edit||upload||['standard','interaction'].includes(k))).map(([k,v])=>`<option value="${k}" ${(cam?.analysis||'standard')===k?'selected':''}>${h(v)}</option>`).join('')}</select></label>
    <p id="modeHint" class="fine"></p>
    <label>Save clips for<select name="focus"><option value="all">All detected activity</option><option value="changes" ${cam?.focus==='changes'?'selected':''}>Persistent shelf changes and wrist cues</option></select></label>
    <p class="fine">Restricting clips removes transient activity. Tag and crossing results are always retained.</p>
    <label>Sensitivity <output for="sens">${cam?.sensitivity??50}</output><input name="sensitivity" id="sens" type="range" min="1" max="100" value="${cam?.sensitivity??50}"></label>
    <p class="fine">Higher values detect smaller changes and can create more alerts.</p>
    ${footer(upload?'Analyze video':edit?'Save changes':'Connect camera',upload?'upload':edit?'check':'cctv')}
  </form>`,'wide');
  const f=$('#camform'),getZone=$('#zone')?editZone(cam?.zone||[0,0,1,1]):()=>[0,0,1,1];
  const analysis=f.elements.analysis;
  analysis.onchange=()=>{
    const k=analysis.value;
    getZone.setRoute?.(['tag_route','placement_hint','item_tracks','item_shelves','pilot_shelves','pilot_basket'].includes(k),['item_shelves','pilot_shelves'].includes(k),k.startsWith('pilot_'));
    const ready=s.db.systems||{};
    f.elements.sensitivity.closest('label').hidden=!['standard','interaction'].includes(k);
    f.elements.namedItem('focus').closest('label').hidden=!['standard','interaction'].includes(k);
    f.elements.namedItem('focus').closest('label').nextElementSibling.hidden=!['standard','interaction'].includes(k);
    f.elements.sensitivity.closest('label').nextElementSibling.hidden=!['standard','interaction'].includes(k);
    $('#modeHint').textContent=k==='standard'?'Motion and lasting changes. All new saved activity can trigger alerts.':
      k.startsWith('pilot_')?(ready.tags?'Local evaluation only. The inbox shows experimental reviews after a visible pickup reaches a marked boundary. No notifications are sent. Confirm the item from the clip.':'Install OpenCV first.'):
      k==='item_tracks'||k==='item_shelves'?(ready.tags?'Import 1–24 seconds from a fixed camera. Follow multiple visible products. Each suggested path needs review.'+' Appearance tracking only.':'Run Setup-Review first to install OpenCV.'):
      k==='ensemble_ml'?(ready.ensemble_ml?'Experimental. One 4–24 second lab clip. Fewer false alerts in testing, with more missed events than Motion ML.':'Keep the ensemble weights and install OpenCV.'):
      k==='temporal_ml'?(ready.temporal_ml?'Experimental. One 4–24 second full-frame laboratory clip. Compare results with Motion ML.':'Keep the temporal weights and install OpenCV.'):
      k==='placement_hint'?(ready.tags?'Import 4 to 24 seconds. Draw shelves and one fixed basket. Show a clear view before and after one pickup. Similar-looking items require staff confirmation.':'Install OpenCV first. See docs/VALIDATION.md.'):
      k==='interaction_ml'?(ready.interaction_ml?'Import one 4–24 second lab clip in full frame. Fixed camera framing. Saves flagged clips for manual review only.':'Install OpenCV first. See docs/VALIDATION.md.'):
      k.startsWith('tag_')?(ready.tags?'Use a different printed marker on each unit. Shelf and basket placements require a visible crossing and a brief stop. See docs/MARKERS.md.':'Install optional vision support first. See docs/MODELS.md.'):
      k==='shelf_ml'?'Draw the shelf area used for training. Local motion model. Experimental inbox review only, without automatic pushes.':
      !ready.pose?'Install local vision models first. See docs/MODELS.md.':
      k==='wrist_path'||k==='wrist_fit'?'Draw a shelf zone. Experimental same-hand review. Saves to the inbox without a push. May miss short or obscured actions. See docs/ACCURACY.md.':
      k==='sequence'?'Lab only. Draw a shelf zone. The model missed 29 of 47 staged examples and flagged 5 of 42 ordinary clips. Use for supervised tests only.':
      k==='interaction'?'Experimental. Choose the shelf only. A wrist near a bag or body prompts review. Ordinary handling can trigger it.':
      'Draw a narrow area. A crossing alone stays in the inbox for human review.';
  };
  analysis.onchange();
  $('#sens').oninput=ev=>$('output',f).value=ev.target.value;
  if(upload){
    const vid=$('video',f);let url;
    const release=()=>{if(url)URL.revokeObjectURL(url)};
    modal.addEventListener('close',release,{once:true});
    f.elements.file.onchange=()=>{
      release();const file=f.elements.file.files[0];if(!file)return;
      if(file.size>256*1024*1024){f.elements.file.value='';return report(Error('Maximum file size is 256 MiB.'))}
      if(!f.elements.name.value)f.elements.name.value=file.name.replace(/\.[^.]*$/,'').slice(0,80);
      vid.onerror=()=>{$('#zoneHint').textContent='This browser cannot preview this codec. You can still try full-frame analysis.'};
      vid.onloadeddata=()=>{$('#zoneHint').textContent='Drag to select a shelf. Clips still show the full frame.'};
      url=URL.createObjectURL(file);vid.src=url;
    };
  }
  f.onsubmit=ev=>submit(ev,async form=>{
    const obj=data(form);obj.zone=getZone();obj.sensitivity=Number(obj.sensitivity);
    if(obj.analysis.startsWith('pilot_')){
      if(!s.db.systems?.tags)throw Error('Install OpenCV for local replay.');
      const t=$('video',form).duration;
      if(Number.isFinite(t)&&(t<1||t>1800))throw Error('Choose a recording between one second and 30 minutes.');
    }
    if(['item_tracks','item_shelves'].includes(obj.analysis)){
      if(!s.db.systems?.tags)throw Error('Run Setup-Review first to install OpenCV.');
      const duration=$('video',form).duration;
      if(Number.isFinite(duration)&&(duration<1||duration>24))throw Error('Choose a 1 to 24 second clip.');
    }
    if(['interaction_ml','ensemble_ml','temporal_ml','placement_hint'].includes(obj.analysis)){
      if(obj.analysis==='placement_hint'&&!s.db.systems?.tags)throw Error('Install OpenCV first. See docs/VALIDATION.md.');
      if(obj.analysis.endsWith('_ml')&&!s.db.systems?.[obj.analysis])throw Error('Install OpenCV first. See docs/VALIDATION.md.');
      if(obj.analysis.endsWith('_ml')&&obj.zone.join(',')!=='0,0,1,1')throw Error('Choose Full frame for the lab model.');
      const duration=$('video',form).duration;
      if(Number.isFinite(duration)&&(duration<4||duration>24))throw Error('Choose one 4 to 24 second clip.');
    }
    const d=new FormData(form);d.set('zone',JSON.stringify(obj.zone));
    if(obj.analysis.startsWith('pilot_'))d.set('boundary',JSON.stringify(getZone.boundary()));
    const btn=$('button[type=submit]',form);const txt=btn.innerHTML;btn.textContent=upload?'Importing…':'Saving…';
    try{
      await request(upload?'/upload':edit?'/cameras/'+cam.id:'/cameras',edit?'PATCH':'POST',upload?d:obj);
      modal.close();await refresh();go('cameras');toast(upload?'Analysis started. New clips will appear in Inbox.':edit?'Camera updated.':'Connecting to camera.');
    }finally{btn.innerHTML=txt}
  });
}
export async function handleCameras(key,el,refresh,go){
  if(['upload','add'].includes(key))return cameraForm(key,null,refresh,go);
  const id=el.closest('[data-camera]').dataset.camera;
  const cam=s.db.cameras.find(c=>c.id===id);if(!cam)return;
  if(key==='cam-events'){clearFilters();s.tab='all';s.camera=id;go('inbox');return}
  if(key==='cam-edit')return cameraForm('edit',cam,refresh,go);
  if(key==='cam-audit'){
    const run=await request('/cameras/'+id+'/pilot');
    const complete=!!run.finished&&cam.status==='complete';
    const kinds=run.kinds;
    return dialog('Replay summary',`<section>
      <h3>${h(cam.name)}</h3>
      <p>${complete?Number(run.duration_s).toFixed(1)+' seconds processed.':'Incomplete replay. No valid score.'}
         ${run.boundary?'End of coverage marked.':'No coverage boundary. Review prompts disabled.'}</p>
      <p>Proposed pickups ${kinds.pickup||0} · Shelf returns ${kinds.shelf||0} · Basket or cart ${(kinds.basket||0)+(kinds.cart||0)}</p>
      <p>Unresolved ${kinds.unresolved||0} · Reopened ${kinds.reopen||0} · Duplicate reviews suppressed ${run.outcomes.duplicate||0}</p>
      <p>Local reviews created ${run.reviews??run.outcomes.local_inbox??0}</p>
      <p class="fine">Experimental movement counts. These can include repeated item observations. A quiet recording may contain missed events. Check the original video before making a decision.</p>
    </section>`);
  }
  if(key==='cam-delete')return confirmAction('Remove source?','Monitoring will stop. Existing event clips will remain until deleted or expired.','Remove',async()=>{
    await request('/cameras/'+id,'DELETE');await refresh();toast('Source removed.');
  });
  await request('/cameras/'+id+'/'+key.slice(4),'POST');await refresh();
}
