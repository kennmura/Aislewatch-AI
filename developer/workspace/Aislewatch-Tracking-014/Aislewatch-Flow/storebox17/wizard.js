import {dialog,footer,request,modal,submit,toast} from './core.js';

export function setupCamera(refresh,go) {
  dialog('Connect a camera',`<form id="setupCamera" autocomplete="off">
    <section class="connection-fields">
    <p class="fine">Use a read-only account on the store network. Saving leaves monitoring paused.</p>
    <div class="pair"><label>Camera name<input id="camName" required maxlength="80" placeholder="Aisle 4"></label>
      <label>Location (optional)<input id="camPlace" maxlength="80" placeholder="North wall"></label></div>
    <div id="sourceFields">
      <label>Camera or recorder<select id="kind">
        <option value="url">Paste an RTSP address</option>
        <option value="onvif">ONVIF · Find video profiles</option>
        <option value="hikvision">Hikvision camera or NVR</option>
        <option value="dahua">Dahua camera or DVR / NVR</option>
        <option value="reolink">Reolink camera or NVR</option>
        <option value="axis">Axis camera or encoder</option>
        <option value="custom">Other RTSP camera or recorder</option>
        <option value="usb">USB camera or capture card</option>
      </select></label>
      <div data-modes="url"><label>Private RTSP address<input id="url" type="password" maxlength="2048" autocomplete="off" placeholder="rtsp://192.168.1.20:554/stream"></label></div>
      <div class="pair" data-modes="hikvision dahua reolink axis custom onvif">
        <label>Camera or recorder IP<input id="host" maxlength="15" inputmode="decimal" placeholder="192.168.1.20"></label>
        <label data-modes="hikvision dahua reolink axis custom">RTSP port<input type="number" id="port" min="1" max="65535" value="554"></label>
        <label data-modes="onvif">ONVIF port<input type="number" id="service_port" min="1" max="65535" value="80"></label>
      </div>
      <div data-modes="onvif"><label class="tick"><input type="checkbox" id="tls">Use HTTPS with a trusted certificate</label></div>
      <div class="pair" data-modes="hikvision dahua reolink axis">
        <label>Recorder channel<input id="channel" type="number" min="1" max="256" value="1"></label>
        <label data-modes="hikvision dahua reolink">Video quality<select id="stream"><option value="sub">Substream · Lower load</option><option value="main">Main stream</option></select></label>
      </div>
      <label data-modes="custom">Stream path<input type="password" id="path" autocomplete="off" placeholder="/stream1" maxlength="1024"></label>
      <div class="pair" data-modes="hikvision dahua reolink axis custom onvif">
        <label>Read-only user<input id="username" maxlength="256" autocomplete="off"></label>
        <label>Password<input id="password" maxlength="256" type="password" autocomplete="new-password"></label>
      </div>
      <div class="pair" data-modes="onvif"><button type="button" id="find">Find profiles</button><label>Media profile<select id="profile"></select></label></div>
      <label data-modes="usb">Video device<input id="device" maxlength="128" placeholder="USB Video Device or /dev/video0"><span class="fine">Use the exact Windows DirectShow video name or Linux V4L2 device path.</span></label>
    </div>
    </section>
    <section class="connection-check">
    <div class="row"><b>Check the view</b><button type="button" id="tryCamera">Test video</button></div>
    <div class="localFrame"><span>Local preview</span><img id="trial" draggable="false" alt="Local camera preview" hidden>
      <div id="zoneBox" hidden></div></div>
    <div id="areaControls" hidden><div class="row"><b id="selectedArea">Full frame</b><button class="small" type="button" id="resetArea">Reset</button></div>
      <span class="fine">Drag on the preview to select a shelf. Saved clips still show the full frame.</span></div>
    <span role="status" class="fine" id="result">No connection yet</span>
    <label class="tick"><input id="correct" type="checkbox" required disabled><span>This is the correct view. The full frame is approved for recording.</span></label>
    </section>
    ${footer('Save paused camera','check')}
  </form>`,'camera-setup');
  const form=document.getElementById('setupCamera');
  const field=id=>form.querySelector('#'+id);
  const save=form.querySelector('button[type=submit]');
  const fields=field('sourceFields'),preview=field('trial'),status=field('result');
  let ticket='',pending=false,revision=0;
  let zone=[0,0,1,1],origin=null;
  const outline=field('zoneBox');
  function setArea(box){
    zone=box;
    const [left,top,w,h]=box.map(n=>n*100+'%');
    Object.assign(outline.style,{left,top,width:w,height:h});
    outline.hidden=box[2]===1&&box[3]===1;
    field('selectedArea').textContent=outline.hidden?'Full frame':'Shelf area';
    field('correct').checked=false;
    ready();
  }
  const point=e=>{
    const b=preview.getBoundingClientRect();
    return [(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height].map(n=>Math.min(1,Math.max(0,n)));
  };
  preview.onpointerdown=e=>{
    if(!e.isPrimary||e.button!==0||!ticket)return;
    e.preventDefault();preview.setPointerCapture(e.pointerId);origin=point(e);
  };
  preview.onpointermove=e=>{
    if(!origin||!e.isPrimary)return;
    const [x,y]=point(e),[a,b]=origin;
    setArea([Math.min(x,a),Math.min(y,b),Math.abs(x-a),Math.abs(y-b)]);
  };
  preview.onpointerup=e=>{
    if(!origin||!e.isPrimary)return;
    preview.onpointermove(e);origin=null;
    if(Math.min(zone[2],zone[3])<.05){
      setArea([0,0,1,1]);status.textContent='Drag an area at least 5% wide and high.';
    }
  };
  preview.onpointercancel=()=>{origin=null;setArea([0,0,1,1])};
  field('resetArea').onclick=()=>setArea([0,0,1,1]);
  function clear(message='Test this input before saving.'){
    revision++;
    ticket='';save.disabled=true;
    origin=null;setArea([0,0,1,1]);field('areaControls').hidden=true;
    preview.hidden=true;preview.removeAttribute('src');
    field('correct').checked=false;field('correct').disabled=true;
    status.textContent=message;
  }
  function sync(){
    const kind=field('kind').value;
    fields.querySelectorAll('[data-modes]').forEach(e=>e.hidden=!e.dataset.modes.split(' ').includes(kind));
    fields.querySelectorAll('input,select,button').forEach(el=>el.disabled=!!el.closest('[hidden]'));
    clear();
  }
  fields.addEventListener('input',ev=>{
    if(ev.target.id!=='profile')field('profile').replaceChildren();
    if(ev.target.id==='tls')field('service_port').value=ev.target.checked?'443':'80';
    sync();
  });
  field('kind').onchange=sync;
  function settings(){
    const result={};
    fields.querySelectorAll('input,select').forEach(el=>{
      if(!el.disabled) result[el.id]=el.type==='number'?Number(el.value):el.type==='checkbox'?el.checked:el.value;
    });
    return result;
  }
  function ready(){save.disabled=!ticket||!field('correct').checked||pending}
  field('correct').onchange=ready;
  async function run(profiles){
    if(pending)return;
    clear(profiles?'Looking for profiles…':'Checking video…');
    const r=revision;pending=true;
    try{
      const opts=settings();
      if(!profiles&&opts.kind==='onvif'&&!opts.profile)throw Error('Choose Find profiles first.');
      const got=await request('/setup/video/'+(profiles?'profiles':'test'),'POST',opts);
      if(revision!==r||!form.isConnected||!modal.open)return;
      if(profiles){
        field('profile').replaceChildren(...got.profiles.map(p=>new Option(p.label,p.token)));
        status.textContent='Choose a profile and test the video.';
      }else{
        ticket=got.ticket;
        preview.src='data:image/jpeg;base64,'+got.preview;
        preview.hidden=false;field('correct').disabled=false;
        field('areaControls').hidden=false;
        status.textContent='Video received · '+got.frames+' frames · '+got.sample_ms+' ms';
      }
    }catch(e){if(revision===r)clear(e.message)}
    finally{pending=false;ready()}
  }
  field('tryCamera').onclick=()=>run(false);
  field('find').onclick=()=>run(true);
  sync();
  modal.addEventListener('close',()=>{
    clear();fields.querySelectorAll('input').forEach(el=>el.value='');
  },{once:true});
  form.onsubmit=ev=>submit(ev,async()=>{
    if(!ticket||!field('correct').checked)throw Error('Test video and verify the view again.');
    try {
      await request('/setup/video/save','POST',{ticket,name:field('camName').value,location:field('camPlace').value,zone});
    }catch(e){clear(e.message);throw e}
    modal.close();await refresh();go('cameras');toast('Saved and paused. Start monitoring only with authorization.');
  }).finally(ready);
}
