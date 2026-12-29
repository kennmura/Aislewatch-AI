'use strict';
const $ = selector => document.querySelector(selector);
const player = $('video');
const key = /^#event=(test|[0-9a-f]{32})$/.exec(location.hash)?.[1];
const path = '/viewer/events/' + key;
let epoch = 0;
let expire;

function clearMedia() {
  clearTimeout(expire);
  $('#event').hidden = true;
  $('#angles').replaceChildren();
  player.pause();
  player.removeAttribute('src');
  player.load();
  for (const field of ['#camera', '#time', '#reason']) $(field).textContent = '';
}
function error(message, retry=false) {
  $('#loading').hidden = true;
  $('#error').textContent = message;
  $('#error').hidden = false;
  $('#retry').hidden = !retry;
}
function reset() {
  $('#error').hidden = $('#retry').hidden = true;
}
async function post(endpoint, data={}) {
  return fetch('/viewer/' + endpoint, {method:'POST', cache:'no-store', credentials:'same-origin',
    headers:{'Content-Type':'application/json', 'X-Aislewatch':'1'}, body:JSON.stringify(data)});
}
async function openEvent(){
  const run = ++epoch;
  reset();
  clearMedia();
  $('#loading').hidden = false;
  $('#login').hidden = true;
  if (!key) return error('Open the private video link in your store notification.');
  try {
    const res = await fetch(path, {cache:'no-store',credentials:'same-origin'});
    const data = await res.json();
    if (run !== epoch) return;
    $('#loading').hidden = true;
    if (res.status === 401){
      $('#login').hidden = false;
      $('#logout').hidden = true;
      return;
    }
    if (!res.ok) return error(data.detail || 'Video unavailable.', true);
    $('#logout').hidden = $('#event').hidden = false;
    $('#type').textContent = key === 'test' ? 'Test notification' : 'Activity for review';
    $('#camera').textContent = data.camera_name;
    $('#time').textContent = data.created_at ? 'Saved ' + new Date(data.created_at).toLocaleString() : '';
    $('#reason').textContent = data.reason;
    player.src = path + '/clip';
    const angles = $('#angles');
    if (data.stage==='closed') $('#type').textContent = 'Closed · ' + (data.closed_reason==='paid'?'Payment verified':'Item returned');
    else if (data.priority==='high') $('#type').textContent = 'High priority · Check exit footage';
    else if (data.priority==='immediate') $('#type').textContent = 'Immediate review';
    if (data.evidence==='extending'){
      const more=document.createElement('button');
      more.textContent='Refresh for extended clip';
      more.onclick=openEvent;
      angles.append(more);
    }
    if (data.views?.length){
      const clips=[{id:key,camera_name:data.camera_name},...data.views];
      for(const v of clips){
        const button=document.createElement('button');
        button.textContent=v.camera_name;
        button.onclick=()=>{
          player.pause();
          player.src='/viewer/events/'+v.id+'/clip';
          $('#camera').textContent=v.camera_name;
          $('#reason').textContent=v.id===key?data.reason:'Related footage. Check timing and item continuity with staff.';
          $('#time').textContent=v.id===key?'Saved '+new Date(data.created_at).toLocaleString():'Related clip';
        };
        angles.append(button);
      }
    }
    expire = setTimeout(() => { clearMedia(); openEvent(); }, data.remaining * 1000);
  } catch {
    if (run === epoch) error('Check the private store connection and try again.', true);
  }
}
$('#login').onsubmit = async ev => {
  ev.preventDefault();
  reset();
  const form = ev.currentTarget;
  const button = $('form button');
  button.disabled = true;
  try {
    const res = await post('login', Object.fromEntries(new FormData(form)));
    if (!res.ok) return error((await res.json()).detail || 'Check your sign-in details.');
    form.reset();
    await openEvent();
  } catch { error('Check the private store connection before signing in again.'); }
  finally { button.disabled = false; }
};
$('#logout').onclick = async () => {
  ++epoch;
  clearMedia();
  reset();
  try {
    if (!(await post('logout')).ok) throw Error();
    $('#logout').hidden = true;
    $('#login').hidden = false;
  } catch { error('Sign-out could not be confirmed. Reconnect and tap Sign out again.'); }
};
player.onerror = () => {
  if (!$('#event').hidden) error('Playback stopped. Check your connection and sign-in.', true);
};
$('#retry').onclick = openEvent;
window.addEventListener('hashchange', () => location.reload());
window.addEventListener('pageshow', e => { if (e.persisted) location.reload(); });
openEvent();
