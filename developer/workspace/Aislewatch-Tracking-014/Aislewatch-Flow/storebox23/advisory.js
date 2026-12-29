// Reuse the read-only training template. All text is derived from generated measurements.
function timingAdvice(rows){
  const el = id => document.getElementById(id);
  const profile = el('profile');
  for(const r of rows){
    const opt = new Option(r.label, String(profile.length));
    opt.dataset.encoder = r.encoder;
    profile.add(opt);
  }
  const image = document.createElement('section');
  image.id = 'pictures';
  const title = document.createElement('h2');
  title.textContent = 'Picture changes';
  const report = document.createElement('p');
  report.id = 'pictureReading';
  const note = document.createElement('p');
  note.id = 'pictureNote';
  report.style.cssText='font-weight:600;margin-bottom:4px';
  note.style.cssText='font-size:15px;color:#425c55';
  image.append(title,report,note);
  el('original').after(image);
  el('rates').textContent = 'Integer clocks use the existing 10 to 60 whole seconds check. Fractional examples use exact source timestamps and a ten-second sampling grid. Motion and tracking may share frames.';
  document.querySelector('h1 + p').textContent='Check timing and picture changes separately. Clear timing alone cannot establish motion or a final placement.';
  function render(){
    const row = rows[profile.selectedIndex];
    const t = row.timing, p = row.pictures;
    profileHelp(id=>id==='kind'?{value:'onvif'}:el(id));
    el('method').open = false;
    el('counts').textContent = '';
    el('reading').textContent = 'Original rate unknown';
    el('explain').textContent = 'No original was measured. The recorder limit alone cannot establish the frame rate.';
    const rate = t.rational || Number(t.fps?.toFixed(4));
    if(t.state === 'irregular'){
      el('reading').textContent = 'Original timing interrupted';
      el('explain').textContent = t.reason==='MISSING_NATIVE' ?
        'A source frame is missing. The file contains '+t.native+' frames and the sampler returned '+t.sampled+'. No timing grid was accepted.' :
        t.reason==='UNMODELED_TAIL' ? 'An extra final image falls outside the sampling grid. Review the complete recording.' :
        'Invalid timestamps make the rate unreliable. Keep the outcome unresolved.';
    }else if(t.state === 'low'){
      el('reading').textContent = rate+' fps measured';
      el('explain').textContent = 'Too few frames for the 15 Hz motion check.';
    }else if(t.state === 'outside'){
      el('reading').textContent = rate+' fps measured';
      el('explain').textContent = 'Outside the timing experiment. Do not round or resample to force a match.';
    }else if(t.state === 'observed'){
      el('reading').textContent = rate+' fps measured';
      el('explain').textContent = t.rational ?
        t.native+' source frames over 10.01 seconds. Packet times, decoded frames and the sampler agree.' :
        'The recording covers '+t.seconds+' whole seconds at a constant rate.';
      el('counts').textContent = 'Distinct timestamps selected in each step. Motion uses '+t.counts['15']+' and tracking uses '+t.counts['10']+'. This does not establish distinct pictures.';
    }
    image.style.backgroundColor = p.state === 'repeated' ? '#fff5e1' : '';
    report.textContent = 'Picture changes unknown';
    note.textContent = 'No decoded pictures were compared.';
    if(p.state === 'repeated'){
      report.textContent='Repeated pictures. Longest run of identical images is '+p.longest_run+'.';
      note.textContent=p.equal_adjacent+' adjacent pairs matched exactly in '+p.decoded+' inspected images. A still scene can look the same as a repeated feed. Check the original during known motion and leave unclear outcomes unresolved.';
    }else if(p.state === 'changing'){
      report.textContent='No adjacent pictures matched exactly.';
      note.textContent='Compared '+p.decoded+' inspected images. Pixel differences can also come from compression or noise. Confirm item motion visually.';
    }
  }
  profile.addEventListener('change',render);
  render();
}
