// Read-only companion to the 0.18 profile guidance. Receives generated cases only.
function advisory({rates,examples}){
  const el=id=>document.getElementById(id);
  const select=el('profile');
  const field=id=>id==='kind'?{value:'onvif'}:el(id);
  for(const {label,encoder} of examples){
    const option=new Option(label,String(select.options.length));
    option.dataset.encoder=encoder;
    select.add(option);
  }
  el('rates').textContent='The timing check covers 10 to 60 whole seconds at a constant '+
    rates.join(', ')+' fps. Distinct frame positions cannot rule out duplicated pictures.';
  function refresh(){
    const row=examples[select.selectedIndex];
    const timing=row?.timing;
    el('counts').textContent='';
    el('method').open=false;
    el('reading').textContent='Original rate unknown';
    el('explain').textContent='No original was measured. Check the timestamps of an approved recording from this channel before assessing motion.';
    profileHelp(field);
    if(!timing||timing.state==='unknown')return;
    if(timing.state==='irregular'){
      el('reading').textContent='Original timing interrupted';
      el('explain').textContent='A gap or conflicting timestamps make the rate unreliable. Review an uninterrupted original. Keep the outcome unresolved.';
      return;
    }
    if(!Number.isFinite(timing.fps)||timing.fps<=0)return;
    const rate=Number(timing.fps.toFixed(4));
    if(timing.state==='low'&&timing.fps<15){
      el('reading').textContent=rate+' fps measured · too few frames';
      el('explain').textContent='The 15 Hz motion step needs more distinct frames. A higher recorder limit cannot restore missing detail.';
    }else if(timing.state==='outside'){
      el('reading').textContent=rate+' fps measured · outside the experiment';
      el('explain').textContent='This rate or duration falls outside the tested timing rules. Do not round or resample it to force a match.';
    }else if(timing.state==='observed'&&rates.includes(timing.fps)){
      el('reading').textContent=rate+' fps measured over '+timing.seconds+' seconds';
      el('explain').textContent='The timing fits this offline experiment. Sharpness, visible release and the final resting place still need review.';
      el('counts').textContent='Selected distinct source frames within each step. Motion used '+
        timing.counts['15']+' and tracking used '+timing.counts['10']+'. The steps may share images.';
    }
  }
  select.addEventListener('change',refresh);
  refresh();
}
