function presentProfiles(field,rows){
  const options=field('profile');
  const fail=()=>{throw Error('Refresh the profile list and check the recorder.');};
  options.replaceChildren();
  if(!Array.isArray(rows)||rows.length<1||rows.length>64)fail();
  const used=new Set(),counts=new Map();
  for(const item of rows){
    if(!item||typeof item.token!=='string'||!item.token||used.has(item.token)
          ||typeof item.label!=='string')fail();
    used.add(item.token);
    const group=item.source_group;
    if(Number.isInteger(group)&&group>0&&group<=64)
      counts.set(group,1+(counts.get(group)||0));
  }
  for(const item of rows){
    const group=item.source_group, n=item.alternatives;
    const valid=counts.has(group)&&counts.get(group)===n&&
      rows.every(x=>x.source_group!==group||x.alternatives===n);
    const lead=valid?'Source '+group:'Unverified source';
    const opt=new Option(lead+' · '+item.label,item.token);
    opt.dataset.encoder=typeof item.encoder==='string'?item.encoder:'Encoder details unavailable.';
    opt.dataset.message=valid?(n>1?
      'This recorder lists '+n+' profiles for source '+group+'. Choose one stream for this view. The profiles share a source.':
      'One profile listed for source '+group+' on this recorder. Verify the actual view before counting cameras.'):
      'The recorder did not identify a unique source. Check the channel and compare the views.';
    options.add(opt);
  }
  profileHelp(field);
}
function profileHelp(field){
  const el=field('profileAdvice');
  const selected=field('profile').selectedOptions[0];
  el.hidden=field('kind').value!=='onvif';
  el.textContent=el.hidden?'':selected?
    selected.dataset.message+' '+selected.dataset.encoder:
    'Find profiles to compare video settings from this recorder.';
}
