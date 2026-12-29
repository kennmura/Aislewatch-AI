// One in-memory generated session. There are no service endpoints or subscriptions.
function startDesk(read){
  const get=id=>document.getElementById(id), v=get('media');
  let ctx=null,active=null,version=0,current=null,view=null,poll,expiry;
  const marker=get('anchor'), dismiss=get('actions').querySelector('[value=dismissed]');
  const states={pending:'Pending',dismissed:'Dismissed',uncertain:'Unclear'};
  const names={shelf_exit:'Left shelf',shelf_seen:'Seen at shelf',basket_seen:'Seen at basket',
    basket_exit:'Left basket',gap:'View interrupted'};
  const hint=text=>get('message').textContent=text;
  function resetVideo(){
    version++;
    clearTimeout(poll);clearTimeout(expiry);
    view=null;marker.hidden=true;dismiss.disabled=true;
    v.onseeking=v.ontimeupdate=v.onplay=v.onpause=null;
    v.pause();v.removeAttribute('src');v.load();
    v.onloadedmetadata=null;v.onseeked=null;v.onerror=null;
    if(current)URL.revokeObjectURL(current);
    current=null;
    get('actions').disabled=true;
  }
  function button(label,fn){
    const b=document.createElement('button');
    b.type='button';b.textContent=label;b.onclick=fn;
    return b;
  }
  async function clip(i){
    resetVideo();
    const id=version, item=active, ref=item.timeline[i];
    hint('Loading recorded movement…');
    try{
      const identity={episode:item.episode,revision:item.revision};
      const result=await read({op:'clip',...identity,part:i});
      if(id!==version)return;
      if(!result.video)throw Error('Missing evidence');
      view=result.view;
      const stale=async()=>{
        if(id!==version)return;
        await reload();
        if(!active)hint('Record changed. Review the current version.');
      };
      const guard=async()=>{
        if(id!==version)return;
        try{
          const answer=await read({op:'alive',...identity,view});
          if(id!==version)return;
          if(!answer.ok)return stale();
          clearTimeout(expiry);
          expiry=setTimeout(stale,2200);
          poll=setTimeout(guard,600);
        }catch{return stale();}
      };
      expiry=setTimeout(stale,2200);poll=setTimeout(guard,600);
      const buf=Uint8Array.from(atob(result.video),v=>v.charCodeAt(0));
      current=URL.createObjectURL(new Blob([buf],{type:'video/mp4'}));
      const failed=()=>{if(id===version){resetVideo();hint('Video unavailable. Refresh before reviewing.');}};
      v.onerror=failed;
      v.onloadedmetadata=()=>{
        if(id!==version)return;
        if(!Number.isFinite(v.duration)||Math.abs(v.duration-ref.duration)>.04||
                ref.offset<0||ref.offset>=v.duration)return failed();
        v.currentTime=ref.offset;
      };
      const show=()=>{
        if(id!==version)return;
        const locked=!v.paused||v.seeking||v.readyState<2||Math.abs(v.currentTime-ref.offset)>.04;
        get('actions').disabled=locked;
        dismiss.disabled=locked||!result.localized;
        marker.hidden=locked||!result.localized||document.fullscreenElement!==null;
        if(locked)return hint('Select a movement to return to its recorded instant.');
        if(!result.localized)return hint('Product position unclear. Dismissal unavailable.');
        marker.style.left=(ref.anchor.x*100)+'%';
        marker.style.top=(ref.anchor.y*100)+'%';
        hint('Product '+item.episode+' is circled at '+ref.offset.toFixed(1)+' s in this clip.');
      };
      v.onseeked=v.ontimeupdate=v.onplay=v.onpause=v.onseeking=show;
      v.src=current;
    }catch{if(id===version)hint('Video unavailable. Refresh before reviewing.');}
  }
  function choose(row){
    resetVideo();active=row;
    get('detail').textContent=row?'Product '+row.episode+' · '+states[row.status]:'No product selected';
    get('history').replaceChildren();
    for(const b of get('items').children)b.setAttribute('aria-pressed',String(b.dataset.id===String(row?.episode)));
    if(!row)return;
    row.timeline.forEach((ref,i)=>{
      const suffix=ref.action.startsWith('shelf')?' '+ref.zone:'';
      get('history').append(button(names[ref.action]+suffix,()=>clip(i)));
    });
    clip(0);
  }
  function render(data,wanted){
    ctx=data;
    get('total').textContent=data.counts.pending+' pending across the inbox';
    const items=get('items');
    items.replaceChildren();
    for(const row of ctx.cards){
      const b=button('Product '+row.episode+' · '+states[row.status],()=>choose(row));
      b.dataset.id=row.episode;items.append(b);
    }
    choose(data.cards.find(x=>x.episode===wanted)||null);
  }
  async function reload(){
    resetVideo();active=null;
    get('history').replaceChildren();get('items').replaceChildren();
    get('detail').textContent='No product selected';get('total').textContent='Checking inbox';
    hint('Choose a product to review its movement.');
    const id=version;
    try{
      const out=await read({op:'load'});
      if(version===id)render(out,null);
    }catch{if(version===id)hint('Inbox unavailable.');}
  }
  for(const el of get('actions').querySelectorAll('button'))el.onclick=async()=>{
    if(!active||get('actions').disabled)return;
    const row=active,selected=view;
    resetVideo();
    const id=version;
    try{
      const data=await read({op:'review',episode:row.episode,revision:row.revision,status:el.value,view:selected});
      if(id!==version)return;
      if(data.error){
        await reload();
        hint('Record changed. Review the current version.');
      }else render(data,row.episode);
    }catch{if(id===version){resetVideo();hint('Update unavailable. Refresh to check this decision.');}}
  };
  get('reload').onclick=reload;
  document.addEventListener('visibilitychange',()=>{if(document.hidden&&active)reload();});
  document.addEventListener('fullscreenchange',()=>{if(active)reload();});
  window.addEventListener('pagehide',resetVideo);
  return reload();
}
