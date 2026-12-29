"use strict";
(() => {
  const M=Mark34,$=id=>document.getElementById(id);
  const player=$("video"), canvas=$("overlay"), ctx=canvas.getContext("2d");
  const fields=["x1","y1","x2","y2"];
  const colors=["#89f4c1","#ffd065","#a0c4ff","#ff94a6","#dda3ff","#ebff75"];
  let url="",source=null,doc=null,current=0,selected=0,dirty=false,drag=null,scan=null;
  let undo=[],checked=false,loading=false,pendingFrame=null,count=0,editingCoords=false;
  const track=()=>doc?.tracks[selected];
  const mark=()=>M.at(track(),current);
  const fps=()=>doc.video.fps_num/doc.video.fps_den;
  const total=()=>doc.tracks.reduce((n,t)=>n+t.marks.length,0);
  const markable=()=>doc && !loading && player.paused && !player.seeking && player.readyState>=2;
  function note(text="") {
    $("status").textContent=text;
    $("status").hidden=!text;
  }
  function handle(f) {
    return async (...args)=>{try{await f(...args);}catch(err){note(err.message||"Unable to finish that action.");}};
  }
  function on(id,event,f){$(id).addEventListener(event,handle(f));}
  function click(id,f){on(id,"click",f);}
  function setDirty(v){
    dirty=v;
    $("dirty").textContent=!doc?"No file":v?"Unsaved changes":"Saved locally";
  }
  function resetPermission(){
    $("consent").checked=false;
    $("confirmTime").checked=false;
    if(doc){doc.training_consent=false;doc.video.timing_verified=false;}
  }
  function stopScan(){
    if(!scan)return;
    const {video,timeout}=scan;
    scan=null;
    clearTimeout(timeout);
    video.pause();
    video.removeAttribute("src");
    video.load();
    video.remove();
  }
  function invalidate(){
    stopScan();
    resetPermission();
    checked=false;
    setDirty(true);
    $("timingInfo").textContent="Check the constant frame rate after editing. A variable frame rate can shift boxes and must stay in draft.";
    note();
  }
  function fresh(num,den) {
    const frames=M.frameCount(player.duration,num,den);
    return {schema:M.schema,video:{...source,fps_num:num,fps_den:den,frames,timing_verified:false},training_consent:false,tracks:[]};
  }
  function hasRate() {
    return doc && +$("num").value===doc.video.fps_num && +$("den").value===doc.video.fps_den;
  }
  function permission() {
    const t=track();
    const progress=t?M.progress(t):null;
    $("review").checked=!!t?.reviewed;
    $("review").disabled=!progress?.ready || editingCoords;
    $("reviewHint").textContent=progress?.reason||"Leave events blank for a nearby product without a pickup.";
    $("confirmTime").disabled=!checked;
    $("checkTime").disabled=!doc || !hasRate() || loading || editingCoords;
    $("checkTime").textContent=scan?"Stop check":"Check timing";
    $("clockState").textContent=scan?"Checking…":doc?.video.timing_verified?"Verified":checked?"Confirm":"Unchecked";
    $("clockState").classList.toggle("on",!!doc?.video.timing_verified);
    const reviewed=doc?.tracks.filter(t=>t.reviewed).length||0;
    const all=reviewed>0 && reviewed===doc?.tracks.length;
    const can=all && doc.video.timing_verified && hasRate();
    $("consent").disabled=!can;
    if(!can) $("consent").checked=false;
    if(doc) doc.training_consent=can && $("consent").checked;
    $("consentState").textContent=doc?.training_consent?"Allowed":"Off";
    $("consentState").classList.toggle("on",!!doc?.training_consent);
    $("eligibility").textContent=!doc?"Drafts save without training permission.":
      !all?reviewed+" of "+doc.tracks.length+" tracks reviewed. Complete each track to continue.":
      !can?"Check and confirm frame timing before giving permission.":
      doc.training_consent?"Permission applies to this file only.":"Optional. Leave off to save a draft.";
  }
  function timecode(frame) {
    const ms=Math.round(frame*1000/fps());
    return String(Math.floor(ms/60000)).padStart(2,"0")+":"+String(Math.floor(ms/1000)%60).padStart(2,"0")+"."+String(ms%1000).padStart(3,"0");
  }
  function samePoint(box,x,y){return box && x>=box[0] && x<=box[2] && y>=box[1] && y<=box[3];}
  function handles(b){
    const [l,t,r,d]=b,c=(l+r)/2,m=(t+d)/2;
    return [["nw",l,t],["n",c,t],["ne",r,t],["e",r,m],["se",r,d],["s",c,d],["sw",l,d],["w",l,m]];
  }
  function draw(){
    if(!doc)return;
    ctx.clearRect(0,0,source.width,source.height);
    const scale=source.width/Math.max(1,canvas.clientWidth);
    for(const t of [...doc.tracks.filter(v=>v!==track()),track()]){
      if(!t)continue;
      const active=t===track(), m=M.at(t,current);
      const box=active && drag?drag.preview:m?.box;
      if(!box)continue;
      const [x,y,u,v]=box,color=colors[doc.tracks.indexOf(t)%colors.length];
      ctx.save();
      ctx.lineWidth=(active?2.4:1.5)*scale;
      ctx.strokeStyle=color;
      ctx.fillStyle=color+"19";
      ctx.fillRect(x,y,u-x,v-y);
      if(!active || m?.visibility==="partial")ctx.setLineDash([6*scale,4*scale]);
      ctx.strokeRect(x,y,u-x,v-y);
      ctx.setLineDash([]);
      ctx.font="600 "+12*scale+"px Segoe UI, sans-serif";
      const text=t.id,h=20*scale,w=Math.min(source.width,ctx.measureText(text).width+13*scale);
      const l=Math.max(0,Math.min(x,source.width-w)),top=y>h+scale?y-h:y;
      ctx.fillStyle=color;ctx.fillRect(l,top,w,h);
      ctx.fillStyle="#102727";ctx.fillText(text,l+6*scale,top+14*scale,w-9*scale);
      if(active){
        ctx.lineWidth=scale;
        for(const [,cx,cy] of handles(box)){
          ctx.fillStyle=color;ctx.strokeStyle="#122426";
          ctx.fillRect(cx-4*scale,cy-4*scale,8*scale,8*scale);
          ctx.strokeRect(cx-4*scale,cy-4*scale,8*scale,8*scale);
        }
      }
      ctx.restore();
    }
  }
  function resize(){
    if(!doc)return;
    const width=Math.min($("screen").clientWidth,window.innerHeight*.65*source.width/source.height);
    $("media").style.width=width+"px";
    const density=Math.min(2,window.devicePixelRatio||1);
    canvas.width=Math.max(1,Math.round(width*density));
    canvas.height=Math.max(1,Math.round(width*density*source.height/source.width));
    ctx.setTransform(canvas.width/source.width,0,0,canvas.height/source.height,0,0);
    draw();
  }
  new ResizeObserver(resize).observe($("screen"));
  window.addEventListener("resize",resize);
  function rail(){
    const box=$("ticks"),frag=document.createDocumentFragment();
    const seen=new Set();
    for(const m of track()?.marks||[]){
      const pct=m.frame/Math.max(1,doc.video.frames-1);
      const key=Math.floor(pct*500)+(m.event!=="none"?501:0);
      if(seen.has(key))continue;
      seen.add(key);
      const tick=document.createElement("i");tick.style.left=pct*100+"%";
      if(m.event!=="none") tick.className="action";
      frag.append(tick);
    }
    box.replaceChildren(frag);
  }
  function renderFrame(){
    if(!doc)return;
    if(editingCoords){
      editingCoords=false;
      $("save").disabled=loading;
      if(!track()?.reviewed)permission();
    }
    $("scrub").value=current;
    $("frame").value=current;
    $("time").textContent=timecode(current);
    $("frameTitle").lastChild.textContent="Frame "+current;
    const m=mark();
    fields.forEach((id,i)=>{$(id).value=m?.box?.[i]??"";});
    $("visibility").value=m?.visibility||"clear";
    $("event").value=m?.event||"none";
    $("event").disabled=!m;
    $("erase").disabled=!m;
    $("copy").disabled=!m || current>=doc.video.frames-1;
    $("back").disabled=current===0;
    $("next").disabled=current===doc.video.frames-1;
    $("editing").disabled=!track()||!markable();
    $("move").disabled=!m;
    $("undo").disabled=!undo.length;
    $("prevMark").disabled=!track()?.marks.length || current<=track().marks[0].frame;
    $("nextMark").disabled=!track()?.marks.length || current>=track().marks.at(-1).frame;
    draw();
  }
  function render(){
    $("load").disabled=$("save").disabled=$("transport").disabled=$("timingControls").disabled=loading||!doc;
    $("open").disabled=$("replace").disabled=loading;
    $("add").disabled=loading || !doc || doc.tracks.length>=100;
    $("replace").hidden=!doc;
    $("drop").hidden=!!doc;
    $("media").hidden=!doc;
    $("total").textContent=doc?.tracks.length||0;
    $("empty").hidden=!!track();
    if(!doc){$("editing").disabled=true;$("moveRow").hidden=true;permission();return;}
    const t=track(),progress=t?M.progress(t):null;
    $("track").replaceChildren(...doc.tracks.map((v,i)=>new Option(v.id+(v.reviewed?" ✓":""),i)));
    $("track").value=selected;
    $("moveRow").hidden=doc.tracks.length<2;
    $("moveTo").replaceChildren(...doc.tracks.flatMap((v,i)=>i!==selected?[new Option("To "+v.id,i)]:[]));
    $("summary").textContent=t?.marks.length?t.marks.length+" marked · "+t.marks[0].frame+" – "+t.marks.at(-1).frame:"No marks yet";
    $("jump").disabled=progress?.gap==null;
    $("jump").textContent=progress?.missing?progress.missing+" missing →":"Find gap";
    $("fileInfo").textContent=source.width+" × "+source.height+" · "+Number(fps().toFixed(3))+" fps · "+doc.video.frames+" frames";
    $("last").textContent="/ "+(doc.video.frames-1);
    $("frame").max=$("scrub").max=doc.video.frames-1;
    renderFrame();permission();rail();
  }
  function seek(n){
    if(!doc || !Number.isFinite(n))return;
    drag=null;
    const dest=Math.max(0,Math.min(doc.video.frames-1,Math.round(n)));
    pendingFrame=dest;
    player.pause();
    current=dest;
    player.currentTime=Math.min(player.duration-.00001,(dest+.25)/fps());
    renderFrame();
  }
  function install(next){
    doc=next;undo=[];count=total();selected=0;drag=null;current=0;
    resetPermission();checked=false;
    $("num").value=doc.video.fps_num;$("den").value=doc.video.fps_den;
    canvas.width=source.width;canvas.height=source.height;
    fields.forEach((id,i)=>$(id).max=i%2?source.height:source.width);
    if(!doc.tracks.length)doc.tracks.push({id:"item-1",marks:[],reviewed:false});
    $("timingInfo").textContent="Set the source rate before labeling. Variable frame rate can shift boxes and must stay in draft.";
    render();resize();seek(0);
  }
  function leave(){return !dirty || confirm("Replace these annotations? Export JSON first to keep your edits.");}
  async function openVideo(file){
    if(!file || loading)return;
    if(file.size>M.byteLimit || file.size===0)throw new Error("Choose a nonempty video up to 256 MiB.");
    if(!crypto.subtle)throw new Error("Use a current desktop browser with local file fingerprint support.");
    if(!leave())return;
    player.pause();stopScan();loading=true;render();
    note("Opening locally and checking the video fingerprint…");
    const nextURL=URL.createObjectURL(file);
    const probe=document.createElement("video");
    let timeout;
    try{
      const metadata=new Promise((resolve,reject)=>{
        timeout=setTimeout(()=>reject(new Error("Video metadata timed out.")),15000);
        probe.onloadedmetadata=resolve;
        probe.onerror=()=>reject(new Error("Cannot decode this local file. Try H.264 MP4 or WebM."));
        probe.muted=true;probe.preload="metadata";probe.src=nextURL;
      });
      const [,digest]=await Promise.all([metadata,file.arrayBuffer().then(buf=>crypto.subtle.digest("SHA-256",buf))]);
      const width=probe.videoWidth,height=probe.videoHeight;
      if(width<1 || height<1 || Math.max(width,height)>4096 || !Number.isFinite(probe.duration) || probe.duration<=0)
        throw new Error("Choose a playable clip with known duration and dimensions up to 4096 × 4096.");
      const rate=Math.min(30,Math.floor(18000/probe.duration));
      const frames=M.frameCount(probe.duration,rate,1);
      source={sha256:Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,"0")).join(""),bytes:file.size,width,height};
      if(url)URL.revokeObjectURL(url);
      url=nextURL;
      player.onloadedmetadata=()=>{
        player.onloadedmetadata=null;
        loading=false;
        $("title").textContent=file.name;
        install({schema:M.schema,video:{...source,fps_num:rate,fps_den:1,frames,timing_verified:false},training_consent:false,tracks:[]});
        setDirty(false);$("dirty").textContent="New draft";
        note("Set the recording’s FPS below before labeling. "+rate+" fps is a starting value only.");
      };
      player.src=url;
    }catch(e){
      URL.revokeObjectURL(nextURL);loading=false;render();throw e;
    }finally{
      clearTimeout(timeout);
      probe.removeAttribute("src");probe.load();
    }
  }
  function record(f){
    undo.push(f);if(undo.length>40)undo.shift();
    invalidate();render();
  }
  function update(m,where=current){
    const t=track();
    if(!t || !markable())return;
    const old=M.at(t,where);
    if(!old && m && count>=100000)throw new Error("This draft already has 100,000 marks.");
    const delta=Number(!!m)-Number(!!old);
    M.put(t,where,m);count+=delta;
    record(()=>{M.put(t,where,old);count-=delta;selected=doc.tracks.indexOf(t);return where;});
  }
  function setBox(box){
    if(!M.checkBox(box,source))throw new Error("Use native pixels inside the video with X1 < X2 and Y1 < Y2.");
    update({frame:current,box,visibility:$("visibility").value==="partial"?"partial":"clear",event:mark()?.event||"none"});
  }
  function copyNext(){
    if(!markable() || !mark() || current===doc.video.frames-1)return;
    const target=current+1;
    if(M.at(track(),target)){seek(target);note("This frame already has a mark. It was kept.");return;}
    update({...mark(),frame:target,event:"none"},target);
    seek(target);
  }
  function changeVisibility(value){
    const old=mark();
    if(["hidden","uncertain"].includes(value)){
      if(old?.box && !confirm("Remove this frame’s box and any visible action?"))return renderFrame();
      update({frame:current,box:null,visibility:value,event:old?.event==="unresolved"?"unresolved":"none"});
    } else if(old?.box)update({...old,visibility:value});
    else note("Draw the visible area or enter its coordinates to set this mark.");
  }
  function skipMark(delta){
    const t=track();
    if(!t?.marks.length)return;
    const i=M.find(t,current);
    const target=t.marks[delta<0?i-1:i+(mark()?1:0)];
    if(target)seek(target.frame);
  }
  function undoEdit(){
    if(!undo.length || !markable())return;
    const frame=undo.pop()();
    invalidate();render();seek(frame);
  }
  function newTrack(){
    if(!doc || doc.tracks.length>=100)return;
    player.pause();
    let n=1;
    while(doc.tracks.some(t=>t.id==="item-"+n))n++;
    doc.tracks.push({id:"item-"+n,marks:[],reviewed:false});
    selected=doc.tracks.length-1;
    undo=[];invalidate();render();
  }
  function checkTime(){
    if(scan){stopScan();permission();$("timingInfo").textContent="Timing check stopped.";return;}
    if(!doc || !hasRate())return;
    player.pause();resetPermission();checked=false;setDirty(true);
    if(!player.requestVideoFrameCallback){permission();throw new Error("Timing verification needs a browser with video frame callbacks. Save a draft instead.");}
    const v=document.createElement("video");
    v.className="scanner";v.muted=true;v.playsInline=true;v.preload="auto";
    document.body.append(v);
    const run=scan={video:v,timeout:null};
    const verifier=M.clock(doc.video),n=doc.video.frames;
    permission();note();
    const fail=(message)=>{
      if(scan!==run)return;
      stopScan();permission();
      $("timingInfo").textContent=message;
    };
    function watchdog(){
      clearTimeout(run.timeout);
      run.timeout=setTimeout(()=>fail("Preview stalled. Retry in the foreground or save a draft."),10000);
    }
    const tick=(_,meta)=>{
      if(scan!==run)return;
      try {
        const frame=verifier.see(meta.mediaTime);
        if(frame%5===0 || frame===n-1) $("timingInfo").textContent="Checking "+(frame+1)+" / "+n+" · Keep this tab visible.";
        watchdog();v.requestVideoFrameCallback(tick);
      }catch(e){fail(e.message);}
    };
    v.onended=()=>{
      if(scan!==run)return;
      try{
        checked=verifier.finish(v.duration);stopScan();
        $("timingInfo").textContent="All "+n+" preview timestamps matched. Confirm against the source before enabling training permission.";
        permission();
      }catch(e){fail(e.message);}
    };
    v.onerror=()=>fail("Frame check failed. Save annotations as a draft.");
    v.requestVideoFrameCallback(tick);
    v.src=url;v.playbackRate=Math.max(.25,Math.min(1,15/fps()));
    $("timingInfo").textContent="Starting a local timing check…";
    watchdog();
    v.play().catch(()=>fail("Playback unavailable. Retry the local check."));
  }
  function point(e){
    const r=canvas.getBoundingClientRect();
    return [Math.max(0,Math.min(source.width,Math.round((e.clientX-r.left)*source.width/r.width))),
      Math.max(0,Math.min(source.height,Math.round((e.clientY-r.top)*source.height/r.height)))];
  }
  function tool(x,y){
    const box=mark()?.box;
    if(!box)return "new";
    const distance=8*source.width/canvas.clientWidth;
    for(const [name,u,v] of handles(box)) if(Math.hypot(x-u,y-v)<=distance)return name;
    return samePoint(box,x,y)?"move":"new";
  }
  on("overlay","pointerdown",e=>{
    if(!track()||e.button!==0 || drag)return;
    if(!player.paused){player.pause();return;}
    if(!markable())return;
    const [x,y]=point(e);
    let action=tool(x,y);
    if(action==="new" && !e.shiftKey){
      const other=doc.tracks.findIndex(t=>t!==track() && samePoint(M.at(t,current)?.box,x,y));
      if(other>=0){selected=other;render();return;}
    }
    const old=mark()?.box;
    drag={x,y,box:old,preview:old,action,id:e.pointerId};
    canvas.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  on("overlay","pointermove",e=>{
    const [x,y]=point(e);
    if(!drag){
      const action=tool(x,y);
      canvas.style.cursor=action==="new"?"crosshair":action==="move"?"move":action+"-resize";return;
    }
    if(drag.id!==e.pointerId)return;
    drag.preview=drag.action==="new"?
      [Math.min(x,drag.x),Math.min(y,drag.y),Math.max(x,drag.x),Math.max(y,drag.y)]:
      M.adjusted(drag.box,drag.action,x-drag.x,y-drag.y,source);
    draw();
  });
  on("overlay","pointerup",e=>{
    if(!drag||drag.id!==e.pointerId)return;
    const box=drag.preview;
    drag=null;
    if(M.checkBox(box,source) && String(box)!==String(mark()?.box))setBox(box);
    draw();
  });
  for(const event of ["pointercancel","lostpointercapture"])on("overlay",event,()=>{drag=null;draw();});
  for(const id of ["open","replace"])click(id,()=>$("videoInput").click());
  click("load",()=>$("jsonInput").click());
  on("videoInput","change",e=>{const file=e.target.files[0];e.target.value="";return openVideo(file);});
  on("jsonInput","change",async e=>{
    const file=e.target.files[0];e.target.value="";
    if(!file||!doc)return;
    if(file.size>20*1024*1024)throw new Error("This annotation file exceeds 20 MiB.");
    let next;
    try{next=JSON.parse(await file.text());}catch{throw new Error("Choose a valid annotation JSON file.");}
    M.validate(next,source,player.duration);
    if(!leave())return;
    stopScan();
    for(const t of next.tracks)t.reviewed=false;
    install(next);setDirty(true);
    note("Loaded locally. Recheck each track and timing. Training permission is off.");
  });
  click("save",()=>{
    if(!doc)return;
    M.validate(doc,source,player.duration);
    const a=document.createElement("a");
    const data=URL.createObjectURL(new Blob([JSON.stringify(doc)],{type:"application/json"}));
    a.href=data;a.download="aislewatch-"+source.sha256.slice(0,12)+(doc.training_consent?"-reviewed":"-draft")+".json";
    a.click();
    setTimeout(()=>URL.revokeObjectURL(data),30000);
    setDirty(false);$("dirty").textContent="Export requested";
    note("JSON export requested. Check the download before closing. No video was included.");
  });
  document.addEventListener("dragover",e=>{e.preventDefault();if(!loading)$("screen").classList.add("hover");});
  document.addEventListener("dragleave",e=>{if(!e.relatedTarget)$("screen").classList.remove("hover");});
  document.addEventListener("drop",handle(e=>{
    e.preventDefault();$("screen").classList.remove("hover");
    if(e.dataTransfer.files.length!==1)throw new Error("Drop one local video at a time.");
    return openVideo(e.dataTransfer.files[0]);
  }));
  function playPause(){
    if(!doc)return;
    if(!player.paused){player.pause();return;}
    if(scan){note("Finish or stop the timing check before playback.");return;}
    if(current===doc.video.frames-1){current=0;player.currentTime=0;}
    player.playbackRate=+$("speed").value;
    return player.play();
  }
  function playing(){
    const paused=player.paused;
    $("play").setAttribute("aria-label",paused?"Play":"Pause");
    $("playIcon").setAttribute("d",paused?"M6 3v18l15-9z":"M5 4h5v16H5zm9 0h5v16h-5z");
    renderFrame();
  }
  on("video","play",()=>{
    pendingFrame=null;playing();
    const poll=()=>{
      if(player.paused||!doc)return;
      const next=Math.min(doc.video.frames-1,Math.floor(player.currentTime*fps()+1e-5));
      if(next!==current){current=next;renderFrame();}
      requestAnimationFrame(poll);
    };
    poll();
  });
  on("video","pause",()=>{
    if(doc && !loading && pendingFrame===null)seek(Math.min(doc.video.frames-1,Math.floor(player.currentTime*fps()+1e-5)));
    playing();
  });
  on("video","seeked",()=>{pendingFrame=null;renderFrame();});
  on("video","loadeddata",()=>renderFrame());
  on("video","error",()=>{stopScan();loading=false;render();note("Local playback failed. Export any draft before changing video.");});
  click("play",playPause);
  click("next",()=>seek(current+1));click("back",()=>seek(current-1));
  click("prevMark",()=>skipMark(-1));click("nextMark",()=>skipMark(1));
  on("scrub","input",e=>seek(+e.target.value));
  on("frame","change",e=>seek(+e.target.value));
  on("speed","change",e=>{player.playbackRate=+e.target.value;});
  click("apply",()=>{
    const rate=+$("num").value,den=+$("den").value;
    if(hasRate()){permission();return;}
    const next=fresh(rate,den);
    if(count && !confirm("Changing FPS clears these annotations to prevent misalignment. Export a draft first. Continue?"))return;
    stopScan();install(next);setDirty(true);note("Frame rate changed. Check timing after labeling.");
  });
  for(const id of ["num","den"])on(id,"input",()=>{invalidate();permission();});
  click("checkTime",checkTime);
  on("confirmTime","change",e=>{
    doc.video.timing_verified=checked && e.target.checked;setDirty(true);permission();
  });
  click("add",newTrack);
  on("track","change",e=>{selected=+e.target.value;render();});
  click("rename",()=>{
    $("idInput").value=track().id;$("idError").textContent="";$("idDialog").showModal();$("idInput").select();
  });
  click("idCancel",()=>$("idDialog").close());
  on("idForm","submit",e=>{
    e.preventDefault();
    const name=$("idInput").value;
    if(!M.idPattern.test(name) || doc.tracks.some(t=>t!==track() && t.id===name)){
      $("idError").textContent="Choose a unique short ID.";return;
    }
    const t=track(),old=t.id,frame=current;
    $("idDialog").close();
    if(old===name)return;
    t.id=name;t.reviewed=false;
    record(()=>{t.id=old;t.reviewed=false;selected=doc.tracks.indexOf(t);return frame;});
  });
  click("remove",()=>{
    if(!confirm("Delete this entire track and its marks?"))return;
    const lost=doc.tracks.splice(selected,1)[0];
    count-=lost.marks.length;
    if(!doc.tracks.length)doc.tracks.push({id:"item-1",marks:[],reviewed:false});
    selected=Math.max(0,selected-1);undo=[];invalidate();render();
  });
  click("jump",()=>{const frame=M.progress(track()).gap;if(frame!==null)seek(frame);});
  for(const id of fields)on(id,"input",()=>{
    editingCoords=true;track().reviewed=false;invalidate();permission();
    $("save").disabled=true;
    $("reviewHint").textContent="Select Set box to apply these coordinates before moving to another frame.";
  });
  click("setBox",()=>setBox(fields.map(id=>$(id).valueAsNumber)));
  click("copy",copyNext);click("undo",undoEdit);
  click("erase",()=>{if(mark())update(null);});
  on("visibility","change",e=>changeVisibility(e.target.value));
  on("event","change",e=>{
    const value=e.target.value;
    if(!mark()?.box && !["none","unresolved"].includes(value)){
      renderFrame();throw new Error("A pickup or known destination needs a visible product box.");
    }
    update({...mark(),event:value});
  });
  click("move",()=>{
    const to=doc.tracks[+$("moveTo").value],from=track(),frame=current,old=mark();
    if(!to || !old || to===from)return;
    if(M.at(to,frame))throw new Error("That track already has a mark here. Resolve it first.");
    M.put(from,frame,null);M.put(to,frame,old);selected=doc.tracks.indexOf(to);
    record(()=>{M.put(to,frame,null);M.put(from,frame,old);selected=doc.tracks.indexOf(from);return frame;});
  });
  on("review","change",e=>{
    track().reviewed=e.target.checked && M.progress(track()).ready;
    $("consent").checked=false;setDirty(true);render();
  });
  on("consent","change",()=>{setDirty(true);permission();});
  document.addEventListener("keydown",handle(e=>{
    if(!doc || loading || $("idDialog").open || e.altKey ||
       ["INPUT","SELECT","TEXTAREA"].includes(e.target.tagName))return;
    if((e.ctrlKey||e.metaKey) && e.key.toLowerCase()==="z"){e.preventDefault();undoEdit();return;}
    if(e.ctrlKey||e.metaKey)return;
    if(e.key==="Escape"){drag=null;draw();return;}
    if(e.key===" " && e.target.tagName==="BUTTON")return;
    if(e.key===" "){e.preventDefault();return playPause();}
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
      e.preventDefault();seek(current+(e.key==="ArrowLeft"?-1:1));return;
    }
    if(!markable())return;
    if(e.key==="[" || e.key==="]"){e.preventDefault();skipMark(e.key==="["?-1:1);}
    if(e.key.toLowerCase()==="c"){e.preventDefault();copyNext();}
    if(e.key.toLowerCase()==="h"){e.preventDefault();changeVisibility("hidden");}
  }));
  window.addEventListener("beforeunload",e=>{if(dirty){e.preventDefault();e.returnValue=true;}});
  window.addEventListener("pagehide",e=>{if(!e.persisted){stopScan();if(url)URL.revokeObjectURL(url);}});
  render();
})();
