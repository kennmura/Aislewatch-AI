/* Pure annotation rules. Never opens a video or reads browser storage. */
"use strict";
const Mark34 = (() => {
  const schema = "aislewatch.mark34.v1";
  const visibility = ["clear", "partial", "hidden", "uncertain"];
  const events = ["none", "pickup", "same_shelf", "different_shelf", "basket", "cart", "other", "unresolved"];
  const idPattern = /^[a-zA-Z0-9_-]{1,32}$/;
  const byteLimit = 256 * 1024 * 1024;
  function requireThat(ok,message) { if (!ok) throw new Error(message); }
  function exact(v,keys) {
    requireThat(v && typeof v==="object" && !Array.isArray(v) &&
      Object.keys(v).sort().join(" ")===keys.split(" ").sort().join(" ") &&
      Object.keys(v).length===keys.split(" ").length && keys.split(" ").every(k=>Object.hasOwn(v,k)),
      "The annotation file has missing or unexpected fields.");
  }
  function number(n,max) {return Number.isSafeInteger(n) && n>0 && n<=max;}
  function frameCount(seconds,num,den) {
    requireThat(number(num,1000000) && number(den,1000000) && num/den>=1 && num/den<=60,
      "Set a frame rate from 1 to 60 fps using positive whole numbers.");
    const n=Math.round(seconds*num/den);
    requireThat(number(n,18000),"Choose a clip with 1 to 18,000 frames at this frame rate.");
    return n;
  }
  function checkBox(box,v) {
    return Array.isArray(box) && box.length===4 && box.every(Number.isSafeInteger) &&
      box[0]>=0 && box[1]>=0 && box[2]<=v.width && box[3]<=v.height &&
      box[0]<box[2] && box[1]<box[3];
  }
  function visible(mark) {return mark.visibility==="clear" || mark.visibility==="partial";}
  function progress(track) {
    const a=track.marks;
    if(!a.length) return {gap:null,missing:0,ready:false,reason:"Add a box or visibility mark."};
    const span=a.at(-1).frame-a[0].frame+1;
    const gap=a.findIndex((m,i)=>i && m.frame!==a[i-1].frame+1);
    if(gap>0) return {gap:a[gap-1].frame+1,missing:span-a.length,ready:false,reason:"Review the missing frames first."};
    if(!a.some(visible)) return {gap:null,missing:0,ready:false,reason:"At least one visible box is needed."};
    const pickups=a.filter(m=>m.event==="pickup");
    const destinations=a.filter(m=>events.indexOf(m.event)>=2);
    const good=pickups.length<=1 && destinations.length<=1 &&
      (!destinations.length || (pickups.length===1 && pickups[0].frame<destinations[0].frame));
    return {gap:null,missing:0,ready:good,reason:good?"": "Use at most one pickup and one later outcome, or no events for a distractor."};
  }
  function validate(doc,source,seconds) {
    exact(doc,"schema video tracks training_consent");
    const v=doc.video;
    requireThat(doc.schema===schema && typeof doc.training_consent==="boolean","Unsupported annotation format.");
    exact(v,"sha256 bytes width height fps_num fps_den frames timing_verified");
    requireThat(typeof v.sha256==="string" && /^[a-f0-9]{64}$/.test(v.sha256) &&
      number(v.bytes,byteLimit) && number(v.width,4096) && number(v.height,4096) &&
      typeof v.timing_verified==="boolean" && ["sha256","bytes","width","height"].every(k=>v[k]===source[k]),
      "These annotations belong to a different video.");
    requireThat(v.frames===frameCount(seconds,v.fps_num,v.fps_den),"Frame count and duration disagree.");
    requireThat(Array.isArray(doc.tracks) && doc.tracks.length<=100,"Use at most 100 product tracks.");
    const ids=new Set();
    let count=0;
    for(const t of doc.tracks) {
      exact(t,"id reviewed marks");
      requireThat(typeof t.id==="string" && idPattern.test(t.id) && !ids.has(t.id) &&
        typeof t.reviewed==="boolean" && Array.isArray(t.marks),"Invalid or duplicate track ID.");
      ids.add(t.id);
      let prev=-1;
      for(const m of t.marks) {
        exact(m,"frame box visibility event");
        requireThat(++count<=100000 && Number.isInteger(m.frame) && m.frame>prev && m.frame<v.frames,
          "Frames must be unique, in order and within this video. Limit 100,000 marks.");
        prev=m.frame;
        requireThat(visibility.includes(m.visibility) && events.includes(m.event),"Unsupported visibility or event.");
        requireThat(visible(m)?checkBox(m.box,v):(m.box===null && ["none","unresolved"].includes(m.event)),
          "Check the visible box. Hidden or uncertain positions must have no box or claimed action.");
      }
      requireThat(!t.reviewed || progress(t).ready,"A reviewed track has missing frames or inconsistent events.");
    }
    requireThat(!doc.training_consent || (v.timing_verified && doc.tracks.length>0 && doc.tracks.every(t=>t.reviewed)),
      "Training consent requires verified timing and complete review.");
    return doc;
  }
  function find(track,frame) {
    let l=0,r=track.marks.length;
    while(l<r){const m=(l+r)>>1;if(track.marks[m].frame<frame) l=m+1;else r=m;}
    return l;
  }
  function at(track,frame) {
    const m=track?.marks[track && find(track,frame)];
    return m?.frame===frame?m:null;
  }
  function put(track,frame,mark) {
    const i=find(track,frame);
    track.marks.splice(i,track.marks[i]?.frame===frame?1:0,...(mark?[mark]:[]));
    track.reviewed=false;
  }
  function adjusted(box,action,dx,dy,v) {
    const [x,y,u,w]=box;
    const clamp=(value,a,b)=>Math.round(Math.max(a,Math.min(b,value)));
    if(action==="move"){
      const mx=clamp(dx,-x,v.width-u),my=clamp(dy,-y,v.height-w);
      return [x+mx,y+my,u+mx,w+my];
    }
    return [action.includes("w")?clamp(x+dx,0,u-1):x,
            action.includes("n")?clamp(y+dy,0,w-1):y,
            action.includes("e")?clamp(u+dx,x+1,v.width):u,
            action.includes("s")?clamp(w+dy,y+1,v.height):w];
  }
  function clock(video) {
    const rate=video.fps_num/video.fps_den;
    let last=-1;
    const checkError="Timing mismatch or dropped preview frame. Check FPS and retry in a foreground tab. Variable-rate clips stay drafts.";
    return {
      see(t) {
        const n=Math.round(t*rate);
        requireThat(Number.isFinite(t) && Math.abs(t*rate-n)<.05 && n===last+1 && n<video.frames,checkError);
        last=n;
        return n;
      },
      finish(seconds) {
        requireThat(last===video.frames-1 && Math.abs(seconds*rate-video.frames)<.1,checkError);
        return true;
      }
    };
  }
  return {schema,visibility,events,idPattern,byteLimit,frameCount,validate,checkBox,progress,at,find,put,adjusted,clock};
})();
if(typeof module!=="undefined") module.exports=Mark34;
