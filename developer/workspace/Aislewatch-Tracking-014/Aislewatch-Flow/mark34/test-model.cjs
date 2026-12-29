"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const M=require("./model.js");
const source={sha256:"1".repeat(64),bytes:412,width:320,height:240};
const video={...source,fps_num:30,fps_den:1,frames:30,timing_verified:false};
const row=(frame,event="none",visibility="clear",box=[10,20,70,80])=>({frame,event,visibility,box});
const track=(...marks)=>({id:"item-1",reviewed:false,marks});
const example=()=>({schema:M.schema,video:structuredClone(video),training_consent:false,
  tracks:[track(row(0,"pickup"),row(1,"basket"))]});
const check=d=>M.validate(d,source,1);

test("ID correction, ordered replacement and deletion reset review",()=>{
  const t=track(row(2));t.reviewed=true;
  M.put(t,0,row(0));M.put(t,1,row(1));M.put(t,1,row(1,"pickup"));
  assert.deepEqual(t.marks.map(m=>m.frame),[0,1,2]);
  assert.equal(t.reviewed,false);
  assert.equal(M.at(t,1).event,"pickup");
  M.put(t,1,null);assert.equal(M.at(t,1),null);
  assert.equal(M.progress(t).gap,1);
});
test("native xyxy offsets, boundaries, east edge and northwest handle",()=>{
  const b=[3,5,50,90];
  assert.deepEqual(M.adjusted(b,"move",500,-20,video),[273,0,320,85]);
  assert.deepEqual(M.adjusted(b,"nw",500,200,video),[49,89,50,90]);
  assert.deepEqual(M.adjusted(b,"e",5,2,video),[3,5,55,90]);
  for(const r of [[3,5,321,90],[3,5,4,5],[.1,5,6,7],[false,1,2,3],[1,2,3,Infinity]])
    assert.equal(M.checkBox(r,video),false);
});
test("draft gaps accepted, reviewed gaps and sparse consent rejected",()=>{
  const d=example();d.tracks[0].marks[1].frame=29;
  assert.equal(check(d),d);d.tracks[0].reviewed=true;
  assert.throws(()=>check(d));d.tracks[0].reviewed=false;d.training_consent=true;
  assert.throws(()=>check(d));
});
test("uncertain and hidden only with no inferred box or confirmed event",()=>{
  const d=example();
  for(const vis of ["hidden","uncertain"]){
    d.tracks[0].marks[1]=row(1,"basket",vis,null);assert.throws(()=>check(d));
    d.tracks[0].marks[1]=row(1,"unresolved",vis);assert.throws(()=>check(d));
    d.tracks[0].marks[1]=row(1,"unresolved",vis,null);assert.equal(check(d),d);
  }
});
test("complete review with permission only after timing verification",()=>{
  const d=example();
  d.tracks.push({id:"other-2",reviewed:true,marks:[row(1,"none","partial")]});
  d.tracks[0].reviewed=true;d.training_consent=true;
  assert.throws(()=>check(d));d.video.timing_verified=true;
  assert.equal(check(d),d);
  for(const event of ["same_shelf","different_shelf","basket","cart","other","unresolved","none"]){
    d.tracks[0].marks[1].event=event;assert.equal(check(d),d);
  }
  d.tracks[0].marks[1].event="pickup";assert.throws(()=>check(d));
  d.tracks[0].marks=[row(0,"cart"),row(1,"pickup")];assert.throws(()=>check(d));
});
test("reject malformed, substituted and duplicate inputs",()=>{
  for(const change of [
    d=>d.video.sha256="0".repeat(64), d=>d.video.frames=5,d=>d.video.width=50,
    d=>d.training_consent=1,d=>d.video.timing_verified="yes",d=>d.video.raw="embedded",
    d=>d.tracks.push(d.tracks[0]),d=>d.tracks[0].id="<img>",
    d=>d.tracks[0].marks[1].frame=0,d=>d.tracks[0].marks[1].frame=30,
    d=>d.tracks[0].marks.reverse(),d=>d.tracks[0].marks[1].event="guilty",
    d=>d.tracks[0].marks[0].visibility="guess",d=>d.schema="new"
  ]){const d=example();change(d);assert.throws(()=>check(d));}
});
test("reject duplicate, missing, drifting and irregular presentation timestamps",()=>{
  for(const seq of [[0,0],[0,2/30],[.0019],[0,1/30,2/30+.01],[NaN]]){
    const clock=M.clock(video);
    assert.throws(()=>seq.forEach(t=>clock.see(t)));
  }
  const c=M.clock(video);c.see(0);assert.throws(()=>c.finish(1));
});
test("fractional FPS and bounded clip sizing",()=>{
  const v={...video,fps_num:30000,fps_den:1001};
  const c=M.clock(v);
  for(let i=0;i<30;i++)assert.equal(c.see(i*1001/30000),i);
  assert(c.finish(1.001));
  assert.equal(M.frameCount(1.001,30000,1001),30);
  assert.throws(()=>M.frameCount(1,61,1));
  assert.throws(()=>M.frameCount(1,1,0));
  assert.throws(()=>M.frameCount(601,30,1));
});
