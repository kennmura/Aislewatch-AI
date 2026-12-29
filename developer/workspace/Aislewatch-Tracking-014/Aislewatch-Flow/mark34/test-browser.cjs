"use strict";
const {chromium}=require("playwright");
const fs=require("node:fs");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const assert=require("node:assert/strict");
const {execFileSync}=require("node:child_process");
const testdir=fs.mkdtempSync(path.join(__dirname,"sample-"));
const fixture=path.join(testdir,"control.webm");
let clip;
try{
  execFileSync("ffmpeg.exe",["-v","error","-nostdin","-n","-f","lavfi","-i",
    "testsrc2=size=320x240:duration=1:rate=10","-c:v","libvpx","-threads","1","-an",fixture]);
  clip=fs.readFileSync(fixture);
}finally{
  if(fs.existsSync(fixture))fs.unlinkSync(fixture);
  fs.rmdirSync(testdir);
}
const file={name:"generated.webm",mimeType:"video/webm",buffer:clip};
const entry=pathToFileURL(path.join(__dirname,"index.html")).href;
const {createHash}=require("node:crypto");
async function main(){
  const browser=await chromium.launch({executablePath:process.env.TEST_CHROMIUM,headless:true,
    args:["--disable-background-networking","--disable-sync","--no-first-run"]});
  try{
    const context=await browser.newContext({viewport:{width:1360,height:940},serviceWorkers:"block",acceptDownloads:true});
    await context.setOffline(true);
    const errors=[];
    context.on("request",r=>{if(!/^file:|^blob:|^data:/.test(r.url()))errors.push("external request");});
    const page=await context.newPage();
    page.on("console",m=>{if(m.type()==="error")errors.push(m.text());});
    page.on("pageerror",e=>errors.push(e.message));
    page.on("dialog",async d=>d.accept());
    page.setDefaultTimeout(5000);
    await page.goto(entry);
    const L=id=>page.locator("#"+id),click=id=>L(id).click();
    const settled=()=>page.waitForFunction(()=>!document.getElementById("editing").disabled);
    const waitAt=async n=>{await page.waitForFunction(n=>document.getElementById("frame").value==String(n),n);await settled();};
    const screenshot=async name=>{if(process.env.MARK_SCREEN)await page.screenshot({path:path.join(__dirname,name+".png"),fullPage:true});};
    const download=async()=>{
      const event=page.waitForEvent("download");
      await click("save");const d=await event;
      const text=fs.readFileSync(await d.path(),"utf8");await d.delete();
      return JSON.parse(text);
    };
    const jsonFile=o=>({name:"marks.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(o))});
    const mouse=async (x,y,u,v)=>{
      const b=await L("overlay").boundingBox();
      const move=(x,y)=>page.mouse.move(b.x+b.width*x/320,b.y+b.height*y/240);
      await move(x,y);await page.mouse.down();await move(u,v);await page.mouse.up();
    };
    await screenshot("empty");
    assert(await L("save").isDisabled());
    try {
      await L("videoInput").setInputFiles(file);
      await settled();
      await L("num").fill("10");await click("apply");await waitAt(0);
      assert.equal(await L("last").textContent(),"/ 9");
      await mouse(30,50,110,150);
      await L("event").selectOption("pickup");
      await mouse(60,80,70,90);
      await mouse(120,160,130,170);
      await click("copy");await waitAt(1);
      await L("event").selectOption("different_shelf");
      await screenshot("loaded");
      assert.equal(await L("consent").isChecked(),false);
      let draft=await download();
      assert.equal(draft.training_consent,false);
      assert.equal(draft.video.sha256,createHash("sha256").update(clip).digest("hex"));
      assert(!JSON.stringify(draft).includes(file.name));
      assert.deepEqual(draft.tracks[0].marks.map(m=>m.box),[[40,60,130,170],[40,60,130,170]]);
      assert.deepEqual(draft.tracks[0].marks.map(m=>m.event),["pickup","different_shelf"]);
      await click("add");
      await L("track").selectOption("0");await click("move");await click("undo");
      await L("track").selectOption("1");
      await click("rename");await L("idInput").fill("nearby-2");
      await page.locator("#idForm button[type=submit]").click();
      await mouse(180,100,270,200);
      await L("visibility").selectOption("partial");
      await L("review").check();
      await L("track").selectOption("0");
      await L("review").check();
      assert(await L("consent").isDisabled());
      await click("checkTime");
      await page.waitForFunction(()=>!document.getElementById("confirmTime").disabled);
      await L("confirmTime").check();await L("consent").check();
      const reviewed=await download();
      assert(reviewed.training_consent && reviewed.video.timing_verified);
      assert.deepEqual(reviewed.tracks.map(t=>t.id),["item-1","nearby-2"]);
      assert(reviewed.tracks.every(t=>t.reviewed));
      await L("x2").fill("140");
      assert(await L("save").isDisabled());
      assert(!await L("consent").isChecked());
      await click("setBox");
      assert(await L("save").isEnabled());
      assert(!await L("consent").isChecked());
      assert(!await L("confirmTime").isChecked());
      assert(!await L("review").isChecked());
      await L("jsonInput").setInputFiles(jsonFile(reviewed));await waitAt(0);
      assert(!await L("review").isChecked());
      assert(!await L("consent").isChecked());
      assert(!await L("confirmTime").isChecked());
      const bad=structuredClone(reviewed);bad.video.sha256="0".repeat(64);
      await L("jsonInput").setInputFiles(jsonFile(bad));
      await page.waitForFunction(()=>document.getElementById("status").textContent.includes("different video"));
      await click("next");await waitAt(1);
      await click("next");await waitAt(2);
      await click("next");await waitAt(3);
      await L("visibility").selectOption("hidden");
      assert(await L("review").isDisabled());
      await click("jump");await waitAt(2);
      await click("nextMark");await waitAt(3);
      await click("prevMark");await waitAt(1);
      await page.keyboard.press("ArrowRight");await waitAt(2);
      await L("visibility").selectOption("uncertain");
      assert(!await L("review").isDisabled());
      const sparse=await download();
      assert.deepEqual(sparse.tracks[0].marks.slice(2).map(m=>m.box),[null,null]);
      await click("back");await waitAt(1);
      await click("play");await page.waitForFunction(()=>document.getElementById("video").currentTime>.2);
      await click("play");await settled();
      await page.setViewportSize({width:390,height:844});
      await screenshot("mobile");
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      await page.evaluate(data=>{
        const payload=new DataTransfer();
        payload.items.add(new File([Uint8Array.from(atob(data),c=>c.charCodeAt(0))],"replacement.webm",{type:"video/webm"}));
        document.dispatchEvent(new DragEvent("drop",{dataTransfer:payload,cancelable:true,bubbles:true}));
      },clip.toString("base64"));
      await page.waitForFunction(()=>document.getElementById("total").textContent==="1");
      await waitAt(0);
      await click("checkTime");
      await page.waitForFunction(()=>document.getElementById("timingInfo").textContent.includes("mismatch"));
      assert(await L("consent").isDisabled());
      assert(await L("confirmTime").isDisabled());
      console.log("Offline Chromium checks passed. Synthetic clip only. No training.");
    } catch(e) {
      console.log("DIAGNOSTIC",errors,await L("status").innerText(),await L("timingInfo").innerText());throw e;
    }
    assert.deepEqual(errors,[]);
    await context.close();
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e); process.exitCode=1;});
