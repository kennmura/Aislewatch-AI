"use strict";
const fs=require("node:fs");
const path=require("node:path");
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const readline=require("node:readline").createInterface({input:process.stdin});
const waiting=[];
readline.on("line",line=>waiting.shift()(JSON.parse(line)));
const ask=message=>new Promise(resolve=>{waiting.push(resolve);process.stdout.write(JSON.stringify(message)+"\n");});
const source=name=>fs.readFileSync(path.join(__dirname,name),"utf8");
const timeout=setTimeout(()=>process.exit(2),55000);
async function run(){
  const browser=await chromium.launch({executablePath:process.env.TEST_CHROMIUM,headless:true,
    args:["--disable-background-networking","--disable-sync","--no-first-run"]});
  try{
    for(const [width,height] of [[1220,840],[390,844]]){
      await ask({op:"reset"});
      const context=await browser.newContext({viewport:{width,height},serviceWorkers:"block"});
      const errors=[];
      await context.route("**/*",r=>{errors.push("request");return r.abort();});
      const page=await context.newPage();
      page.on("pageerror",err=>errors.push(err.message));
      page.setDefaultTimeout(5500);
      await page.exposeFunction("readFixture",req=>
        ["load","clip","review","alive"].includes(req?.op)?ask(req):{error:"unsupported"});
      const load=async()=>{
        await page.setContent(source("desk.html"));
        await page.addScriptTag({content:source("view.js")+"\nstartDesk(readFixture);"});
        await page.locator("#items button").first().waitFor();
      };
      const waitVideo=async stamp=>{
        await page.waitForFunction(t=>{
          const video=document.querySelector("video");
          return !document.querySelector("#actions").disabled&&video.readyState>=2&&
            video.videoWidth===640&&video.videoHeight===360&&Math.abs(video.currentTime-t)<.05;
        },stamp);
        assert(await page.locator("#anchor").isVisible());
        return page.locator("#anchor").evaluate(n=>[n.style.left,n.style.top]);
      };
      const product=(i,status)=>page.getByRole("button",{name:"Product "+i+" · "+status,exact:true});
      const button=name=>page.getByRole("button",{name,exact:true});
      const count=async n=>page.getByText(n+" pending across the inbox",{exact:true}).waitFor();
      await load();await count(3);
      await product(1,"Pending").click();
      const first=await waitVideo(1.8);
      await page.locator("video").evaluate(v=>v.play());
      await page.waitForFunction(()=>document.querySelector("video").currentTime>1.96);
      assert(await page.locator("#anchor").isHidden());
      assert(await button("Dismiss cue").isDisabled());
      await page.locator("video").evaluate(v=>v.pause());
      await button("Seen at shelf 2").click();const end=await waitVideo(2.8);
      await button("Dismiss cue").click();await count(2);
      await product(1,"Dismissed").waitFor();
      await product(2,"Pending").click();const second=await waitVideo(1.8);
      assert.notDeepEqual(first,second);
      await button("Seen at basket").click();const basket=await waitVideo(2.8);
      assert.notDeepEqual(end,basket);
      console.error(width,"two product positions",first,second,"then",end,basket);
      await button("Left basket").click();await waitVideo(4.2);
      await button("Seen at shelf 2").click();await waitVideo(5);
      console.error(width,"content width",await page.evaluate(()=>document.documentElement.scrollWidth));
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"viewport overflow");
      await ask({op:"supersede"});
      await page.evaluate(()=>document.querySelector('[value=dismissed]').click());
      await page.getByText("Record changed. Review the current version.",{exact:true}).waitFor();
      console.error(width,"fieldset",await page.locator("#actions").evaluate(e=>e.disabled),
        "dismiss disabled",await button("Dismiss cue").isDisabled());
      assert(await page.locator("#actions").evaluate(e=>e.disabled),"unlocked group");
      assert(await button("Dismiss cue").isDisabled(),"unlocked choice");
      await product(2,"Unclear").waitFor();
      await count(1);
      assert.equal(await page.locator("video").getAttribute("src"),null);
      await page.goto("about:blank");
      await load();
      await count(1);
      await product(2,"Unclear").waitFor();
      await product(2,"Unclear").click();await waitVideo(1.8);
      await button("Reopen").click();await count(2);
      await product(2,"Pending").waitFor();
      await product(1,"Dismissed").click();await waitVideo(1.8);
      await page.locator("video").evaluate(v=>v.play());
      await ask({op:"expire"});
      await page.getByText("Record changed. Review the current version.",{exact:true}).waitFor();
      assert.equal(await page.locator("#items button").count(),0);
      await count(2);
      assert.equal(await page.locator("video").getAttribute("src"),null);
      assert((await ask({op:"clip",episode:1,part:0,revision:1})).error);
      assert((await ask({op:"clip",episode:2,part:0,revision:2})).error);
      await ask({op:"reset"});
      await button("Refresh").click();
      await product(2,"Pending").click();await waitVideo(1.8);
      await ask({op:"revoke"});
      await page.getByText("Record changed. Review the current version.",{exact:true}).waitFor();
      assert.equal(await page.locator("video").getAttribute("src"),null);
      assert(await page.locator("#anchor").isHidden());
      await count(3);
      assert.deepEqual(await page.evaluate(()=>readFixture({op:"reset"})),{error:"unsupported"});
      assert.deepEqual(errors,[]);
      assert.equal(await page.evaluate(()=>document.body.innerText.includes("private-fixture")),false);
      console.error(width,"generated cues: play, seek, independent review, stale refusal, reload, expiry and reopen passed.");
      await context.close();
    }
  }finally{await browser.close();}
}
run().catch(e=>{console.error(e.stack.slice(0,520));process.exitCode=1;})
.finally(()=>{clearTimeout(timeout);readline.close();process.stdin.pause();});
