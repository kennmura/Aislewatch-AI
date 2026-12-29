"use strict";
const fs=require("node:fs"), path=require("node:path"),assert=require("node:assert/strict");
const {chromium}=require("playwright");
const [base,folder]=process.argv.slice(2);
assert(/^http:\/\/127\.0\.0\.1:\d+$/.test(base));
const people=JSON.parse(fs.readFileSync(0,"utf8"));
async function main(){
  const browser=await chromium.launch({executablePath:process.env.TEST_CHROMIUM,headless:true,
    args:["--disable-background-networking","--disable-sync","--no-first-run"]});
  try{
    const context=await browser.newContext({viewport:{width:1152,height:850},serviceWorkers:"block"});
    const remote=[], faults=[], ownerReads=[];
    await context.route("**/*",r=>{
      const u=new URL(r.request().url());
      if(u.origin!==base){remote.push(u.protocol);return r.abort();}
      if(u.pathname.startsWith("/api/storage/"))ownerReads.push(u.pathname);
      return r.continue();
    });
    const page=await context.newPage();
    page.setDefaultTimeout(6000);
    page.on("pageerror",e=>faults.push(e.name));
    const by=id=>page.locator("#"+id);
    const click=async id=>by(id).click();
    const text=async (id,str)=>by(id).getByText(str,{exact:true}).first().waitFor({state:"visible"});
    const sign=async(person)=>{
      await page.getByLabel("Username").fill(person.username);
      await page.getByLabel("Password").fill(person.password);
      await page.getByRole("button",{name:"Sign in"}).click();
      await by("events").getByText(/Checkout/).waitFor();
    };
    const sync=async (signal,ack)=>{
      fs.writeFileSync(path.join(folder,signal),"1");
      for(let i=0;i<160;i++){
        if(fs.existsSync(path.join(folder,ack)))return;
        await page.waitForTimeout(40);
      }
      throw Error("No local acknowledgment");
    };
    const fits=async()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    const request=async(id,method,end)=>{
      const reply=page.waitForResponse(r=>r.url().endsWith(end)&&r.request().method()===method);
      await click(id); return (await reply).status();
    };
    await page.goto(base);
    await sign(people.owner);
    await fits();
    const entry=by("events").locator(".entry").filter({hasText:"North aisle"});
    const deletion=entry.getByRole("button");
    await deletion.click();await click("cancel");
    assert(await entry.isVisible());
    await deletion.click();
    assert.equal(await request("remove","DELETE","0000000000000000000000000000000c"),202);
    await text("receipts","Removal pending");
    assert.equal(await entry.count(),0);
    assert.doesNotMatch(await by("receipts").textContent(),/Local files removed/);
    assert.equal(await request("retry","POST","/api/storage/cleanup/retry"),202);
    await by("notice").getByText(/Retry requested/).waitFor();
    await page.reload();
    await text("receipts","Removal pending");
    await page.setViewportSize({width:375,height:760});
    await fits();
    console.log("Owner sign-in, cancel, held deletion, retry and reload passed at desktop and mobile widths.");
    await sync("unlock","released");
    assert.equal(await request("retry","POST","/api/storage/cleanup/retry"),200);
    await text("receipts","Local files removed");
    assert(await by("retry").isHidden());
    await page.route("**/api/storage/history",r=>r.fulfill({status:503,body:"offline"}),{times:1});
    await click("refresh");
    await by("notice").getByText(/Could not verify/).waitFor();
    assert(await by("history").isHidden());
    assert.equal(await by("receipts").textContent(),"");
    await sync("reintroduce","restored");
    await click("refresh");
    await text("receipts","Check local files");
    await by("inspection").waitFor();
    assert.equal(await by("headline").textContent(),"Local files need review");
    assert(await by("retry").isHidden());
    await fits();
    console.log("Confirmed both paths absent. A failed check cleared prior results. An untracked restored file showed a warning.");
    await click("logout");
    await by("auth").waitFor();
    const requestCount=ownerReads.length;
    await sign(people.staff);
    await fits();
    assert.equal(ownerReads.length,requestCount);
    assert(await by("summary").isHidden());
    assert(await by("history").isHidden());
    assert.equal(await by("receipts").textContent(),"");
    assert.equal(await by("which").textContent(),"");
    assert.equal(await by("events").getByRole("button").count(),0);
    assert.equal((await page.request.get(base+"/api/storage/history")).status(),403);
    assert.equal((await page.request.post(base+"/api/storage/cleanup/retry",{headers:{"X-Aislewatch":"1"}})).status(),403);
    await click("logout");await by("auth").waitFor();
    assert.equal((await page.request.get(base+"/api/storage/history")).status(),401);
    assert.deepEqual(faults,[]);assert.deepEqual(remote,[]);
    console.log("Reviewer and anonymous access restrictions passed. No browser page errors or off-origin requests.");
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e.name, e.message.slice(0,320));process.exitCode=1;});
