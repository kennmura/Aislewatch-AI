'use strict';
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const read=name=>fs.readFileSync(path.join(__dirname,name),'utf8');

async function main(){
  const data=JSON.parse(fs.readFileSync(0,'utf8'));
  const browser=await chromium.launch({headless:true,executablePath:process.env.TEST_CHROMIUM,
    args:['--disable-background-networking','--disable-sync','--no-first-run']});
  try{
    const external=[],errors=[];
    const p=await browser.newPage({viewport:{width:1280,height:920},serviceWorkers:'block'});
    p.setDefaultTimeout(4000);
    p.on('pageerror',e=>errors.push(e.message));
    p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    await p.route('**/*',route=>{external.push('request');return route.abort()});
    await p.setContent(read('panel.html'));
    await p.addScriptTag({content:read('../storebox18/detail.js')});
    await p.addScriptTag({content:read('advisory.js')});
    await p.evaluate(data=>advisory(data),data);
    assert.equal(await p.locator('button,form,a,img,video,input').count(),0);
    const field=id=>p.locator('#'+id);
    const see=async(id,re)=>assert.match(await field(id).innerText(),re);
    const choose=async(label,encoder,reading)=>{
      await field('profile').selectOption({label});
      await see('qualityAdvice',encoder);
      await see('qualityAdvice',/640 . 360 at 5 fps/);
      await see('qualityAdvice',/cannot confirm item tracking/);
      await see('difference',/limit is a maximum.*5 fps preview.*15 Hz motion and 10 Hz item/);
      await see('reading',reading);
      await see('review',/same item/);
      await see('review',/any shelf/);
      await see('review',/inside the basket or cart/);
      await see('review',/unresolved/);
      await see('rights',/No camera is certified/);
      assert.equal(await field('method').evaluate(d=>d.open),false);
      await p.locator('summary').click();
      await see('method',/15 Hz for motion and 10 Hz for tracking/);
      if(label==='Different shelf'||label==='Basket view'){
        await see('counts',/Motion used 143 and tracking used 100/);
        await see('explain',/still need review/);
      }else assert.equal(await field('counts').textContent(),'');
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      console.log(label+' | '+await field('reading').innerText());
    };
    for(const [width,height] of [[1280,920],[390,844]]){
      await p.setViewportSize({width,height});
      console.log('Checking '+width+' x '+height);
      // Force a profile transition before the first check in the second layout.
      await choose('Substream limit only',/8 fps limit/,/^Original rate unknown$/);
      await choose('Different shelf',/30 fps limit/,/^25 fps measured over 10 seconds$/);
      await choose('Main stream limit only',/30 fps limit/,/^Original rate unknown$/);
      await see('explain',/No original was measured/);
      await choose('Slow original',/30 fps limit/,/^10 fps measured .*too few frames$/);
      await see('explain',/15 Hz motion step/);
      await choose('Basket view',/frame rate unknown/,/^15 fps measured over 10 seconds$/);
      await choose('Untested rate',/30 fps limit/,/^18 fps measured .*outside the experiment$/);
      await see('explain',/Do not round or resample/);
      await choose('Dropped image',/30 fps limit/,/^Original timing interrupted$/);
      await choose('No encoder details',/frame rate unknown/,/^Original rate unknown$/);
    }
    assert.deepEqual(errors,[]);
    assert.deepEqual(external,[]);
    console.log('PASS 16 rendered cases, no stale counts, no page requests or browser errors');
    console.log(process.version+' / Playwright '+require('playwright/package.json').version+' / Chromium '+browser.version());
  } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
