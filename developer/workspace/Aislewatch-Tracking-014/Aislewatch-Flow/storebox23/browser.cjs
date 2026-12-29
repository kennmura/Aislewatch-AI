'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const read = f => fs.readFileSync(path.join(__dirname,f),'utf8');
async function main(){
  if(process.argv.length!==2)throw Error('Unexpected arguments');
  const data=JSON.parse(fs.readFileSync(0,'utf8'));
  assert.equal(data.length,12);
  const browser=await chromium.launch({headless:true,executablePath:process.env.TEST_CHROMIUM,
    args:['--disable-background-networking','--disable-sync','--no-first-run','--disable-component-update']});
  const errors=[],requests=[];
  try {
    const context=await browser.newContext({offline:true,serviceWorkers:'block'});
    await context.route('**/*',r=>{requests.push('request');return r.abort()});
    const page=await context.newPage();
    page.setDefaultTimeout(4000);
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    await page.setContent(read('../storebox21/panel.html'));
    await page.addScriptTag({content:read('../storebox18/detail.js')});
    await page.addScriptTag({content:read('advisory.js')});
    await page.evaluate(rows=>timingAdvice(rows),data);
    assert.equal(await page.locator('button,input,a,form,iframe,video,img,audio').count(),0);
    const field=id=>page.locator('#'+id);
    const see=async(id,rule)=>assert.match(await field(id).innerText(),rule);
    let checks=0;
    for(const [width,height] of [[1280,920],[390,844]]){
      await page.setViewportSize({width,height});
      for(const i of [3,5,0,7,6,11,2,8,4,9,10,1]){
        const row=data[i], t=row.timing, p=row.pictures;
        await field('profile').selectOption({label:row.label});
        await see('qualityAdvice',/640 . 360 at 5 fps.*cannot confirm item tracking/);
        await see('qualityAdvice',i===4?/60 fps limit/:/30 fps limit/);
        await see('difference',/5 fps preview.*15 Hz motion and 10 Hz item/);
        await see('review',/any shelf.*inside the basket or cart/);
        await see('review',/unresolved/);
        await see('rights',/No camera is certified/);
        assert.equal(await field('method').evaluate(el=>el.open),false);
        if(t.state==='observed'){
          assert.equal(await field('reading').textContent(),(t.rational||25)+' fps measured');
          if(t.rational)await see('explain',/10.01 seconds.*sampler agree/);
          else await see('explain',/10 whole seconds/);
        }else if(t.state==='irregular'){
          await see('reading',/timing interrupted/);
          await see('explain',i===7?/missing/:i===8?/extra final/:/Invalid timestamps/);
        }else if(t.state==='unknown')await see('reading',/^Original rate unknown$/);
        else await see('explain',t.state==='low'?/Too few/:/Outside/);
        if(p.state==='repeated'){
          await see('pictureReading',new RegExp('Repeated pictures.* '+p.longest_run+'[.]$'));
          await see('pictureNote',/still scene.*repeated feed.*unresolved/);
        }else if(p.state==='changing'){
          await see('pictureReading',/^No adjacent pictures/);
          await see('pictureNote',/compression or noise/);
        }else{
          await see('pictureReading',/^Picture changes unknown$/);
          await see('pictureNote',/^No decoded pictures/);
        }
        await page.locator('summary').click();
        await see('method',/15 Hz for motion and 10 Hz for tracking/);
        if(t.state==='observed')await see('counts',/Motion uses 143 and tracking uses 100/);
        else assert.equal(await field('counts').textContent(),'');
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
        console.log(width+'x'+height+' | '+row.label+' | '+await field('reading').innerText()+' | '+await field('pictureReading').innerText());
        checks++;
      }
    }
    assert.deepEqual(errors,[]);
    assert.deepEqual(requests,[]);
    console.log('PASS '+checks+' layouts, zero page requests or errors');
    console.log(process.version+' / Playwright '+require('playwright/package.json').version+' / Chromium '+browser.version());
  }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
