"use strict";
const fs=require('node:fs');
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const input=JSON.parse(fs.readFileSync(0,'utf8'));

async function run(){
  const browser=await chromium.launch({executablePath:process.env.TEST_CHROMIUM,headless:true,
    args:['--disable-background-networking','--disable-sync','--no-first-run']});
  try{
    for(const [width,height] of [[1280,860],[390,844]]){
      const context=await browser.newContext({viewport:{width,height},serviceWorkers:'block'});
      const errors=[];
      await context.route("**/*",route=>{errors.push('request');return route.abort();});
      const page=await context.newPage();
      page.setDefaultTimeout(4000);
      page.on('pageerror',()=>errors.push('page'));
      await page.setContent('<style>*{box-sizing:border-box}label{display:block}input,select{max-width:100%}</style><main id="screen"></main>');
      await page.evaluate(rows=>{window.rows=rows;window.calls=[];window.behavior='ok';},input.rows);
      await page.addScriptTag({content:`
        const modal=document.getElementById('screen');
        function dialog(title,html){modal.innerHTML=html;modal.open=true;}
        function footer(label){return '<button type="submit">'+label+'</button>';}
        function submit(){throw Error("Saving unavailable");}
        function toast(){throw Error("Unsupported");}
        async function request(url,method,options){
          window.calls.push(url);
          if(url==='/setup/video/test'&&method==='POST'&&options.kind==='onvif'&&options.profile==='p1'){
            const c=document.createElement('canvas'); c.width=320; c.height=180;
            return {ticket:'fixture-only',frames:3,sample_ms:510,
              preview:behavior==='broken'?'AQID':c.toDataURL('image/jpeg').split(',')[1]};
          }
          if(url!=='/setup/video/profiles'||method!=='POST'||options.kind!=='onvif')throw Error("Unsupported");
          if(behavior==='reject')throw Error('Test unavailable');
          if(behavior==='wait')await new Promise(r=>window.finish=r);
          return {profiles:rows};
        }
      `+input.code+'\nsetupCamera();'});
      const select=page.locator('#profile'),find=page.locator('#find'),advice=page.locator('#profileAdvice');
      const count=()=>select.locator('option').count();
      const disabled=async()=>{
        assert(await page.locator('button[type=submit]').isDisabled());
        assert(await page.locator('#correct').isDisabled());
      };
      await page.locator('#kind').selectOption('onvif');
      await find.click();
      assert.equal(await count(),4);
      assert.equal(await select.inputValue(),'p1');
      await disabled();
      if(input.key==='changed'){
        assert.match(await advice.innerText(),/2 profiles for source 1/);
        assert.match(await advice.innerText(),/1920 × 1080/);
        assert.equal(await advice.getAttribute('aria-live'),'polite');
        await select.selectOption('p2');
        assert.match(await advice.innerText(),/640 × 360/);
        assert.match(await advice.innerText(),/share a source/);
        await select.selectOption('p3');
        assert.match(await advice.innerText(),/One profile listed for source 2/);
        await select.selectOption('p4');
        assert.match(await advice.innerText(),/did not identify/);
        assert(await advice.isVisible());
        assert(await advice.evaluate(e=>e.getBoundingClientRect().right<=innerWidth));
      }
      await select.selectOption('p1');
      await page.evaluate(()=>window.behavior='broken');
      await page.locator('#tryCamera').click();
      const preview=page.locator('#trial'),correct=page.locator('#correct');
      const save=page.locator('button[type=submit]');
      await page.waitForFunction(()=>document.getElementById('trial').complete);
      assert.equal(await preview.evaluate(el=>el.naturalWidth),0);
      if(input.key==='original'){
        await correct.check();
        assert(await save.isEnabled());
      }else{
        await page.waitForFunction(()=>document.getElementById('result').textContent.includes('Unable to display'));
        await disabled();
        assert(await preview.isHidden());
        assert.equal(await preview.getAttribute('src'),null);
      }
      console.log(input.key,width,'broken preview permits save',await save.isEnabled());
      await page.evaluate(()=>window.behavior='ok');
      await page.locator('#tryCamera').click();
      await page.waitForFunction(()=>document.getElementById('trial').naturalWidth===320);
      await correct.check();
      assert(await save.isEnabled());
      await select.selectOption('p2');
      await disabled();
      assert(await preview.isHidden());
      await page.evaluate(()=>window.behavior='reject');
      await find.click();
      assert.equal(await count(),input.key==='changed'?0:4);
      await disabled();
      if(input.key==='changed'){
        await page.evaluate(()=>window.behavior='wait');
        await find.click();
        await page.locator('#host').fill('recorder-edited');
        await page.evaluate(()=>window.finish());
        assert.equal(await count(),0);
        await page.evaluate(()=>{window.behavior='ok'; window.rows[0].source_group='1';});
        await find.click();
        assert.match(await advice.innerText(),/did not identify/);
        await select.selectOption('p2');
        assert.match(await advice.innerText(),/did not identify/);
        await select.selectOption('p1');
        await page.evaluate(()=>{
          const img=document.getElementById('trial');
          const original=img.decode.bind(img);
          img.decode=async()=>{
            await original();
            await new Promise(resolve=>window.allowDecode=resolve);
            window.decodeDone=true;
          };
        });
        await page.locator('#tryCamera').click();
        await page.waitForFunction(()=>typeof window.allowDecode==='function');
        await disabled();
        await select.selectOption('p2');
        await page.evaluate(()=>window.allowDecode());
        await page.waitForFunction(()=>window.decodeDone);
        await disabled();
        assert(await preview.isHidden());
        assert.equal(await preview.getAttribute('src'),null);
        await page.locator('#kind').selectOption('usb');
        assert(await advice.isHidden());
        assert.equal(await count(),0);
        assert.equal(await advice.textContent(),'');
        await disabled();
      }
      assert.equal(await page.evaluate(()=>window.calls.some(x=>!['/setup/video/test','/setup/video/profiles'].includes(x))),false);
      assert.deepEqual(errors,[]);
      console.log(input.key,width,'failed refresh leaves',input.key==='changed'?0:4,
                  'choices. Generated preview only. No network requests or saves.');
      await context.close();
    }
  }finally{await browser.close();}
}
run().catch(err=>{console.error(err.message.slice(0,550));process.exitCode=1});
