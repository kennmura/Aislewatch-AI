"""Headless browser regression with local, authorized real video. No stored screenshots."""
import argparse
import os
from pathlib import Path
import secrets
import socket
from tempfile import TemporaryDirectory
import threading
import time
from unittest.mock import patch
from playwright.sync_api import sync_playwright, expect
import uvicorn
from edge.app import create_app
import httpx
from urllib.parse import urlsplit

ORIGIN='https://review.invalid'


def phone_check(browser,desktop_url,event_id,password):
    """Local mock reverse proxy, real viewer gateway, login cookie and video requests."""
    mobile=browser.new_page(viewport=dict(width=390,height=844),is_mobile=True,has_touch=True)
    mobile.set_default_timeout(8500)
    errors=[]
    mobile.on('pageerror',lambda exc:errors.append(str(exc)))
    def forward(route):
        req=route.request
        if not req.url.startswith(ORIGIN+'/'):
            return route.abort()
        path=urlsplit(req.url).path
        headers={k:v for k,v in req.all_headers().items() if k in
                 ('origin','cookie','x-aislewatch','content-type','range','sec-fetch-site')}
        headers.update({'host':'review.invalid','x-forwarded-proto':'https'})
        resp=httpx.request(req.method,desktop_url+path,content=req.post_data_buffer,headers=headers,trust_env=False)
        out={k:v for k,v in resp.headers.items() if k not in ('server','date','connection','transfer-encoding')}
        route.fulfill(status=resp.status_code,headers=out,body=resp.content)
    mobile.route("**/*",forward)
    mobile.goto(ORIGIN+'/#event='+event_id)
    expect(mobile.locator('#login')).to_be_visible()
    mobile.locator('[name=username]').fill('tester')
    mobile.locator('[name=password]').fill(password)
    mobile.locator('#login button').click()
    try:
        expect(mobile.locator('#type')).to_contain_text('High priority')
        for name in ['Angle 0','Angle 1']:
            mobile.locator('#angles button').filter(has_text=name).click()
            expect(mobile.locator('#camera')).to_have_text(name)
            video=mobile.locator('video')
            video.evaluate('v=>v.play()')
            mobile.wait_for_timeout(400)
            assert video.evaluate('v=>v.currentTime>.05')
        assert mobile.evaluate('document.documentElement.scrollWidth<=window.innerWidth+1')
        mobile.locator('#logout').click()
        expect(mobile.locator('#login')).to_be_visible()
        mobile.reload()
        expect(mobile.locator('#login')).to_be_visible()
        assert not errors,errors
        print('Mobile browser signed in, switched and played both views, signed out',flush=True)
    except Exception:
        print(mobile.locator('#error').inner_text(),errors)
        raise
    finally:
        mobile.close()


def check(page,root,browser,desktop_url):
    password=secrets.token_urlsafe(22)
    def click(name):
        page.get_by_role("button",name=name,exact=True).click()
    def field(name,value):
        page.locator('input[name="'+name+'"]').fill(value)
    for key,value in dict(store="Temporary test",name="Owner",username="tester",
                          password=password).items():
        field(key,value)
    click("Create store")
    def upload(source,name,mode):
        click("Import video")
        page.locator("input[type=file]").set_input_files(str(source))
        field('name',name)
        page.locator('select[name=analysis]').select_option(mode)
        if mode=='sequence':
            page.locator('#camform summary').click()
            for idx,value in enumerate([48,33,31,55]):
                page.locator('.coord').nth(idx).fill(str(value))
            page.locator('.coord').last.blur()
        click("Analyze video")
        card=page.locator("article.camera").filter(has_text=name)
        expect(card).to_contain_text("Complete",timeout=60000)
        return card
    for i in (0,1):
        upload(root/'test'/'000103'/f'rank{i}_video.mp4',f'Angle {i}','interaction')
    page.locator('aside nav [data-page=inbox]').click()
    page.locator('.event').filter(has_text='Angle 0').first.click()
    page.locator('[data-action=track]').click()
    page.locator('#angles select').select_option(index=1)
    click('Link angle')
    expect(page.locator('[data-angle]')).to_have_count(1)
    expect(page.locator('#flowMedia video')).to_have_count(2)
    first=page.locator('video[data-track=primary]')
    first.evaluate('v=>v.play()')
    for i in range(60):
        clock=page.locator('#flowMedia video').evaluate_all("list=>list.map(v=>v.currentTime)")
        if len(clock)==2 and min(clock)>.25:
            break
        page.wait_for_timeout(100)
    assert min(clock)>.25 and abs(clock[0]-clock[1])<.35,clock
    first.evaluate('v=>v.pause()')
    print('Linked playback passed',clock,flush=True)
    for width,height in ((390,844),(1366,768)):
        page.set_viewport_size(dict(width=width,height=height))
        assert page.locator('#modal').evaluate('e=>e.scrollWidth<=e.clientWidth+2'),width
    for step in ['removed','bag','checkout','unclear','exit','paid']:
        previous=page.locator('.flow-history li').count()
        page.locator('[data-step="'+step+'"]').click()
        click('Confirm')
        expect(page.locator('.flow-history li')).to_have_count(previous+1)
        if step=='exit':
            eid=page.locator('.event.current').get_attribute('data-id')
            phone_check(browser,desktop_url,eid,password)
    expect(page.locator('.flow-state')).to_have_text("Payment verified")
    click('Close dialog')
    print('Confirmed staff inputs, review, exit, simulated payment and layout',flush=True)
    card=upload(root/'actors'/'shoplifting'/'shoplifting-47.mp4','Handling test','sequence')
    card.locator('[data-action=cam-events]').click()
    expect(page.locator('#detail h2')).to_contain_text("Handling pattern")
    page.locator('#detail video').evaluate('v=>v.play()')
    page.wait_for_timeout(500)
    assert page.locator('#detail video').evaluate('v=>v.currentTime>0')
    print('Handling test playable',flush=True)


def run(root,models):
    with TemporaryDirectory() as home,patch.dict(os.environ),socket.socket() as sock:
        for k in list(os.environ):
            if k.startswith('AISLEWATCH_'):
                del os.environ[k]
        os.environ['AISLEWATCH_FLOW_MODELS']=str(models.resolve())
        sock.bind(('127.0.0.1',0))
        os.environ.update(AISLEWATCH_PHONE_ENABLED='1',AISLEWATCH_OWNER_URL=ORIGIN,
                          AISLEWATCH_PUSHOVER_TOKEN='T'*30,AISLEWATCH_PUSHOVER_USER='U'*30)
        app=create_app(home)
        def blocked(_):
            raise AssertionError("An import cannot send a push")
        app.state.workers.phone.transport=httpx.MockTransport(blocked)
        server=uvicorn.Server(uvicorn.Config(app,log_level='error',access_log=False,proxy_headers=False))
        thread=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True)
        thread.start()
        errors=[]
        try:
            for _ in range(150):
                if server.started:
                    break
                time.sleep(.05)
            if not server.started:
                raise RuntimeError("App startup failed")
            with sync_playwright() as pw:
                browser=pw.chromium.launch(headless=True,executable_path=os.getenv("TEST_CHROMIUM"))
                page=browser.new_page(viewport={"width":1536,"height":1024})
                page.set_default_timeout(12000)
                page.on('pageerror',lambda exc:errors.append(str(exc)))
                page.goto('http://127.0.0.1:'+str(sock.getsockname()[1]))
                try:
                    check(page,root,browser,"http://127.0.0.1:"+str(sock.getsockname()[1]))
                except Exception:
                    print('Errors',errors,page.locator('#modal .error').all_text_contents())
                    raise
                finally:
                    browser.close()
                if errors:
                    raise AssertionError(errors)
        finally:
            server.should_exit=True
            thread.join(20)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--models',type=Path,required=True)
    args=p.parse_args()
    run(args.root,args.models)
