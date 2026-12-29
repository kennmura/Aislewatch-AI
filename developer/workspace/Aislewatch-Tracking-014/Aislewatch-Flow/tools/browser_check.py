"""Opt-in store interface check. Requires Python Playwright and local Chromium."""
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

ROOT=Path(__file__).resolve().parents[1]


def main():
    with TemporaryDirectory() as home, patch.dict(os.environ), socket.socket() as sock:
        for k in [v for v in os.environ if v.startswith('AISLEWATCH_')]:
            os.environ.pop(k,None)
        sock.bind(('127.0.0.1',0))
        server=uvicorn.Server(uvicorn.Config(create_app(home),log_level="error",access_log=False,proxy_headers=False))
        thread=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True)
        thread.start()
        errors=[]
        try:
            for _ in range(150):
                if server.started:break
                time.sleep(.05)
            if not server.started:raise RuntimeError("App startup failed")
            with sync_playwright() as pw:
                browser=pw.chromium.launch(headless=True,executable_path=os.getenv("TEST_CHROMIUM"))
                page=browser.new_page(viewport={"width":1536,"height":1024})
                page.on('pageerror',lambda exc:errors.append(str(exc)))
                page.on('console',lambda msg:errors.append((msg.text,msg.location)) if msg.type=='error' else None)
                page.goto('http://127.0.0.1:'+str(sock.getsockname()[1]))
                def click(label):
                    page.get_by_role("button",name=label,exact=True).click()
                def fill(name,value):
                    page.locator('input[name="'+name+'"]').fill(value)
                for name,value in [('store','Market Street'),('name','Local tester'),('username','tester'),('password',secrets.token_urlsafe(14))]:
                    fill(name,value)
                page.get_by_role("checkbox").check()
                click("Create store")
                expect(page.locator('#total')).to_have_text('3')
                page.locator('#detail video').evaluate("(el) => el.play()")
                page.locator('#detail video').evaluate('el => new Promise((resolve,reject) => {setTimeout(()=>reject(Error("Playback timed out")),10000); return el.currentTime > .15 ? resolve() : el.addEventListener("timeupdate", () => {if(el.currentTime > .15)resolve()})})')
                page.locator('#notes').fill('Routine selection')
                click('Dismiss')
                expect(page.locator('#total')).to_have_text('2')
                click('Reviewed')
                expect(page.locator('#notes')).to_have_value('Routine selection')
                click("Import video")
                page.locator("input[type=file]").set_input_files(str(ROOT/'samples/shelf-test.mp4'))
                click("Analyze video")
                source=page.locator('article.camera').filter(has_text='shelf-test')
                expect(source).to_contain_text('Complete',timeout=30000)
                source.get_by_role("button",name="1 event").click()
                expect(page.locator('#detail h2')).to_have_text("Shelf change")
                click("Jump to peak motion")
                click("Flag for follow-up")
                expect(page.locator('#detail .pill')).to_have_text("Flagged")
                page.set_viewport_size({"width":390,"height":844})
                page.locator('.event').first.click()
                expect(page.locator('#notes')).to_be_visible()
                if page.evaluate("document.documentElement.scrollWidth > window.innerWidth+1"):
                    raise AssertionError("Mobile overflow")
                click("Open navigation")
                click("Team")
                expect(page.get_by_text("Store access",exact=True)).to_be_visible()
                click("Open navigation")
                click("Sign out")
                expect(page.locator('#auth')).to_be_visible()
                browser.close()
                if errors:raise AssertionError(errors)
                print("PASS store browser workflow")
        finally:
            server.should_exit=True
            thread.join(20)

if __name__=='__main__':main()
