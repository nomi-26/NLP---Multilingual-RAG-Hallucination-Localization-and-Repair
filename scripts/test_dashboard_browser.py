"""Headless installed Edge; real uploads/API/generation, no browser response fixtures."""
from pathlib import Path
import json
import time
from playwright.sync_api import sync_playwright
import requests
ROOT=Path(__file__).resolve().parents[1]
BASE='http://127.0.0.1:8000'
report={'browser':'installed Microsoft Edge, headless','fixtures':'authored TXT input only; API and generation are live','checks':[]}

def main():
    path=ROOT/'data/test-documents/Browser Upload.txt'
    path.write_text('The browser upload code is PINE-42. This code is only for the upload test.',encoding='utf-8')
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',headless=True)
        page=browser.new_page(viewport={'width':1360,'height':900})
        errors=[];page.on('pageerror',lambda err:errors.append(str(err)))
        page.goto(BASE+'/#workspace',wait_until='domcontentloaded')
        page.wait_for_function("document.querySelector('#live-status').textContent.includes('Chroma chunks')")
        page.wait_for_selector('[data-live-citation]')
        old=page.locator('html').get_attribute('data-theme')
        page.locator('.theme-toggle:visible').first.click()
        assert page.locator('html').get_attribute('data-theme')!=old
        report['checks'].append('theme toggles')
        for citation in ('1','2'):
            page.locator(f'#turns [data-live-citation="{citation}"]').first.click()
            page.wait_for_selector('#source-dialog[open]')
            assert page.locator('#source-preview mark').inner_text().strip()
            assert 'Page ' in page.locator('#source-context').inner_text()
            assert '#page=' in page.locator('#source-preview a').get_attribute('href')
            page.locator('#source-dialog button').click()
        report['checks'].append('citations [1] and [2] open actual source pages with highlighted excerpts')
        page.locator('#files').set_input_files(str(path))
        page.wait_for_function("Array.from(document.querySelector('#scope').options).some(o=>o.text==='Browser Upload.txt')",timeout=240000)
        page.select_option('#scope',label='Browser Upload.txt')
        chosen=page.locator('#scope').input_value()
        page.select_option('#answer-language','en')
        page.locator('#query').fill('What is the browser upload code?')
        page.locator('#send').click()
        page.wait_for_function("!document.querySelector('#send').disabled",timeout=900000)
        assert 'PINE-42' in page.locator('#turns .turn').last.inner_text()
        report['checks'].append('real browser TXT upload, scoped query and local generation')
        newest=requests.get(BASE+'/api/runs',timeout=30).json()[-1]
        assert newest['scope']==chosen and newest['answer_language']=='en'
        report['live_run_id']=newest['id']
        page.locator(f'[data-remove="{chosen}"]').click()
        page.wait_for_function('(id)=>!document.querySelector(`[data-remove="${id}"]`)',arg=chosen)
        assert chosen not in {d['id'] for d in requests.get(BASE+'/api/documents',timeout=30).json()}
        report['checks'].append('file removal reaches backend')
        page.screenshot(path=str(ROOT/'data/reports/dashboard-desktop.png'),full_page=False)
        page.reload(wait_until='domcontentloaded')
        page.wait_for_selector('[data-live-citation]')
        assert 'PINE-42' in page.locator('#turns .turn').last.inner_text()
        report['checks'].append('saved draft survives browser reload')
        page.set_viewport_size({'width':390,'height':844})
        page.locator('#open-documents').click()
        assert page.locator('#documents').get_attribute('aria-modal')=='true'
        page.locator('#documents .mobile-close').click()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        page.screenshot(path=str(ROOT/'data/reports/dashboard-mobile.png'),full_page=False)
        report['checks'].append('mobile document drawer and no horizontal overflow')
        assert not errors,errors
        report['javascript_errors']=errors
        browser.close()

if __name__=='__main__':
    try:main()
    finally:
        (ROOT/'data/reports/browser_tests.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
