"""Browser UI contract test: model response is explicitly a fixture."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',headless=True)
    page=browser.new_page(viewport={'width':1360,'height':900});errors=[];pending=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.route('**/api/custom/query',lambda route:pending.append(route))
    page.route('**/api/chat-progress',lambda route:route.fulfill(json={'completed':2,'total':5,'stage':'Checking claims'}))
    page.goto('http://127.0.0.1:8000/#workspace')
    page.wait_for_function("!document.querySelector('#send').disabled")
    assert page.locator('#pipeline-mode').count()==0
    assert 'still indexing' not in page.locator('#document-status').inner_text()
    page.locator('#query').fill('Fixture question: closing time?');page.locator('#send').click()
    page.wait_for_selector('progress[aria-label="Answer processing"]')
    page.wait_for_timeout(1200)
    assert 'seconds elapsed' in page.locator('#turns').inner_text()
    assert page.locator('progress[aria-label="Answer processing"]').get_attribute('value')=='2'
    fixture={'id':'ui-fixture','settings':{'model':'explicit test fixture'},'answer_language':'en',
        'draft':'The library closes at 8 PM.','passages':[],
        'custom':{'status':'completed','experimental':True,'claims':[{
            'text':'The library closes at 8 PM.','start':0,'end':27,'verdict':'contradicted',
            'spans':[{'start':22,'end':23,'text':'8'}],
            'repair':{'status':'accepted','text':'The library closes at 6 PM.'}}]}}
    # Compute offsets instead of silently accepting an incorrect fixture.
    fixture['custom']['claims'][0]['end']=len(fixture['draft'])
    start=fixture['draft'].index('8');fixture['custom']['claims'][0]['spans']=[{'start':start,'end':start+1,'text':'8'}]
    pending[0].fulfill(status=200,content_type='application/json',body=json.dumps(fixture))
    page.wait_for_selector('#turns .span.contradicted')
    page.locator('[data-live-view="fixed"]').click()
    assert '6 PM' in page.locator('#turns .span.supported').inner_text()
    assert page.locator('[data-repair-demo]').count()==0
    page.screenshot(path=str(ROOT/'data/reports/repair-ui.png'))
    assert 'Similarity is not a factuality verdict' not in page.locator('body').inner_text()
    assert page.locator('#engine-status').get_attribute('class')=='small'
    page.reload();page.wait_for_function("document.querySelector('#engine-status').textContent.includes('CPU pilot')")
    assert page.locator('#turns .turn').count()==0
    assert not errors,errors
    browser.close()
report={'model_response':'fixture, not evidence of model quality','checks':['processing bar and elapsed time','original/repair controls','red localized span','green accepted repair','injection UI absent','no repeated yellow model notices','session reload clears chat'],'javascript_errors':errors}
(ROOT/'data/reports/repair_ui_tests.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
