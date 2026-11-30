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
    assert page.locator('#turns .live-stages li').count()==5
    page.wait_for_timeout(1200)
    assert 'seconds elapsed' in page.locator('#turns').inner_text()
    assert page.locator('progress[aria-label="Answer processing"]').get_attribute('value')=='2'
    fixture={'id':'ui-fixture','settings':{'model':'explicit test fixture'},'answer_language':'en',
        'draft':'The library closes at 8 PM.','passages':[],
        'custom':{'status':'completed','experimental':True,'answerability':{'verdict':'contradicted','label':'Contradicted by the PDF','reason':'The source gives another time.'},'claims':[{
            'text':'The library closes at 8 PM.','start':0,'end':27,'verdict':'contradicted',
            'spans':[{'start':22,'end':23,'text':'8'}],
            'repair':{'status':'accepted','text':'The library closes at 6 PM.'}}]}}
    # Compute offsets instead of silently accepting an incorrect fixture.
    fixture['custom']['claims'][0]['end']=len(fixture['draft'])
    start=fixture['draft'].index('8');fixture['custom']['claims'][0]['spans']=[{'start':start,'end':start+1,'text':'8'}]
    pending[0].fulfill(status=200,content_type='application/json',body=json.dumps(fixture))
    page.wait_for_selector('#turns .span.contradicted')
    assert page.locator('#details .verdict.contradicted').count()>=1
    page.locator('[data-live-view="fixed"]').click()
    assert '6 PM' in page.locator('#turns .span.supported').inner_text()
    # An insufficient Hindi choice receives a distinct, cited abstention.
    page.locator('#query').fill('How many observations: 1,248 or 1,284?');page.locator('#send').click()
    for _ in range(40):
        if len(pending)>1:break
        page.wait_for_timeout(100)
    assert len(pending)>1
    conflict={'id':'conflict-fixture','settings':{'model':'explicit test fixture'},'answer_language':'hi',
        'draft':'1,248। [1]','passages':[{'citation':1,'name':'test.pdf','page':8,'score':0.4,'text':'Conflicting totals: 1,248 and 1,284.'}],
        'custom':{'status':'completed','experimental':True,'answerability':{'verdict':'insufficient','label':'Conflicting records','reason':'Two totals appear.'},'claims':[{'text':'1,248।','start':0,'end':6,
            'verdict':'insufficient','spans':[{'start':0,'end':6,'text':'1,248।'}],
            'repair':{'status':'unresolved'}}],
            'safe_answer':{'text':'स्रोतों में विरोधाभास है: एक में 1,248 और दूसरे में 1,284 दिया गया है। सही संख्या तय नहीं की जा सकती [1]।',
                'kind':'source_conflict_abstention','unsupported_choice':{'text':'1,248','start':0,'end':5},'citation':1}}}
    pending[1].fulfill(status=200,content_type='application/json',body=json.dumps(conflict,ensure_ascii=False))
    last=page.locator('#turns .turn').last
    last.locator('.span.flagged').wait_for()
    assert last.locator('.span.flagged').inner_text()=='1,248'
    last.locator('[data-live-view="fixed"]').click()
    assert '1,284' in last.locator('.span.supported').inner_text()
    assert '1,284' not in last.locator('.span.flagged').all_inner_texts()
    assert page.locator('#details .verdict.insufficient').count()>=1
    assert page.locator('#details .verdict.supported').count()>=1
    light=page.locator('#details .evidence-card.insufficient').first.evaluate('(el) => getComputedStyle(el).backgroundColor')
    page.locator('.app-header .theme-toggle').click()
    dark=page.locator('#details .evidence-card.insufficient').first.evaluate('(el) => getComputedStyle(el).backgroundColor')
    assert light!=dark,(light,dark)
    page.locator('#query').fill('Unresolved fixture question');page.locator('#send').click()
    for _ in range(40):
        if len(pending)>2:break
        page.wait_for_timeout(100)
    assert len(pending)>2
    unresolved={'id':'unresolved-fixture','settings':{'model':'explicit test fixture'},'answer_language':'en',
        'draft':'Unknown value.','passages':[],'custom':{'status':'completed','answerability':{'verdict':'not_established','label':'Not established in the PDF','reason':'No answer is recorded.'},'claims':[{'text':'Unknown value.',
            'start':0,'end':14,'verdict':'insufficient','requires_repair':True,'spans':[],'repair':{'status':'unresolved','reason':'The repair model did not produce a usable supported correction.'}}]}}
    pending[2].fulfill(status=200,content_type='application/json',body=json.dumps(unresolved))
    last=page.locator('#turns .turn').last
    last.locator('.answer-content').wait_for()
    page.wait_for_function('document.querySelectorAll("#turns .turn")[2]?.textContent.includes("Unknown value.")')
    assert last.locator('[data-live-view]').count()==0
    assert last.locator('.span.flagged').count()==1
    assert page.locator('#details .verdict.not_established').count()==1
    assert 'The repair model did not produce' not in page.locator('body').inner_text()
    page.locator('#query').fill('Supported fixture question');page.locator('#send').click()
    for _ in range(40):
        if len(pending)>3:break
        page.wait_for_timeout(100)
    assert len(pending)>3
    supported={'id':'supported-fixture','settings':{'model':'explicit test fixture'},'answer_language':'en',
        'draft':'The difference was -0.8 °C [1].','passages':[],
        'custom':{'status':'completed','answerability':{'verdict':'supported','label':'Supported by the PDF','reason':'The values appear in the source.'},
            'claims':[{'text':'The difference was -0.8 °C [1].','start':0,'end':30,
                       'verdict':'supported','requires_repair':False,'spans':[],'repair':{'status':'not_needed'}}]}}
    pending[3].fulfill(status=200,content_type='application/json',body=json.dumps(supported))
    last=page.locator('#turns .turn').last
    last.locator('.span.supported').wait_for()
    assert page.locator('#details .verdict.supported').count()>=1
    assert last.locator('[data-live-view]').count()==0
    assert page.locator('[data-repair-demo]').count()==0
    page.screenshot(path=str(ROOT/'data/reports/repair-ui.png'))
    assert 'Similarity is not a factuality verdict' not in page.locator('body').inner_text()
    assert page.locator('#engine-status').get_attribute('class')=='small'
    page.reload();page.wait_for_function("document.querySelector('#engine-status').textContent.includes('trained, evaluation pending')")
    assert page.locator('#turns .turn').count()==0
    assert not errors,errors
    browser.close()
report={'model_response':'fixture, not evidence of model quality','checks':['five visible progress stages','original/repair controls','supported answer green','contradicted answer red','conflict status amber','unsupported status red','no internal repair failure message','unresolved answers have no duplicate repair tab','evidence badges in light and dark modes','session reload clears chat'],'javascript_errors':errors}
(ROOT/'data/reports/repair_ui_tests.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
