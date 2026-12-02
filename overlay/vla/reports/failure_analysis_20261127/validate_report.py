"""Check local links, data, browser rendering and interactive filters."""
import argparse
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from urllib.parse import unquote, urlsplit
from html.parser import HTMLParser
from pathlib import Path
from websockets.sync.client import connect

args_parser=argparse.ArgumentParser(description=__doc__)
args_parser.add_argument('--report',type=Path,default=Path(__file__).resolve().parent/'failure_analysis.html')
args_parser.add_argument('--output',type=Path,help='Validation JSON; defaults beside the selected report.')
args=args_parser.parse_args()
report=args.report.expanduser().resolve()
P=report.parent
class Parser(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]; self.ids=[]
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if 'id' in d:self.ids.append(d['id'])
        if tag=='a' and d.get('href'):self.links.append(d['href'])
p=Parser();p.feed(report.read_text())
def broken_local_link(href):
    # HTMLParser handles both quoted/unquoted attributes; URL path/fragment
    # decoding is separate so spaces, Korean names, queries and anchors work.
    value=urlsplit(href)
    if value.scheme and value.scheme!='file':return False
    if value.netloc and value.netloc not in ('','localhost'):return False
    local_path=unquote(value.path)
    if not local_path:
        return bool(value.fragment) and unquote(value.fragment) not in p.ids
    target=Path(local_path) if value.scheme=='file' else P/local_path
    return not target.exists()
broken=[h for h in p.links if broken_local_link(h)]
assert not broken,broken
recovery_present='recovery-action50-n25' in p.ids
checks={'report':str(report),'local_links_checked':len(p.links),'broken_links':broken,
        'recovery_section_present':recovery_present,'browser_checks':{}}
with tempfile.TemporaryDirectory(prefix='vla-report-qa-') as temp:
    proc=subprocess.Popen(['/usr/bin/google-chrome','--headless','--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--disable-extensions','--no-first-run','--disable-sync',f'--user-data-dir={temp}','--remote-debugging-port=0',report.as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        portfile=Path(temp)/'DevToolsActivePort'
        for _ in range(100):
            if portfile.exists():break
            time.sleep(.1)
        port=int(portfile.read_text().splitlines()[0])
        tabs=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json'))
        page_tab=next(t for t in tabs if t.get('type')=='page' and t.get('url')==report.as_uri())
        with connect(page_tab['webSocketDebuggerUrl']) as ws:
            def call(method,params=None):
                call.seq+=1; i=call.seq
                ws.send(json.dumps({'id':i,'method':method,'params':params or {}}))
                while True:
                    r=json.loads(ws.recv(timeout=15))
                    if r.get('id')==i:
                        assert 'error' not in r,r
                        return r.get('result',{})
            call.seq=0
            def js(expr):
                r=call('Runtime.evaluate',{'expression':expr,'returnByValue':True,'awaitPromise':True})
                assert 'exceptionDetails' not in r,r
                return r['result'].get('value')
            call('Page.enable')
            call('Emulation.setDeviceMetricsOverride',{'width':1440,'height':1150,'deviceScaleFactor':1,'mobile':False})
            for _ in range(50):
                if js("document.readyState==='complete' && !!document.querySelector('#episodeBody tr')"):break
                time.sleep(.1)
            checks['browser_checks']['initial_count']=js("document.getElementById('count').textContent")
            assert '226회' in checks['browser_checks']['initial_count']
            checks['browser_checks']['initial_rows']=js("document.querySelectorAll('#episodeBody tr').length")
            assert checks['browser_checks']['initial_rows']==20
            js("document.getElementById('taskFilter').value='T10';document.getElementById('taskFilter').dispatchEvent(new Event('input'))")
            assert js("document.getElementById('count').textContent").startswith('42회')
            js("document.getElementById('stageFilter').value='grasp';document.getElementById('stageFilter').dispatchEvent(new Event('input'))")
            assert js("document.getElementById('count').textContent").startswith('33회')
            js("document.getElementById('seedFilter').value='100000';document.getElementById('seedFilter').dispatchEvent(new Event('input'))")
            assert js("document.querySelectorAll('#episodeBody tr').length")==1
            assert js("document.getElementById('count').textContent").startswith('1회')
            checks['browser_checks']['task_stage_seed_filter']='PASS'
            csv_text=js("(async()=>{let b;const old=URL.createObjectURL,click=HTMLAnchorElement.prototype.click;URL.createObjectURL=x=>{b=x;return old(x)};HTMLAnchorElement.prototype.click=()=>{};try{document.getElementById('download').click();return await b.text()}finally{URL.createObjectURL=old;HTMLAnchorElement.prototype.click=click}})()")
            assert len(csv_text.splitlines())==2 and '100000' in csv_text and 'T10' in csv_text
            checks['browser_checks']['filtered_csv_export']='PASS'
            js("['taskFilter','stageFilter','seedFilter'].forEach(id=>{document.getElementById(id).value='';document.getElementById(id).dispatchEvent(new Event('input'))});document.getElementById('next').click()")
            assert js("document.getElementById('pageLabel').textContent")=='2 / 12'
            checks['browser_checks']['pagination']='PASS'
            js("document.querySelectorAll('.case').forEach(d=>d.open=true)")
            js("Promise.all([...document.querySelectorAll('.case img')].map(i=>{i.loading='eager';return i.decode()}))")
            assert js("[...document.querySelectorAll('.case img')].every(i=>i.naturalWidth>0)")
            checks['browser_checks']['embedded_images']=10
            if recovery_present:
                recovery=js("""(()=>{const section=document.getElementById('recovery-action50-n25');
                    return {pairedEpisodes:Number(section.dataset.pairedEpisodes),
                            tasks:[...section.querySelectorAll('[data-recovery-task]')].map(row=>row.dataset.recoveryTask),
                            chartTitle:!!section.querySelector('#recovery-chart-title')};})()""")
                assert recovery['pairedEpisodes']==250,recovery
                assert recovery['tasks']==[f'T{i}' for i in range(1,11)],recovery
                assert recovery['chartTitle'],recovery
                checks['browser_checks']['recovery_data']=recovery
            js("document.documentElement.style.scrollBehavior='auto';document.querySelectorAll('.case').forEach(d=>d.open=false);document.getElementById('diagnosis').scrollIntoView({behavior:'instant'})")
            shot=call('Page.captureScreenshot',{'format':'png'})
            Path('/tmp/vla-report-diagnosis.png').write_bytes(base64.b64decode(shot['data']))
            for width,height in [(1440,1150),(390,844)]:
                call('Emulation.setDeviceMetricsOverride',{'width':width,'height':height,'deviceScaleFactor':1,'mobile':False})
                js('window.scrollTo(0,0)')
                overflow=js('document.documentElement.scrollWidth>window.innerWidth')
                assert not overflow,(width,overflow)
                checks['browser_checks'][f'no_horizontal_overflow_{width}']=True
                shot=call('Page.captureScreenshot',{'format':'png'})
                Path(f'/tmp/vla-report-{width}.png').write_bytes(base64.b64decode(shot['data']))
                if recovery_present:
                    recovery_layout=js("""(()=>{const section=document.getElementById('recovery-action50-n25');
                        section.scrollIntoView({behavior:'instant',block:'start'});
                        const rect=section.getBoundingClientRect(),style=getComputedStyle(section);
                        return {height:rect.height,left:rect.left,right:rect.right,
                                visibleHeight:Math.max(0,Math.min(rect.bottom,innerHeight)-Math.max(rect.top,0)),
                                display:style.display,visibility:style.visibility,
                                viewportWidth:innerWidth,
                                horizontalOverflow:document.documentElement.scrollWidth>innerWidth};})()""")
                    assert recovery_layout['height']>0 and recovery_layout['visibleHeight']>0,(width,recovery_layout)
                    assert recovery_layout['display']!='none' and recovery_layout['visibility']=='visible',(width,recovery_layout)
                    assert recovery_layout['left']>=-1 and recovery_layout['right']<=width+1,(width,recovery_layout)
                    assert not recovery_layout['horizontalOverflow'],(width,recovery_layout)
                    checks['browser_checks'][f'recovery_layout_{width}']=recovery_layout
                    shot=call('Page.captureScreenshot',{'format':'png'})
                    screenshot=Path(f'/tmp/vla-report-recovery-{width}.png')
                    screenshot.write_bytes(base64.b64decode(shot['data']))
                    checks['browser_checks'][f'recovery_screenshot_{width}']=str(screenshot)
    finally:
        proc.terminate();proc.wait(timeout=10)
checks['status']='PASS'
(args.output or P/'report_validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
print(json.dumps(checks,ensure_ascii=False,indent=2))
