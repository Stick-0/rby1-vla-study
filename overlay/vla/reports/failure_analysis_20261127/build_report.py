"""Build a standalone Korean HTML report from the verified local evaluation."""
import base64
import html
import io
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/vla-report-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

P = Path(__file__).resolve().parent
ROOT = P.parents[2]
E = ROOT / 'vla/runs/eval_smolvla_t1_t10'
A = json.loads((P / 'analysis.json').read_text())
PP = json.loads((P / 'pickplace_findings.json').read_text())
AR = json.loads((P / 'articulated_findings.json').read_text())
R = json.loads((E / 'results.json').read_text())
assert A['successes'] == 274 and A['failures'] == 226
assert A['failure_stages'] == {'grasp':111,'transport':33,'place':76,'timeout':2,'approach':4}
labels = {'approach':'접근','grasp':'파지·들기','transport':'운반','place':'배치·조작','timeout':'종료 판정 후보'}
colors = {'approach':'#607d8b','grasp':'#dc7949','transport':'#b75d78','place':'#6176b1','timeout':'#b49a48'}
tasks = {t['task']:t for t in A['tasks']}
def link(path, label):
    return f'<a href="{html.escape(os.path.relpath(path,P))}">{html.escape(label)}</a>'
def svg(fig):
    s=io.StringIO(); fig.savefig(s,format='svg',bbox_inches='tight',facecolor='white'); plt.close(fig)
    return s.getvalue()[s.getvalue().index('<svg'):]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c5cbd5','text.color':'#263448','axes.labelcolor':'#263448','xtick.color':'#526176','ytick.color':'#526176','svg.fonttype':'none'})

fig,ax=plt.subplots(figsize=(9.5,4.1))
y=np.arange(10); rates=np.array([t['rate']*100 for t in R['tasks']])
err=np.array([[t['rate']*100-t['ci95'][0]*100 for t in R['tasks']],[t['ci95'][1]*100-t['rate']*100 for t in R['tasks']]])
ax.barh(y,rates,height=.54,color=['#dc7949' if t['task'] in ['T3','T7','T10'] else '#237e80' for t in R['tasks']],zorder=2)
ax.errorbar(rates,y,xerr=err,fmt='none',ecolor='#24354c',capsize=3,linewidth=1,zorder=3)
for i,t in enumerate(R['tasks']): ax.text(109,i,f"{t['successes']}/50  ·  {t['rate']:.0%}",va='center',fontsize=10)
ax.set(yticks=y,yticklabels=[t['task'] for t in R['tasks']],xlim=(0,128),xticks=[0,25,50,75,100],xlabel='Success rate (%) · 95% Clopper–Pearson interval')
ax.invert_yaxis(); ax.grid(axis='x',alpha=.15,zorder=0); fig.tight_layout()
success_chart=svg(fig)

def trace(task,seed):
    with np.load(E/task/f'episode_seed{seed}.npz') as z: return [json.loads(s) for s in z['trace']]
fig,axs=plt.subplots(1,2,figsize=(11,3.5))
for ax,task,fail,win,th in [(axs[0],'T4',100000,100001,.1148142815),(axs[1],'T7',100000,100005,.0688885689)]:
    for seed,c,kind in [(fail,'#dc7949','failure'),(win,'#237e80','success')]:
        tr=trace(task,seed); q=np.array([r['StorageFurniture136_Drawer001_joint'] for r in tr])*1000
        ax.plot(np.arange(len(q))/15,q,color=c,label=f'{kind} / {seed}',linewidth=1.7)
    ax.axhline(th*1000,color='#64748b',ls='--',lw=1,label=f'joint threshold {th*1000:.2f} mm')
    ax.set(title=f'{task}: top-drawer displacement',xlabel='Simulation time (s)',ylabel='Joint position (mm)'); ax.legend(fontsize=8,loc='best'); ax.grid(alpha=.13)
fig.tight_layout(); joint_chart=svg(fig)

task_notes={
'T1':('검은 그릇 → 접시','9회 실패 중 5회 들기 미달, 3회 운반 실패. 성공률은 높지만 파지 오차가 남음.'),
'T2':('과자 상자 위 그릇 → 접시','26회 중 20회(76.9%) 들기 미달. 이 20회 모두 TCP가 물체 중심 8cm 이내에 접근.'),
'T3':('케첩 → 바구니','38회 중 30회(78.9%) 들기 미달. 그중 12회는 상승량 3cm 미만인 채 XY로 3cm 이상 이동.'),
'T4':('위 서랍 열기','26회 모두 마지막 열림 기준 미달. 16회는 기준 통과 후 다시 미달, 1회는 반올림 경계로 통과 여부 불확실.'),
'T5':('전자레인지 열기','10회 중 9회 최종 문 각도 0.9425rad 미달. 나머지 1회는 완전한 성공 조건 기록이 없어 원인 미확정.'),
'T6':('스토브 켜기','유일한 실패는 노브 최대 0.7228rad → 최종 0.1192rad. 0.35rad 기준을 넘었다가 되돌아감.'),
'T7':('위 서랍 열고 그릇 넣기','42회 중 최종 서랍 열림 부족 29회, 그릇 들기 미달 27회. 두 현상 동시 발생 19회.'),
'T8':('가운데 그릇 → 뒤쪽 그릇','7회 중 5회 들기 미달. 운반 1회, 근접 배치 1회로 자동 분류.'),
'T9':('아래 서랍에 그릇 넣고 닫기','25회 중 14회 들기 미달. 7회는 그릇 내부 위치 근사조건을 만족하지만 서랍이 충분히 닫히지 않음.'),
'T10':('수프·토마토소스 → 바구니','42회 중 34회(81.0%)는 두 물체 중 적어도 하나가 들기 미달. 29회는 한 물체만 목표 근처에 남음.')}
rows=''
for t in R['tasks']:
    k=t['task']; d=tasks[k]
    rows+=f'<tr><th>{k}</th><td>{task_notes[k][0]}</td><td class="num">{t["successes"]}/50<br><strong>{t["rate"]:.0%}</strong></td><td class="num">{50-t["successes"]}</td>'+''.join(f'<td class="num">{d["stages"].get(s,0)}</td>' for s in labels)+f'<td class="note">{task_notes[k][1]}</td></tr>'
rows+='<tr class="total"><th colspan="2">전체</th><td>274/500<br>54.8%</td><td>226</td>'+''.join(f'<td>{A["failure_stages"][s]}</td>' for s in labels)+'<td>단계는 실패 226회에만 적용한 휴리스틱 분류</td></tr>'

video_notes={
'T1':'처음 그릇을 잡으려 한 뒤 그릇이 접시까지 이동하지 않는다. 최대 높이 상승 1.81cm, 최종 접시 XY 거리 26.79cm.',
'T2':'상자 위 그릇이 장면 끝까지 남는다. 접근은 했지만 안정적으로 들어 올리지 못하는 유형의 예다.',
'T3':'10.1초 표본에서 케첩이 옆으로 누워 있고, 마지막까지 바구니 밖에 남는다. 넘어짐 이후 운반 회복이 보이지 않는다.',
'T4':'서랍을 당겼지만 마지막 열림 113.8mm로 기준 114.8mm에 1.0mm 부족하다. 최대 127.1mm에서 최종값이 줄었다.',
'T5':'문이 부분적으로 열리지만 최종 성공 각도에 못 미친다. 각도 부족이 있는 대표 실패다.',
'T6':'노브가 기준 이상으로 회전한 뒤 되돌아가는 에피소드. 한 사례이므로 T6 전체의 일반적 원인으로 확장하지 않는다.',
'T7':'그릇이 서랍 옆에 남은 채 팔 동작이 이어진다. 마지막 서랍 변위 89.6mm는 기준을 넘지만, 그릇 최대 상승은 21.8mm로 들기 미달인 사례다.',
'T8':'그릇 이동·겹침이 완성되지 않은 실패 표본. 정량 진단은 아래 에피소드 표에서 확인할 수 있다.',
'T9':'그릇 중심은 내부 위치 근사조건에 도달했으나 마지막 서랍 변위가 8.8mm로 닫힘 기준 약 1.148mm에 못 미친다. 전면 영상에서는 그릇이 가려져 관절·위치 기록을 함께 확인해야 한다.',
'T10':'수프는 바구니 중심에서 4.27cm에 도달하지만 토마토소스 최대 상승은 0.83cm, 최종 목표 거리는 34.43cm다.'}
gallery=''
for k in ['T3','T7','T10','T4','T2','T9','T1','T5','T6','T8']:
    t=tasks[k]; b64=base64.b64encode((P/'assets'/f'{k}_failure.jpg').read_bytes()).decode()
    seed=int(t['videos']['failure'].split('seed')[1].split('.')[0])
    links=' · '.join(link(E/k/t['videos'][x],f'{"실패" if x=="failure" else "성공"} 영상 열기') for x in ['failure','success'])
    gallery+=f'<details class="case"><summary>{k} · {task_notes[k][0]} <span>실패 seed {seed}</span></summary><p>{video_notes[k]}</p><img loading="lazy" src="data:image/jpeg;base64,{b64}" alt="{k} 실제 실패 영상의 6개 시점"><p>{links}</p></details>'

pp={(r['task'],r['seed']):r for r in PP['episodes']}
ar={(r['task'],r['seed']):r for r in AR['per_episode']}
objects={'bowl':'그릇','middle_bowl':'가운데 그릇','ketchup':'케첩','alphabet_soup':'수프','tomato_sauce':'토마토소스'}
episodes=[]
for r in A['episodes']:
    if r['success']: continue
    key=(r['task'],r['seed']); facts=[]
    if key in pp:
        for name,v in pp[key]['objects'].items(): facts.append(f"{objects[name]}: 최대 상승 {v['lift_m']*100:.2f}cm / 최종 목표 XY 거리 {v['final_xy_goal_m']*100:.2f}cm")
    if key in ar:
        v=ar[key]; unit='rad' if r['task'] in ['T5','T6'] else 'm'
        facts.append(f"관절 최대 {v['q_max']:.4f}, 최종 {v['q_final']:.4f}{unit} / 기준 {v['joint_threshold']:.5f}{unit}")
        if 'bowl_lift_max' in v: facts.append(f"그릇 최대 상승 {v['bowl_lift_max']*100:.2f}cm")
    episodes.append({'task':r['task'],'seed':r['seed'],'stage':r['proxy_stage'],'label':labels[r['proxy_stage']],'seconds':r['sim_seconds'],'facts':' · '.join(facts),'reason':r['proxy_reason'],'file':os.path.relpath(E/r['task']/f"episode_seed{r['seed']}.npz",P)})

source_items=[(E/'results.json','공식 평가 집계 results.json'),(ROOT/'vla/runs/eval_smolvla_20261126/eval.log','평가 실행 로그'),(ROOT/'vla/runs/eval_smolvla_20261126/validation.json','500회 산출물 검증 결과'),(ROOT/'vla/runs/eval_smolvla_20261126/run.json','실행 조건·체크포인트 해시'),(ROOT/'vla/runs/train_smolvla_20261126/status.json','학습 완료 기록'),(ROOT/'vla/runs/postprocess_oracle_20261125/merged_validation.json','변환·병합 검증 결과'),(ROOT/'lightwheel_rby1_transfer/vla_lab/scripts/failure_analysis.py','자료의 실패 분류 코드'),(ROOT/'lightwheel_rby1_transfer/scripts/vendor/original_predicates.py','원본 성공 판정·래치 코드'),(ROOT/'lightwheel_rby1_transfer/scripts/success_original.py','RB-Y1 성공 판정 어댑터'),(P/'analysis.json','이번 보고서 전체 집계·출처 SHA-256'),(P/'pickplace_findings.json','물체별 이동 분석 원자료'),(P/'articulated_findings.json','관절·복합과제 분석 원자료')]
source_html=''.join(f'<li>{link(p,n)}</li>' for p,n in source_items)
stage_bars=''.join(f'<div class="stage"><div><i style="background:{colors[k]}"></i>{labels[k]} <b>{A["failure_stages"][k]}회 <span>{A["failure_stages"][k]/226:.1%}</span></b></div><div class="rail"><span style="width:{A["failure_stages"][k]/226*100}%;background:{colors[k]}"></span></div></div>' for k in labels)

doc='''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>SmolVLA 평가 실패 분석 · T1–T10</title>
<style>
:root{--ink:#18293c;--muted:#5c6b7c;--teal:#237e80;--orange:#dc7949;--line:#dce3e9;--paper:#fff;--bg:#f3f6f8}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.75 'Noto Sans CJK KR','Malgun Gothic',sans-serif}a{color:#166c85;text-underline-offset:3px}header{background:#122b3b;color:#fff;padding:55px max(24px,calc((100vw - 1160px)/2)) 44px}.eyebrow{letter-spacing:.16em;font-size:12px;font-weight:700;color:#94d2cc}h1{font-size:clamp(29px,4vw,46px);line-height:1.25;margin:13px 0 16px;letter-spacing:-.045em}header p{max-width:850px;color:#cddce6;margin:9px 0}.runline{font-size:12px;color:#a9c0d0;margin-top:24px}main{max-width:1210px;margin:auto;padding:26px 24px 70px}nav{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 24px}nav a{font-size:13px;text-decoration:none;padding:7px 12px;background:#fff;border:1px solid var(--line);border-radius:6px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.card,.panel{background:#fff;border:1px solid var(--line);border-radius:12px}.card{padding:22px}.metric{font-size:35px;font-weight:750;line-height:1.35;letter-spacing:-.04em}.card small{color:var(--muted);font-size:12px}.card .label{font-size:13px;color:var(--muted)}section{margin-top:32px}.panel{padding:28px;margin-top:18px}h2{font-size:25px;letter-spacing:-.035em;margin:0 0 14px}h3{font-size:18px;letter-spacing:-.02em;margin:6px 0 10px}p{margin:10px 0}.lede{font-size:18px;font-weight:650}.muted,.caption{color:var(--muted);font-size:13px}.badge{display:inline-block;padding:2px 9px;background:#edf5f3;color:#206d68;border-radius:5px;font-size:11px;font-weight:700;margin-right:7px}.badge.hypo{background:#fff1e6;color:#96501d}.grid2{display:grid;grid-template-columns:1.3fr 1fr;gap:24px}.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.finding{background:#fff;border:1px solid var(--line);border-top:4px solid var(--orange);padding:24px;border-radius:8px}.finding .big{font-size:32px;font-weight:700;letter-spacing:-.04em}.callout{border-left:4px solid var(--teal);background:#edf6f5;padding:15px 19px;margin:18px 0}.warning{border-left-color:var(--orange);background:#fff5ed}.chart svg{max-width:100%;height:auto;display:block}.stage{margin:17px 0}.stage>div:first-child{display:flex;align-items:center;font-size:13px}.stage i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:8px}.stage b{margin-left:auto}.stage b span{font-weight:400;color:var(--muted);margin-left:8px}.rail{height:8px;background:#eef1f5;border-radius:4px;margin-top:7px;overflow:hidden}.rail span{height:100%;display:block}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;vertical-align:top;padding:12px 10px;border-bottom:1px solid var(--line)}thead th{background:#edf2f5;white-space:nowrap;font-size:12px}tbody th{font-weight:750}.num{text-align:center;font-variant-numeric:tabular-nums;white-space:nowrap}.note{min-width:255px}.total{background:#f4f8f8;font-weight:700;text-align:center}.total td{text-align:center}.priority td:first-child{font-weight:750;white-space:nowrap}.priority td{min-width:135px}.case{background:#fff;border:1px solid var(--line);border-radius:8px;margin:10px 0;padding:15px 18px}.case summary{cursor:pointer;font-weight:700}.case summary span{float:right;font-size:12px;color:var(--muted);font-weight:400}.case img{width:100%;border-radius:6px}.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:15px 0}select,input,button{font:inherit;font-size:13px;border:1px solid #bbc8d1;border-radius:5px;padding:8px 11px;background:#fff;color:var(--ink)}button{cursor:pointer}button:hover{background:#edf5f5}button:disabled{opacity:.45;cursor:default}#episodeTable{font-size:12px}#episodeTable td:nth-child(5){min-width:310px}#episodeTable details{color:var(--muted);font-size:11px}code,pre{font-family:'DejaVu Sans Mono',monospace;font-size:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:18px;background:#132c3b;color:#e2edf0;border-radius:8px}ul{padding-left:22px}.sources{columns:2;column-gap:35px}.sources li{break-inside:avoid;margin:5px 0}footer{font-size:12px;color:var(--muted);padding-top:20px;border-top:1px solid var(--line);margin-top:30px}noscript{display:block;padding:15px;background:#fff0dd}@media(max-width:760px){header{padding:32px 22px}.cards{grid-template-columns:repeat(2,1fr)}.grid2,.grid3{grid-template-columns:1fr}.panel{padding:20px}.metric{font-size:30px}.sources{columns:1}.case summary span{float:none;display:block}main{padding:22px 14px}.priority{min-width:850px}}@media print{body{background:#fff;font-size:11px}header{padding:20px;background:#122b3b!important;print-color-adjust:exact}h1{font-size:28px}main{padding:0}.panel,.card,.finding{break-inside:avoid}nav,.controls,#episodeTable,.pager,.case:not([open]){display:none}section{margin-top:18px}.sources{columns:2}a{color:inherit}.grid3{grid-template-columns:1fr 1fr 1fr}.caption{font-size:10px}}
</style></head><body>
<header><div class="eyebrow">RB-Y1 · SMOLVLA · EVALUATION REVIEW</div><h1>실패는 어디에서 반복되는가</h1><p>25,000 step 체크포인트의 T1–T10 평가 로그와 500개 동작 기록을 분석했습니다.<br>주요 병목은 물체를 들어 올리는 단계, 서랍 조작의 완료 여유, 복합 과제의 부분 완료입니다.</p><div class="runline">평가 2026.11.26 13:35 → 11.27 02:18 KST · 분석 2026.11.27 · 고정 seed 100000–100049 / 과제당 50회</div></header>
<main><nav><a href="#overview">평가 결과</a><a href="#patterns">실패 분포</a><a href="#diagnosis">핵심 진단</a><a href="#experiments">원인 가설·실험</a><a href="#videos">영상 근거</a><a href="#episodes">226회 상세</a><a href="#method">방법·출처</a></nav>
<div class="cards"><div class="card"><div class="label">전체 성공률</div><div class="metric">54.8%</div><small>274 성공 / 500 평가</small></div><div class="card"><div class="label">실패 에피소드</div><div class="metric">226회</div><small>모두 해당 과제 horizon에 도달</small></div><div class="card"><div class="label">T3·T7·T10 실패 집중도</div><div class="metric">54.0%</div><small>122 / 226회 · 세 과제 우선 분석</small></div><div class="card"><div class="label">자동 분류상 파지·들기</div><div class="metric">49.1%</div><small>111 / 226회 · 근사 진단값</small></div></div>
<section id="overview" class="panel"><h2>1. 평가 결과와 우선순위</h2><p class="lede">T7·T10은 16%, T3는 24%로 낮습니다. T6은 98%로 같은 정책 안에서도 과제별 편차가 큽니다.</p><div class="grid2"><div class="chart">{{SUCCESS_CHART}}</div><div><h3>먼저 다룰 실패</h3><p><b>① 파지 후 실제 들어 올리기:</b> T2·T3·T10의 실패 상당수에서 물체가 3cm 이상 상승하지 않습니다. TCP 접근과 안정적인 파지는 구분해야 합니다.</p><p><b>② 조작 완료 여유 확보:</b> T4와 T7은 서랍이 움직여도 성공 기준을 충분히 넘기지 못하거나 다시 기준 아래로 돌아갑니다.</p><p><b>③ 복합 과제의 남은 목표:</b> T10은 한 물체만 목표 근처에 둔 채 종료되는 실패가 29회입니다.</p><p class="caption">오차막대는 과제별 50회 성공/실패의 95% Clopper–Pearson 구간입니다. 학습을 여러 번 반복해 얻은 평균±표준편차가 아닙니다.</p></div></div></section>
<section id="patterns"><h2>2. 어느 단계에서 실패하는가</h2><div class="panel grid2"><div>{{STAGE_BARS}}</div><div><h3>분류는 원인 탐색의 출발점</h3><p>자료의 <code>failure_analysis.py</code>를 실제 실패 226회에 그대로 적용했습니다. 파지·들기 111회와 배치·조작 76회가 합쳐 82.7%입니다.</p><p>분류는 TCP 거리, 물체 중심의 상승·이동, 마지막 목표 거리, 관절값에 의존합니다. 접촉력·물체 자세·정확한 내부 배치 여부는 기록만으로 확정할 수 없습니다.</p><div class="callout warning"><b>“시간 초과”를 원인으로 오해하지 않기</b><br>226회 모두 제한 시간에 종료됐지만, 분류기의 <code>timeout</code> 후보는 2회뿐입니다. 이것도 완전한 성공 조건을 재현한 결과가 아니므로 “시간만 늘리면 해결”이라고 결론 낼 수 없습니다.</div></div></div>
<div class="panel"><div class="scroll"><table><thead><tr><th>과제</th><th>목표</th><th>성공</th><th>실패</th><th>접근</th><th>파지·들기</th><th>운반</th><th>배치·조작</th><th>종료 후보</th><th>동작 기록으로 보강한 해석</th></tr></thead><tbody>{{TASK_ROWS}}</tbody></table></div><p class="caption">들기 미달 = 초기 물체 중심 대비 최대 높이 상승 &lt; 3cm. 이 기준은 진단용이며 실제 파지 성공의 충분조건이 아닙니다. 복합 과제의 여러 결함은 서로 겹칠 수 있습니다.</p></div></section>
<section id="diagnosis"><h2>3. 핵심 진단: 초기 실패가 이후 동작까지 이어짐</h2><div class="grid3"><article class="finding"><span class="badge">관측</span><h3>T3 · 들어 올리기 전후의 실패</h3><div class="big">30 / 38</div><p>실패의 78.9%에서 케첩 상승이 3cm 미만입니다. 이 중 12회는 XY로 3cm 이상 수평 이동했습니다. 들기 미달 30회 중 29회에서 가까이 접근했던 TCP가 바구니 위를 통과하는 운반 궤적 근사조건을 만족했습니다.</p><p>최대 상승량 중앙값은 성공 <b>30.1cm</b>, 실패 <b>0.47cm</b>. 실패 38회 모두 바구니 중심 10cm 이내에 한 번도 들어오지 않았고, 마지막 10초의 물체 이동 범위는 모두 1mm 미만입니다.</p><p class="muted">파지 위치·자세 또는 닫기 시점 오차가 후보입니다. 원인별 기여도를 접촉 기록 없이 분리할 수는 없습니다.</p></article><article class="finding"><span class="badge">관측</span><h3>T7 · 서랍과 그릇의 동시 문제</h3><div class="big">29 + 27 − 19</div><p>실패 42회 중 최종 서랍 열림 부족 29회, 그릇 들기 미달 27회이며 19회가 겹칩니다.</p><p>서랍이 충분히 열린 실패 13회도 그릇 들기 미달 8회, 운반 4회, 근접 배치 1회로 나뉩니다. 서랍만 개선하면 전부 해결되는 구조가 아닙니다.</p><p class="muted">하위 목표의 완료 상태를 확인하지 못하고 이후 동작으로 진행하는 문제가 후보입니다.</p></article><article class="finding"><span class="badge">관측</span><h3>T10 · 한 물체만 목표 근처</h3><div class="big">29 / 42</div><p>실패 42회 중 수프만 목표 근처 11회, 소스만 18회, 둘 다 멀리 남은 경우 13회입니다.</p><p>수프 들기 미달 25회, 소스 들기 미달 19회, 둘 다 미달 10회. 적어도 하나가 들기 미달인 실패는 <b>34회</b>입니다.</p><p class="muted">순서상 두 번째 물체만의 문제가 아닙니다. 두 대상 각각의 파지와 미완료 목표 회복을 나눠 검증해야 합니다.</p></article></div>
<div class="panel"><h3>서랍 과제: “움직였음”과 “충분히 완료함” 사이의 차이</h3><div class="chart">{{JOINT_CHART}}</div><p class="caption">이번 실행의 대표 실패·성공 에피소드. 성공 에피소드는 조기 종료되므로 선 길이가 짧습니다. 수평선은 전체 성공 조건 중 관절값 조건만 표시합니다.</p><div class="grid2"><div><p><b>T4:</b> 실패 26회 중 16회는 정확한 기준 114.814mm를 넘었다가 마지막에 미달했고, 1회는 기록 반올림 때문에 기준 통과 여부가 불확실합니다. 22회는 기준과 최종값 차이가 10mm 이내이며, 그중 16회는 5mm 이내입니다. 충분한 당김 여유와 손을 빼는 과정의 상태 변화가 우선 점검 대상입니다.</p><p><b>T7:</b> 열림 부족 실패 29회 중 15회는 68.889mm를 넘었다가 다시 미달했습니다. 서랍을 여는 단계와 그릇을 운반하는 단계 사이의 상호작용을 확인할 필요가 있습니다.</p></div><div><p><b>T9:</b> 실패 25회 중 7회는 그릇의 내부 위치 근사조건을 만족하지만 서랍 최종 변위가 2.6–100.6mm로 닫힘 기준 1.148mm 이하를 충족하지 못했습니다. 그릇이 내부 위치 근사조건 밖인데 서랍이 닫힌 실패는 6회 확실하며, 추가 1회는 닫힘 판정의 반올림 경계에 있습니다.</p><div class="callout"><b>해석 한계:</b> 관절이 기준을 넘었다는 사실은 전체 성공 판정이 성립했다는 뜻이 아닙니다. 그리퍼 거리·접촉 등 다른 조건을 함께 만족해야 합니다.</div></div></div></div></section>
<section id="experiments" class="panel"><h2>4. 원인 가설과 다음 검증 실험</h2><p>아래 원인은 관측 패턴을 설명하는 가설입니다. 현재 로그만으로 인과관계를 확정하지 않았으며, 추가 학습·평가는 아직 실행하지 않았습니다.</p><div class="scroll"><table class="priority"><thead><tr><th>우선순위</th><th>가설과 근거</th><th>한 번에 바꿀 요소</th><th>고정할 조건·판단 지표</th></tr></thead><tbody>
<tr><td>P1 · 추론 설정</td><td><span class="badge hypo">가설</span>접촉 직전·직후의 오차를 늦게 수정한다.<br>실제 설정은 15Hz에서 50개 동작을 실행한 후 재계획하므로 간격이 약 3.33초다.</td><td>동일 체크포인트에서 <code>n_action_steps</code>만 50 → 25 → 10으로 변경한다. 50개 예측 청크의 실행 길이를 줄이는 실험이다.</td><td>카메라·seed·horizon·성공 판정 동일. 우선 T2/T3/T7/T10, 확인 후 T1–T10 전체. 성공률, 3cm 들기 도달률, 서랍 기준 미달률, 추론/실행 시간 기록. 같은 seed 쌍의 성공↔실패 변화를 비교한다.</td></tr>
<tr><td>P2 · 완료 여유</td><td><span class="badge hypo">가설</span>시연에서 학습한 당김/놓기 동작이 판정 경계 주변에서 여유가 작다.<br>T4 실패 22/26이 기준에서 10mm 이내다.</td><td>허용된 학습 seed에서 서랍을 더 충분히 당기고 손을 빼는 시연 조건 하나를 변경한다. 성공 임계값은 바꾸지 않는다.</td><td>총 시연 수·학습 step·학습 seed·평가 seed 동일. 최종 관절 여유, 기준 통과 후 재미달 비율, 전체 성공률 측정. 먼저 수집 규정에 맞는 시연 변경 범위 확인.</td></tr>
<tr><td>P3 · 복구 행동</td><td><span class="badge hypo">가설</span>성공 시연 중심 학습으로 밀림·넘어짐·놓친 물체에 대한 회복이 부족하다.<br>T3 대표 영상의 넘어진 케첩, T10의 한 물체만 목표 근처에 둔 29회가 근거다.</td><td>허용된다면 시연 총량을 맞춰 일부를 복구 행동 시연으로 대체한다. P1 설정 변경과 동시에 적용하지 않는다.</td><td>평가 seed를 학습에 사용하지 않는다. T10은 물체별 들기·목표 근접률을 함께 보고한다. 단순 데이터 증량 효과와 복구 행동 효과를 분리한다.</td></tr>
<tr><td>P0 · 판정 계측</td><td><span class="badge">필요 기록</span>경계 사례를 판정할 정보가 부족하다.<br><code>timeout</code> 2회와 접촉·자세 관련 원인은 미확정이다.</td><td>다음 평가에서 raw predicate, 래치 상태, 하위 성공 조건, 접촉력·자세·속도, 재계획 시점을 추가 기록한다.</td><td>계측 추가가 동작·성공 기준을 바꾸지 않도록 확인한다. 가능하면 같은 조건 반복 실행으로 시뮬레이터 변동도 확인한다.</td></tr>
</tbody></table></div><div class="callout"><b>권장 시작:</b> 재학습 없이 가능한 P1부터 시행하고, 개선이 나타나는 과제와 실패 단계가 가설과 맞는지 확인합니다. 재계획을 자주 하면 추론 비용이 증가하고 샘플링 횟수도 달라지므로 개선을 보장하지 않습니다. 같은 평가 seed로 여러 설정을 선택하면 평가셋에 맞춘 선택 편향이 생기므로, 설정 선택 과정과 최종 검증을 분리해 기록해야 합니다.</div></section>
<section id="videos"><h2>5. 실제 실패 영상의 시간별 표본</h2><p class="caption">각 과제에서 저장된 첫 실패 영상의 6개 시점을 추출했습니다. 영상 전체를 자동으로 전수 판독한 결과가 아니며, 이 표본의 빈도를 전체 실패 비율로 해석하면 안 됩니다. 수치 집계는 500개 NPZ 전체를 사용했습니다.</p>{{GALLERY}}</section>
<section id="episodes" class="panel"><h2>6. 실패 226회 상세 기록</h2><p class="caption">과제·단계·seed로 필터링할 수 있습니다. 거리·상승값은 로그에서 다시 계산했습니다. 원문 진단과 NPZ를 함께 확인할 수 있습니다.</p><noscript>필터 기능에는 JavaScript가 필요합니다. 전체 기록은 함께 저장된 analysis.json에서 확인할 수 있습니다.</noscript><div class="controls"><label>과제 <select id="taskFilter"><option value="">전체</option>''' + ''.join(f'<option>T{i}</option>' for i in range(1,11)) + '''</select></label><label>단계 <select id="stageFilter"><option value="">전체</option>''' + ''.join(f'<option value="{k}">{v}</option>' for k,v in labels.items()) + '''</select></label><label>seed <input id="seedFilter" placeholder="예: 100000" inputmode="numeric" size="12"></label><button id="download">현재 목록 CSV</button><span id="count" class="muted"></span></div><div class="scroll"><table id="episodeTable"><thead><tr><th>과제</th><th>seed</th><th>분류</th><th>종료(s)</th><th>정량 근거</th><th>원자료</th></tr></thead><tbody id="episodeBody"></tbody></table></div><div class="controls pager"><button id="prev">이전</button><span id="pageLabel"></span><button id="next">다음</button></div></section>
<section id="method" class="panel"><h2>7. 분석 방법, 재현 조건과 해석 한계</h2><div class="grid2"><div><h3>이번 실행에서 확인한 사실</h3><ul><li>학습: oracle 500회, 188,315프레임, 25,000 step, batch 16, seed 1000. 최종 기록 loss 0.007.</li><li>평가: 마지막 체크포인트는 <code>025000</code>. 과제별 동일한 50개 seed, 15Hz, 청크 50 / 실행 50.</li><li>500개 NPZ의 action 값이 모두 유한하며 성공 플래그가 episodes.json과 일치. 실패 226회 모두 지정 horizon까지 실행.</li><li>자기접촉 기록 0/500. 이는 물체·서랍·카메라 마운트의 환경 접촉이 없었다는 뜻이 아님.</li><li>평가 GPU 최대 5.63GiB. 완료 기록과 산출물은 모두 존재. 로그의 <code>torch_dtype</code> 폐기 예정 안내는 실행 중단을 일으킨 오류로 볼 근거가 없음.</li><li>학습 loss가 낮다는 사실만으로 실제 제어 성공이나 일반화를 보장할 수 없음.</li></ul></div><div><h3>원인 확정을 제한하는 정보</h3><ul><li>NPZ는 매 동작 적용 전의 TCP·그리퍼 개방·물체 중심·관절값을 저장. 마지막 동작 적용 이후의 모든 상태를 포함하지는 않음.</li><li>물체 자세, 전체 속도, 접촉력, 하위 성공 조건과 래치 이력은 미저장. 정확한 파지 실패 원인은 추가 계측 필요.</li><li>자료 분류의 8cm 접근·3cm 상승·목표 XY 거리는 진단용 임계값. 실제 성공 판정과 동일하지 않음.</li><li>T10 분류기는 수프부터 검사해 첫 실패만 반환. 본 보고서는 두 물체를 각각 분석해 이를 보완.</li><li>성공 래치는 첫 참 조건을 캐시해 이후 카운트하는 구현. “3.5초 동안 연속으로 모든 조건 유지”로 해석하면 안 됨.</li><li>단일 학습 seed·단일 평가 실행. 초기 배치, 학습 분포, 시뮬레이션 변동 중 어느 것이 성능 차이의 원인인지는 분리하지 않음.</li></ul></div></div><h3>분류 기준</h3><p class="caption">접근: TCP가 목표 8cm 이내에 못 들어오고 물체가 거의 움직이지 않음. 파지·들기: 물체 상승 3cm 미만 또는 관절 진행이 요구량의 10% 미만. 운반: 들어 올렸지만 최종 목표 거리 초과 또는 낮은 높이. 배치·조작: 목표 근처지만 거리·관절 기준 미달. 종료 후보: 근사 위치·관절 기준은 만족하지만 공식 성공 플래그는 거짓. T7/T9는 단계 순서에 따라 조건을 조합하며 내부 위치는 고정 좌표 근사치임.</p><p class="caption">물체 중심·관절값은 원래 기록에서 소수점 4자리로 반올림됩니다. mm 수준 경계 사례는 이 정밀도와 제어 주기(1/15초)를 고려해야 합니다. 본문의 최종값은 마지막 저장 상태를 뜻합니다. 정확한 USD 서랍 기준은 T4 114.814mm, T7 68.889mm, T9 1.148mm이며, 반올림 경계 사례는 별도 표시했습니다. 운반 궤적 근사조건은 물체에 가장 가까이 접근한 TCP가 목표 XY 10cm 이내·목표 중심보다 10cm 이상 높은 위치를 지나가는 것입니다. 들기 임계값을 2~5cm로 바꿔도 T3 들기 미달은 30~31/38회, T10은 수프 24~25/42회·소스 19/42회로 주요 경향이 유지됩니다. 보고서의 단계별 비율 분모는 226회, 과제별 성공률 분모는 50회입니다. 자료에 포함된 TA 예시 평가나 영상은 이번 수치·이미지에 사용하지 않았습니다.</p><h3>원자료와 분석 산출물</h3><ul class="sources">{{SOURCES}}</ul><p class="caption">실제 저장 위치: <code>/home/jm/robot_sim/vla/runs/eval_smolvla_t1_t10</code><br><code>~/vla_lab_runs</code>는 레포의 <code>vla/runs</code>를 가리키는 경로 별칭입니다. 본 HTML의 차트·이미지는 내장되어 있으며, 영상·원자료 링크는 현재 레포 구조에서 열립니다.</p><details><summary>분석 재생성 명령</summary><pre>cd /home/jm/robot_sim/vla/reports/failure_analysis_20261127
/home/jm/miniforge3/envs/lerobot-vla/bin/python analyze.py
/home/jm/miniforge3/envs/lerobot-vla/bin/python analyze_pickplace.py
/home/jm/miniforge3/envs/lerobot-vla/bin/python analyze_articulated.py
/home/jm/miniforge3/envs/lerobot-vla/bin/python build_report.py</pre><p class="caption">평가 로그와 체크포인트를 수정하지 않고 보고서 폴더에만 분석 산출물을 만듭니다.</p></details></section><footer>SmolVLA T1–T10 · 실제 평가에 기반한 사후 분석 · 작성일 2026-11-27 KST<br>확인된 실패 양상과 검증 전 원인 가설을 구분했습니다. 후속 실험 결과가 나오면 동일 지표로 비교할 수 있습니다.</footer></main>
<script id="episode-data" type="application/json">{{EPISODES}}</script><script>
'use strict';const data=JSON.parse(document.getElementById('episode-data').textContent);let page=0;const size=20;const el=id=>document.getElementById(id);const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));function filtered(){return data.filter(r=>(!el('taskFilter').value||r.task===el('taskFilter').value)&&(!el('stageFilter').value||r.stage===el('stageFilter').value)&&String(r.seed).includes(el('seedFilter').value.trim()))}function render(){const a=filtered(),n=Math.max(1,Math.ceil(a.length/size));page=Math.min(page,n-1);el('count').textContent=`${a.length}회 / 전체 226회`;el('pageLabel').textContent=`${page+1} / ${n}`;el('prev').disabled=page===0;el('next').disabled=page===n-1;el('episodeBody').innerHTML=a.slice(page*size,(page+1)*size).map(r=>`<tr><th>${esc(r.task)}</th><td>${r.seed}</td><td>${esc(r.label)}</td><td>${r.seconds}</td><td>${esc(r.facts)}<details><summary>자료 분류기 원문</summary>${esc(r.reason)}</details></td><td><a href="${esc(r.file)}">NPZ</a></td></tr>`).join('')||'<tr><td colspan="6">일치하는 기록이 없습니다.</td></tr>'}['taskFilter','stageFilter','seedFilter'].forEach(id=>el(id).addEventListener('input',()=>{page=0;render()}));el('prev').onclick=()=>{page--;render()};el('next').onclick=()=>{page++;render()};el('download').onclick=()=>{const q=v=>'"'+String(v).replace(/"/g,'""')+'"';const lines=[['task','seed','stage','sim_seconds','evidence','course_reason'],...filtered().map(r=>[r.task,r.seed,r.label,r.seconds,r.facts,r.reason])];const u=URL.createObjectURL(new Blob(['\uFEFF'+lines.map(r=>r.map(q).join(',')).join(String.fromCharCode(13,10))],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=u;a.download='failure_episodes.csv';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};render();
</script></body></html>'''
for k,v in {'SUCCESS_CHART':success_chart,'JOINT_CHART':joint_chart,'STAGE_BARS':stage_bars,'TASK_ROWS':rows,'GALLERY':gallery,'SOURCES':source_html,'EPISODES':json.dumps(episodes,ensure_ascii=False).replace('</','<\\/')}.items(): doc=doc.replace('{{'+k+'}}',v)
for name in ['action10_n25_section.html', 'recovery_action50_n25_section.html']:
    appendix=P/name
    if appendix.exists():
        doc=doc.replace('<footer>',appendix.read_text()+'<footer>',1)
report=P/'failure_analysis.html'
temporary=report.with_suffix('.html.tmp')
temporary.write_text(doc)
temporary.replace(report)
print(f'Created {P / "failure_analysis.html"} ({len(doc.encode()):,} bytes)')
