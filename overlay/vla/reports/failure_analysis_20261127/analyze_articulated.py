from pathlib import Path
import sys, json, numpy as np, importlib.util, collections
root=Path('/home/jm/robot_sim/vla/runs/eval_smolvla_t1_t10')
out=Path('/home/jm/robot_sim/vla/reports/failure_analysis_20261127')
spec=importlib.util.spec_from_file_location('fa','/home/jm/robot_sim/lightwheel_rby1_transfer/vla_lab/scripts/failure_analysis.py'); fa=importlib.util.module_from_spec(spec);spec.loader.exec_module(fa)
# Verified read-only from the USD authored limits via pxr. Runtime revolute units are radians.
DRAWER_LIMIT=0.2296285629272461
MICROWAVE_LIMIT_DEG=90.00020599365234
joints={'T4':('StorageFurniture136_Drawer001_joint',.5*DRAWER_LIMIT),'T5':('microjoint',.6*np.deg2rad(MICROWAVE_LIMIT_DEG)),'T6':('knob_center_joint',.35),'T7':('StorageFurniture136_Drawer001_joint',.3*DRAWER_LIMIT),'T9':('StorageFurniture136_Drawer003_joint',.005*DRAWER_LIMIT)}
output={'per_episode':[], 'task_summaries':{}, 'sources':['scripts/vendor/original_predicates.py','scripts/success_original.py','vla_lab/scripts/eval_smolvla.py','vla_lab/scripts/failure_analysis.py']}
def stats(vals):
 a=np.array(vals,dtype=float)
 return dict(n=len(a),min=round(float(a.min()),5),q25=round(float(np.quantile(a,.25)),5),median=round(float(np.median(a)),5),q75=round(float(np.quantile(a,.75)),5),max=round(float(a.max()),5)) if len(a) else None
for task,(joint,threshold) in joints.items():
 rows=[]
 for e in json.loads((root/task/'episodes.json').read_text()):
  z=np.load(root/task/f"episode_seed{e['seed']}.npz"); tr=[json.loads(x) for x in z['trace']];marks=json.loads(str(z['landmarks']))
  q=np.array([r[joint] for r in tr]);L=np.array([r['tcp_left'] for r in tr]);R=np.array([r['tcp_right'] for r in tr]); key='knob' if task=='T6' else 'handle';mark=np.array(marks[key]);mind=np.minimum(np.linalg.norm(L-mark,axis=1),np.linalg.norm(R-mark,axis=1))
  ok=q<=threshold if task=='T9' else (abs(q)>=threshold if task=='T6' else q>=threshold)
  stage,why=fa.classify(task,tr,marks)
  definitely_ok=(q+.00005<=threshold) if task=='T9' else (q-.00005>=threshold)
  possibly_ok=(q-.00005<=threshold) if task=='T9' else (q+.00005>=threshold)
  row={**e,'q_initial':float(q[0]),'q_min':float(q.min()),'q_max':float(q.max()),'q_final':float(q[-1]),'joint_threshold':threshold,'joint_goal_ever':bool(ok.any()),'joint_goal_final':bool(ok[-1]),'joint_first_goal_s':round(float(np.where(ok)[0][0]/15),2) if ok.any() else None,'joint_goal_fraction':round(float(ok.mean()),4),'min_tcp_to_initial_target_m':round(float(mind.min()),5),'ta_proxy_stage':stage,'ta_proxy_why':why,'target_initial':mark.tolist(), 'joint_goal_ever_definite':bool(definitely_ok.any()), 'joint_goal_ever_possible':bool(possibly_ok.any()), 'joint_goal_final_definite':bool(definitely_ok[-1]), 'joint_goal_final_possible':bool(possibly_ok[-1])}
  if task in ['T7','T9']:
   b=np.array([r['bowl'] for r in tr]);dist=np.minimum(np.linalg.norm(L-b,axis=1),np.linalg.norm(R-b,axis=1));lift=b[:,2]-b[0,2];inproxy=(b[:,2]<.8)&(abs(b[:,1])<.15)&(b[:,0]>.4)
   row.update(bowl_initial=b[0].tolist(),bowl_final=b[-1].tolist(),bowl_lift_max=round(float(lift.max()),5),bowl_shift_xy_max=round(float(np.linalg.norm(b[:,:2]-b[0,:2],axis=1).max()),5),bowl_final_xy_goal=round(float(np.linalg.norm(b[-1,:2]-([.53,.18] if task=='T7' else [.5,0]))),5),bowl_min_tcp=round(float(dist.min()),5),bowl_final_min_tcp=round(float(dist[-1]),5),bowl_first_lift3cm_s=round(float(np.where(lift>=.03)[0][0]/15),2) if (lift>=.03).any() else None,bowl_lowest_z=round(float(b[:,2].min()),5),bowl_final_inside_T9_proxy=bool(inproxy[-1]),bowl_ever_inside_T9_proxy=bool(inproxy.any()))
  rows.append(row)
 fail=[r for r in rows if not r['success']];succ=[r for r in rows if r['success']]
 sm={'n':len(rows),'success':len(succ),'failed':len(fail),'ta_failure_stages':dict(collections.Counter(r['ta_proxy_stage'] for r in fail)),'joint':joint,'threshold':threshold,'success_features':{},'failure_features':{}}
 for label,rs in [('success',succ),('failure',fail)]:
  sm[label+'_features']={k:stats([r[k] for r in rs]) for k in ['q_final','q_min','q_max','min_tcp_to_initial_target_m']+(['bowl_lift_max','bowl_shift_xy_max','bowl_final_xy_goal','bowl_min_tcp','bowl_final_min_tcp'] if task in ['T7','T9'] else [])}
  sm[label+'_counts']={'joint_goal_ever':sum(r['joint_goal_ever'] for r in rs),'joint_goal_final':sum(r['joint_goal_final'] for r in rs),'joint_goal_ever_but_lost':sum(r['joint_goal_ever'] and not r['joint_goal_final'] for r in rs),'target_within8cm':sum(r['min_tcp_to_initial_target_m']<=.08 for r in rs), 'joint_goal_ever_definite':sum(r['joint_goal_ever_definite'] for r in rs), 'joint_goal_ever_rounding_ambiguous':sum(r['joint_goal_ever_possible'] and not r['joint_goal_ever_definite'] for r in rs), 'joint_goal_final_definite':sum(r['joint_goal_final_definite'] for r in rs), 'joint_goal_final_rounding_ambiguous':sum(r['joint_goal_final_possible'] and not r['joint_goal_final_definite'] for r in rs)}
  if task in ['T7','T9']:
   sm[label+'_counts'].update(bowl_lift3cm=sum(r['bowl_lift_max']>=.03 for r in rs),bowl_lift10cm=sum(r['bowl_lift_max']>=.1 for r in rs),bowl_final_z_below_tableminus5cm=sum(r['bowl_final'][2]<.67 for r in rs),bowl_final_inside_T9_proxy=sum(r['bowl_final_inside_T9_proxy'] for r in rs))
 output['per_episode'].extend(rows);output['task_summaries'][task]=sm
output['measurement_notes']={
 'joint_rounding':'eval_smolvla.py saves joints to four decimals: resolution 0.0001 m (drawers) or 0.0001 rad (rotational joints), so comparisons within +/-0.00005 require care.',
 'exact_limits':{'drawer_upper_m':DRAWER_LIMIT,'microwave_upper_degrees':MICROWAVE_LIMIT_DEG,'verified_in':['environments/T04.usd','environments/T05.usd','environments/T07.usd','environments/T09.usd']},
 'predicate_scope':'Joint thresholds are only one component. True success additionally uses gripper distances to object/articulation bodies, force <0.1N, geometric inside tests (T7/T9), and delayed success latch. Traces omit force, body poses, quaternion and raw predicate, so full predicate cannot be reconstructed.',
 'classification_scope':'TA failure_analysis.py is ordered heuristic diagnosis. It prioritizes T7 drawer terminal state, masking concurrent bowl-grasp failure. T9 inside proxy (z<0.8, abs(y)<0.15, x>0.4) is not true oriented bounding-box containment.',
 'timing':'Trace is recorded before action; successful terminal tick is not stored and final failing action occurs after last trace. Report measurements describe recorded trace, not unrecorded post-action state.',
 'target_distance':'Minimum TCP distance uses initial handle/knob landmark, not moving current handle geometry.'
}
bytask={t:[r for r in output['per_episode'] if r['task']==t and not r['success']] for t in joints}
r4=bytask['T4'];r7=bytask['T7'];r9=bytask['T9']
output['report_findings']={
 'T4':{'failed':26,'below_final_joint_threshold':26,'ever_definitely_crossed_joint_threshold_then_below':sum(r['joint_goal_ever_definite'] for r in r4),'ever_crossing_rounding_ambiguous':sum(r['joint_goal_ever_possible'] and not r['joint_goal_ever_definite'] for r in r4),'shortfall_within_1cm':sum(0<r['joint_threshold']-r['q_final']<=.01 for r in r4),'shortfall_within_5mm':sum(0<r['joint_threshold']-r['q_final']<=.005 for r in r4),'conclusion_ko':'접근·접촉보다 개방 폭을 유지하며 물러나는 마무리가 취약하다. 단, 관절 임계값을 넘은 순간 전체 성공 조건이 참이었다는 뜻은 아니다.'},
 'T5':{'failed':10,'joint_threshold_never_met':9,'joint_goal_achieved_but_failed':1,'remaining_episode_seed':100014,'remaining_first_joint_goal_seconds':49.0,'horizon_seconds':812/15,'conclusion_ko':'9회는 문 개방각 부족. 나머지 1회는 관절 조건을 만족했지만 거리·접촉·지연 성공 조건 중 무엇이 막혔는지는 기록만으로 판별할 수 없다.'},
 'T6':{'failed':1,'seed':100001,'joint_max_rad':.7228,'joint_final_rad':.1192,'threshold_rad':.35,'conclusion_ko':'유일 실패는 회전 자체가 전혀 안 된 것이 아니라 켜짐 범위에 도달한 뒤 마지막 기록에서 범위를 벗어난 경우다.'},
 'T7':{'failed':42,'drawer_insufficient_final':29,'drawer_never_threshold':14,'drawer_threshold_met_then_lost':15,'bowl_never_lift3cm':27,'drawer_insufficient_and_no_lift':19,'drawer_sufficient_but_no_lift':8,'drawer_sufficient_and_lifted_but_failed':5,'success_qfinal_median_m':.196,'failure_qfinal_median_m':.05265,'conclusion_ko':'서랍 개방 부족과 그릇 파지 실패가 겹친다. 최종 서랍 조건을 만족한 13회 실패 중 8회도 그릇을 3cm 이상 들지 못했다. 첫 실패 단계만 집계하면 복합 실패를 가린다.'},
 'T9':{'failed':25,'bowl_never_lift3cm':14,'bowl_inside_proxy_but_not_closed':7,'inside_proxy_final_joint_m':{'min':.0026,'max':.1006},'bowl_outside_proxy_and_drawer_definitely_closed':sum(not r['bowl_final_inside_T9_proxy'] and r['joint_goal_final_definite'] for r in r9),'bowl_outside_proxy_and_drawer_closed_rounding_ambiguous':sum(not r['bowl_final_inside_T9_proxy'] and r['joint_goal_final_possible'] and not r['joint_goal_final_definite'] for r in r9),'conclusion_ko':'그릇을 못 든 상태에서도 서랍 닫기를 진행하는 사례와, 그릇을 안쪽으로 옮긴 뒤 마지막 몇 mm를 닫지 못하는 사례가 공존한다. inside는 중심 좌표 기반 대리 조건이며 실제 판정의 재현은 아니다.'}
}
output['hypotheses']=[
 {'hypothesis_ko':'50-step action queue 동안 환경 변화 반영이 늦어 접촉 후 궤적 오차 및 마무리 여유 부족이 누적될 수 있다.','evidence':'T4 final shortfall, T7 lost opening and combined grasp failure, T9 closing while bowl remains outside. These show symptoms, not causation.','test':'Same checkpoint and fixed 50 seeds; vary n_action_steps only from50 to25/10; compare per-task success and same joint/lift features.'},
 {'hypothesis_ko':'성공만 저장하는 oracle 데이터에 실패 복구 분기가 없어, 미파지 후에도 후속 동작을 이어갈 수 있다.','evidence':'T9 six definite closure episodes with bowl outside proxy; T7 drawer insufficiency and no-lift overlap19.','test':'Matched data budget and seeds; add recovery demonstrations or phase-confirmation behavior in separate controlled variant; do not silently alter benchmark success/horizon.'},
 {'hypothesis_ko':'서랍·문 조작에서 목표 임계값보다 충분히 큰 여유를 확보하고 안정적으로 놓는 행동이 부족하다.','evidence':'T4 22/26 final gaps within1cm; T7 15 failures cross opening threshold then lose it; T9 seven inside-proxy failures remain2.6–100.6mm open.','test':'Additional training demos with larger valid terminal margins versus unchanged baseline, identical training/eval budget.'}
]
out.joinpath('articulated_findings.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
print(json.dumps(output['report_findings'],ensure_ascii=False,indent=2))
