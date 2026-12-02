import importlib.util
import json
from collections import Counter
from pathlib import Path
import numpy as np

BASE = Path('/home/jm/robot_sim')
ROOT = BASE/'vla/runs/eval_smolvla_t1_t10'
OUT = BASE/'vla/reports/failure_analysis_20261127'
spec = importlib.util.spec_from_file_location('fa', BASE/'lightwheel_rby1_transfer/vla_lab/scripts/failure_analysis.py')
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)
TASKS = {'T1': ('plate', ['bowl'], .065), 'T2': ('plate', ['bowl'], .08), 'T3': ('basket', ['ketchup'], .1), 'T8': ('back_bowl', ['middle_bowl'], .14), 'T10': ('basket', ['alphabet_soup','tomato_sauce'], .1)}

rows=[]
for task,(goal,objects,radius) in TASKS.items():
    for ep in json.loads((ROOT/task/'episodes.json').read_text()):
        z=np.load(ROOT/task/f"episode_seed{ep['seed']}.npz")
        tr=[json.loads(x) for x in z['trace']]
        L=np.array([r['tcp_left'] for r in tr]); R=np.array([r['tcp_right'] for r in tr])
        G=np.array([r[goal] for r in tr])
        row={**ep,'objects':{}}
        for obj in objects:
            p=np.array([r[obj] for r in tr]); lift=p[:,2].max()-p[0,2]
            dxy=np.linalg.norm(p[:,:2]-G[:,:2],axis=1)
            dL=np.linalg.norm(L-p,axis=1); dR=np.linalg.norm(R-p,axis=1)
            firstlift=np.flatnonzero(p[:,2]-p[0,2]>=.03)
            near=dxy<=radius
            moved=(np.linalg.norm(p-p[0],axis=1)>=.03)
            cls,why=fa.pick_place(tr,obj,lambda r:np.array(r[goal][:2]),radius)
            o={'lift_m':float(lift),'max_xy_shift_m':float(np.linalg.norm(p[:,:2]-p[0,:2],axis=1).max()),'final_xy_goal_m':float(dxy[-1]),'min_xy_goal_m':float(dxy.min()),'final_z_m':float(p[-1,2]),'final_dz_goal_m':float(p[-1,2]-G[-1,2]),'min_tcp_dist_m':float(min(dL.min(),dR.min())),'final_tcp_object_dist_m':float(min(dL[-1],dR[-1])),'final_tcp_goal_dist_m':float(min(np.linalg.norm(L[-1]-G[-1]),np.linalg.norm(R[-1]-G[-1]))),'first_lift_sec':float(firstlift[0]/15) if firstlift.size else None,'first_near_goal_sec':float(np.flatnonzero(near)[0]/15) if near.any() else None,'ever_lift_3cm':bool(lift>=.03),'final_near_goal_proxy':bool(dxy[-1]<=radius),'ever_near_goal_proxy':bool(near.any()),'final_below_table_proxy':bool(p[-1,2]<.67),'course_stage':cls,'course_reason':why,'initial_position_m':p[0].tolist(),'final_position_m':p[-1].tolist(),'initial_xy_goal_m':float(dxy[0]),'tail10s_object_range_m':float(np.max(np.linalg.norm(p[-150:]-p[-150],axis=1))) if len(p)>=150 else None}
            side = 'left' if dL.min() <= dR.min() else 'right'
            tcp = L if side == 'left' else R
            above = (np.linalg.norm(tcp[:,:2]-G[:,:2],axis=1) <= .1) & (tcp[:,2] >= G[:,2]+.1)
            obj_updates=np.linalg.norm(np.diff(p,axis=0),axis=1) >= .002
            last_motion = int(np.flatnonzero(obj_updates)[-1]+1) if obj_updates.any() else 0
            o.update({'closest_tcp_side':side,'ever_tcp_above_goal_proxy':bool(above.any()),'first_tcp_above_goal_sec':float(np.flatnonzero(above)[0]/15) if above.any() else None,'last_object_step_over_2mm_sec':float(last_motion/15),'remaining_after_last_object_step_over_2mm_sec':float((len(p)-1-last_motion)/15)})
            row['objects'][obj]=o
        rows.append(row)

def distribution(rr,key):
    v=[r[key] for r in rr if r[key] is not None]
    return {k:float(vv) for k,vv in zip(['min','q25','median','q75','max'],np.percentile(v,[0,25,50,75,100]))} if v else None

summary={}
for task,(_,objects,_) in TASKS.items():
    tt=[r for r in rows if r['task']==task]
    summary[task]={}
    for label,chosen in [('success',[r for r in tt if r['success']]),('failure',[r for r in tt if not r['success']])]:
        summary[task][label]={'n':len(chosen),'objects':{}}
        for obj in objects:
            oo=[r['objects'][obj] for r in chosen]
            summary[task][label]['objects'][obj]={'course_stage_counts':dict(Counter(o['course_stage'] for o in oo)), **{key:sum(o[key] for o in oo) for key in ['ever_lift_3cm','final_near_goal_proxy','ever_near_goal_proxy','final_below_table_proxy']},'not_lifted_and_pushed_3cm':sum(not o['ever_lift_3cm'] and o['max_xy_shift_m']>=.03 for o in oo),'not_lifted_and_close_8cm':sum(not o['ever_lift_3cm'] and o['min_tcp_dist_m']<=.08 for o in oo),'not_lifted_but_tcp_above_goal_proxy':sum(not o['ever_lift_3cm'] and o['ever_tcp_above_goal_proxy'] for o in oo),'tail10s_object_range_below_1mm':sum(o['tail10s_object_range_m'] is not None and o['tail10s_object_range_m'] < .001 for o in oo), **{key:distribution(oo,key) for key in ['lift_m','max_xy_shift_m','final_xy_goal_m','min_tcp_dist_m','first_lift_sec','initial_xy_goal_m','final_tcp_object_dist_m','tail10s_object_range_m','remaining_after_last_object_step_over_2mm_sec']}}

t10fail=[r for r in rows if r['task']=='T10' and not r['success']]
matrix=Counter((r['objects']['alphabet_soup']['ever_lift_3cm'],r['objects']['tomato_sauce']['ever_lift_3cm']) for r in t10fail)
t10={'lift_matrix':[{'soup_lifted':a,'tomato_lifted':b,'count':n} for (a,b),n in matrix.items()], 'near_goal_matrix':[{'soup_near':a,'tomato_near':b,'count':n} for (a,b),n in Counter((r['objects']['alphabet_soup']['final_near_goal_proxy'],r['objects']['tomato_sauce']['final_near_goal_proxy']) for r in t10fail).items()]}

result={'source':str(ROOT),'method':'All 250 pick/place episodes; center-position traces at 15 Hz; lift>=0.03 m, goal proximity matches course diagnostic tool (not complete official predicates).','summary':summary,'T10_failure_joint_object_states':t10,'episodes':rows,'limitations':['Lift is max world z rise from initial object center; displacement and TCP proximity do not prove contact or successful grasp.','Object-center proxy distances are not complete success predicates. Actual force, orientation, full velocity, gripper distance to receptacle are not stored in trace.','Course T10 classifier returns first non-timeout object in fixed soup then tomato order, so report independent object states as well.','Success flag uses cached predicate latch, not 3.5 seconds of continuously satisfied raw predicate.','Camera mount / environment contacts were not saved; self-contact zero does not mean no object/fixture collisions.']}
result['lift_threshold_sensitivity']={task:{obj:{f'{cm}cm':sum(r['objects'][obj]['lift_m']<cm/100 for r in rows if r['task']==task and not r['success']) for cm in [2,3,4,5]} for obj in objects} for task,(_,objects,_) in TASKS.items()}
result['key_observations_ko']=[
    'T3 실패 38개 중 30개는 최대 상승량이 3cm 미만. 그중 29개는 대상 물체에 가장 가까이 접근한 TCP가 바구니 중심 XY 10cm 이내·바구니 중심보다 10cm 이상 높은 운반 위치를 통과했다. 파지 성공을 확인하지 못한 채 후속 궤적을 수행하는 양상과 일치한다.',
    'T3 실패 38개 전부 마지막 10초의 물체 위치 범위가 1mm 미만. 시간을 늘리는 것만으로는 실패한 파지의 복구가 보장되지 않는다.',
    'T10 실패 42개 중 34개는 적어도 한 물체가 3cm 이상 들리지 않았다. 29개는 끝에서 한 물체만 바구니 XY 10cm 이내였다. 두 물체 모두 근접한 실패는 없었다.',
    '3cm 임계값을 2~5cm로 바꾸어도 T3 비상승 실패는 30~31개, T10 soup는 24~25개, tomato는19개로 주요 경향이 유지된다.',
    '50-step action chunk, 성공 시연만의 데이터, 물체별 시각/파지 오차는 원인 후보다. 현재 기록만으로 각각의 인과 기여를 확정할 수 없다.'
]
(OUT/'pickplace_findings.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({'summary':summary,'T10':t10},ensure_ascii=False,indent=2))
