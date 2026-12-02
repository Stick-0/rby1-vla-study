import contextlib, importlib.util,io,json,sys,tempfile
from pathlib import Path
sys.path.insert(0,'/home/jm/robot_sim/vla')
import collect_recovery_oracles_resilient as m

def put(root,task,rows):
 p=root/task/'oracle_raw';p.mkdir(parents=True,exist_ok=True)
 (p/'oracle_attempts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))

def row(task,seed,saved):return {'task':task,'seed':seed,'saved':saved,'frames':0}
def validator(raw,task,n,hashes):
 assert sum(r['saved'] for r in m.read_journal(raw,task))==n
 return {'episodes':n,'frames':n*2,'recovery_events':0}
def state():return {'tasks':{t:{'status':'queued','saved':0} for t in m.TASKS}}

with tempfile.TemporaryDirectory(dir='/tmp',prefix='resilient-check-') as d,contextlib.redirect_stdout(io.StringIO()):
 root=Path(d)
 # First task fails pilot; every subsequent task is collected once per phase.
 data=root/'continue'; s=state(); initial=m.inventory(data,{},set()); calls=[]
 def run(task,phase,target,retry,info):
  calls.append((task,phase,retry));rows=m.read_journal(data/task/'oracle_raw',task)
  if task=='T1':put(data,task,[row(task,1000,False)]);return 1
  n=sum(r['saved'] for r in rows);rows += [row(task,1000+i,True) for i in range(n,target)];put(data,task,rows);return 0
 assert m.collect_sequence(s,data,[],initial,lambda:None,run,validator=validator)==1
 assert s['status']=='needs_diagnosis' and set(s['pending_tasks'])=={'T1'}
 assert sum(s['tasks'][t]['saved'] for t in m.TASKS)==450
 assert len([x for x in calls if x[0]=='T1'])==1 and calls[-1][:2]==('T10','collection')
 # Two previous failures, only T3 reviewed; T3's later new failure is not retried.
 data=root/'retry';put(data,'T3',[row('T3',1000,False)]);put(data,'T4',[row('T4',1000,False)])
 initial=m.inventory(data,{}, {'T3'});s=state();calls=[]
 def run(task,phase,target,retry,info):
  calls.append((task,phase,retry));rows=m.read_journal(data/task/'oracle_raw',task);n=sum(r['saved'] for r in rows)
  if task=='T3' and phase=='collection':rows.append(row(task,1000+n,False));put(data,task,rows);return 1
  rows += [row(task,1000+i,True) for i in range(n,target)];put(data,task,rows);return 0
 assert m.collect_sequence(s,data,[],initial,lambda:None,run,validator=validator)==1
 assert [x for x in calls if x[0]=='T3']==[('T3','pilot',True),('T3','collection',False)]
 assert not [x for x in calls if x[0]=='T4']
 assert set(s['pending_tasks'])=={'T3','T4'} and s['tasks']['T3']['failed_seed']==1001
 # Real valid complete task skips; invalid claimed-complete task is quarantined.
 data=root/'resume';put(data,'T1',[row('T1',1000+i,True) for i in range(50)]);put(data,'T2',[row('T2',1000+i,True) for i in range(50)])
 initial=m.inventory(data,{},set());s=state();calls=[]
 def fail_validation(raw,task,n,hashes):
  if task=='T2':raise ValueError('missing camera frame')
  return validator(raw,task,n,hashes)
 def run(task,phase,target,retry,info):
  calls.append(task);rows=m.read_journal(data/task/'oracle_raw',task);n=sum(r['saved'] for r in rows)
  # T10 deliberately exits0 one episode short: cannot mark complete.
  actual=49 if task=='T10' and target==50 else target
  rows += [row(task,1000+i,True) for i in range(n,actual)];put(data,task,rows);return 0
 assert m.collect_sequence(s,data,[],initial,lambda:None,run,validator=fail_validation)==1
 assert 'T1' not in calls and 'T2' not in calls
 assert s['tasks']['T1']['status']=='complete' and set(s['pending_tasks'])=={'T2','T10'}
 # Disk/global guard aborts before any child, rather than treating it as task-local.
 data=root/'disk';s=state();initial=m.inventory(data,{},set());calls=[]
 def guard():raise RuntimeError('Global disk guard')
 try:m.collect_sequence(s,data,[],initial,lambda:None,lambda *args:calls.append(args),validator=validator,global_guard=guard)
 except RuntimeError as e:assert str(e)=='Global disk guard'
 else:raise AssertionError('global failure swallowed')
 assert not calls
 # A failed seed cannot disappear from its own journal.
 put(root/'badseeds','T1',[row('T1',1000,False),row('T1',1001,True)])
 assert m.inventory(root/'badseeds',{},set())['T1']['error']
print('PASS: task failure continues other9 tasks; pilot/newfailure quarantine; explicit retry only reviewed seed; valid-only resume; short/corrupt output cannot complete; disk abort global; seed skipping rejected')
