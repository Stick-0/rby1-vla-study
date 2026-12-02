import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
p=Path(__file__).resolve().parents[1]/'lightwheel_rby1_transfer/vla_lab/scripts/oracle_recovery_pickplace.py'
s=importlib.util.spec_from_file_location('recovery',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Fake:
 def __init__(self,fail_first=True,limit=3):
  self.center=np.array([.50,.30,.76]);self.tcp_pos=np.array([.3,.3,1.]);self.held=False;self.closes=0;self.fail_first=fail_first;self.max_skill_attempts=limit;self.recovery_options={};self.events=[];self.moves=[];self.carried=[]
  self.desired={'left':(self.tcp_pos.copy(),np.eye(3))};self.joint_goal={'left':None};self.stage='';self.active={}
  initial=((np.zeros(3),np.array([1.,0,0,0])),None,None)
  self.env=SimpleNamespace(meta={'objects':[{'name':'bowl','aabb':[[.415,.215,.72],[.585,.385,.8]]}]},success=SimpleNamespace(initial_bodies={'bowl':[initial]}))
  self.env.object_center=lambda name:np.r_[self.center,self.center[2]+.04]
  self.env.success_key=lambda name:name
  self.env.object_pose=lambda key:(self.center.copy(),np.eye(3))
 def event(self,name,**kw):self.events.append((name,kw))
 def tcp(self,side):return self.tcp_pos.copy(),np.eye(3)
 def move(self,side,p,R=None,**kw):
  p=np.asarray(p);delta=p-self.tcp_pos
  if self.held:self.center+=delta
  self.tcp_pos=p.copy();self.desired[side]=(p.copy(),np.eye(3));self.moves.append((kw.get('stage'),p.copy()));yield
 def grip(self,side,close,*args,**kw):
  if close:
   self.closes+=1;self.held=not(self.fail_first and self.closes==1)
   if not self.held:self.center[0]+=.01
  else:self.held=False
  yield
 def home(self,side):yield
 def wait(self,seconds):yield

def place(o,side,obj,rest,R,**kw):
 assert o.held,'transport before verified grasp';o.carried.append(o.closes);o.center[:]=rest;o.held=False;yield
base=SimpleNamespace(ready_R=lambda o,s:np.eye(3),place_held=place)
with patch.object(m,'_base',return_value=base):
 o=Fake();goal=lambda:np.linalg.norm(o.center-np.array([.65,.3,.8]))<.001
 list(m.recover_rim_place(o,'left','bowl',lambda o:np.array([.65,.3,.8]),goal))
 assert o.closes==2 and o.carried==[2] and any(n=='lift_failed' for n,_ in o.events)
 pregrasps=[p for stage,p in o.moves if stage=='pregrasp'];assert pregrasps[1][0]>pregrasps[0][0], 'retry did not refresh displaced object position'
 skip=Fake();list(m.recover_rim_place(skip,'left','bowl',lambda o:np.zeros(3),lambda:True));assert not skip.moves and skip.closes==0
 exhausted=Fake(limit=1)
 try:list(m.recover_rim_place(exhausted,'left','bowl',lambda o:np.zeros(3),lambda:False))
 except m.RecoveryUnreachable:pass
 else:raise AssertionError('missing bounded exhaustion')
 assert exhausted.center[0]>.5 and not exhausted.carried,'failed physical prefix erased or carried'
 fallen=Fake();fallen.center[2]=.2
 try:list(m.recover_rim_place(fallen,'left','bowl',lambda o:np.zeros(3),lambda:False))
 except m.RecoveryUnreachable:pass
 else:raise AssertionError('fell off table not rejected')
 assert not fallen.moves
 # A transient official speed-predicate failure after placement must not cause
 # immediate regrasp of a geometrically complete bowl. The bounded settling wait
 # keeps the current pose and still requires repeated true official checks.
 settling=Fake(fail_first=False,limit=1); checks=[0]
 def transient_goal():
  if np.linalg.norm(settling.center-np.array([.65,.3,.8]))>=.001:return False
  checks[0]+=1
  return checks[0] not in (1,3)
 list(m.recover_rim_place(settling,'left','bowl',lambda o:np.array([.65,.3,.8]),transient_goal,goal_settle_seconds=4.))
 assert settling.closes==1 and settling.carried==[1]
 assert any(name=='goal_settle_wait' for name,_ in settling.events)
 assert any(name=='goal_verified' for name,_ in settling.events)
 persistent=Fake(fail_first=False,limit=2)
 try:list(m.recover_rim_place(persistent,'left','bowl',lambda o:np.array([.65,.3,.8]),lambda:False,goal_settle_seconds=.5))
 except m.RecoveryUnreachable:pass
 else:raise AssertionError('Persistent placement failure bypassed the bounded physical retry')
 assert persistent.closes==2 and persistent.carried==[1,2]
 assert sum(name=='goal_settle_timeout' for name,_ in persistent.events)==2
 # T2 re-entry should wait only when the *actual COM* geometry and gripper
 # distances already satisfy placement. A displaced bowl still enters recovery.
 t2=Fake(fail_first=False)
 t2.env.object_com=lambda name:t2.center.copy() if name=='bowl' else np.array([.5,.3,.735])
 t2_checks=[0]
 def settled_raw(o):
  t2_checks[0]+=1
  return t2_checks[0]>2
 with patch.object(m,'_raw_success',side_effect=settled_raw):
  list(m.plan_T2(t2))
 assert t2.closes==0 and not t2.moves and any(n=='goal_already_complete' for n,_ in t2.events)
 displaced=Fake(fail_first=False)
 displaced.env.object_com=lambda name:displaced.center.copy() if name=='bowl' else np.array([.75,.3,.735])
 called=[]
 def recovery_called(*args,**kwargs):
  called.append(kwargs);yield
 t2_base=SimpleNamespace(size_of=lambda o,name:np.array([.17,.17,.08]))
 with patch.object(m,'_base',return_value=t2_base),patch.object(m,'recover_rim_place',side_effect=recovery_called):
  list(m.plan_T2(displaced))
 assert len(called)==1 and called[0]['goal_settle_seconds']==4.
 assert not any(n=='goal_geometry_wait' for n,_ in displaced.events)
class DoorFake(Fake):
 def __init__(self):
  super().__init__(fail_first=False,limit=1)
  self.angle=.5
  self.desired['right']=(self.tcp_pos.copy(),np.eye(3));self.joint_goal['right']=None
  self._microwave_recovery_geometry={'hinge':np.array([.6,-.2,.8]),'u':np.array([0.,1.]),'normal':np.array([1.,0.]),'radius':.2,'z':1.}
 def move(self,side,p,R=None,**kw):
  if kw.get('stage')=='microwave:push':self.angle=1.45
  yield from super().move(side,p,R,**kw)
def rz(axis,angle):
 c,s=np.cos(angle),np.sin(angle)
 return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def forbid_original(*args):
 raise AssertionError('Re-entered original closed-door plan from a partially open door')
door_base=SimpleNamespace(door_angle=lambda o:o.angle,rot_about=rz,vertical=lambda *args:np.eye(3),plan_T5=forbid_original)
with patch.object(m,'_base',return_value=door_base),patch.object(m,'_raw_success',side_effect=lambda o:o.angle>.94):
 door=DoorFake();list(m.plan_T5(door))
 assert door.angle>.94 and any(name=='door_geometry_reused' for name,_ in door.events)
 assert any(stage=='microwave:push' for stage,_ in door.moves)

class BottleFake(Fake):
 def __init__(self,displace=False,unreachable=False):
  super().__init__(fail_first=False,limit=1)
  self.displace=displace;self.unreachable=unreachable;self.homes=0
  self.env.home_pose={'left':(self.tcp_pos.copy(),np.eye(3))}
  self.env.object_center=lambda obj:np.array([.65,.10,.82,.92]) if obj=='basket' else np.r_[self.center,self.center[2]+.10]
 def move(self,side,p,R=None,**kwargs):
  if kwargs.get('stage')=='pregrasp' and self.displace:self.center[0]+=.04
  target=np.asarray(p)+np.array([.08,0.,0.]) if kwargs.get('stage')=='pregrasp' and self.unreachable else p
  yield from super().move(side,target,R,**kwargs)
 def joint_home(self,side,**kwargs):
  self.homes+=1;self.tcp_pos=self.env.home_pose[side][0].copy();self.desired[side]=(self.tcp_pos.copy(),np.eye(3));yield

def consume_result(generator):
 while True:
  try:next(generator)
  except StopIteration as done:return done.value

clean=BottleFake();initial=clean.center.copy();grasp=initial+np.array([0.,0.,.07]);hi=initial+np.array([.04,.03,.10])
assert consume_result(m._t3_checked_approach(clean,'left','ketchup',grasp,np.eye(3),initial,hi,'')) is True
assert [stage for stage,_ in clean.moves]==['approach_up','approach_turn','approach','pregrasp']
assert clean.moves[0][1][2]>=hi[2]+.16 and clean.closes==0
shifted=BottleFake(displace=True)
assert consume_result(m._t3_checked_approach(shifted,'left','ketchup',grasp,np.eye(3),shifted.center.copy(),hi,'')) is False
assert any(name=='pregrasp_failed' for name,_ in shifted.events) and shifted.closes==0
stuck=BottleFake(unreachable=True)
bottle_base=SimpleNamespace(size_of=lambda *args:np.array([.1,.08,.2]),basket_drop=lambda *args,**kwargs:(_ for _ in ()).throw(AssertionError('carried after missed pregrasp')))
with patch.object(m,'_base',return_value=bottle_base),patch.object(m,'_object_placed',return_value=False),patch.object(m,'_top_orientation',return_value=np.eye(3)),patch.object(m,'_reachable',side_effect=lambda o,obj:(o.center.copy(),o.center-.1,o.center+.1,np.eye(3))):
 try:list(m.recover_top_basket(stuck,'left','ketchup'))
 except m.RecoveryUnreachable:pass
 else:raise AssertionError('Unreachable T3 pregrasp should exhaust without closing or carrying')
assert stuck.closes==0 and stuck.homes==1 and any(name=='pregrasp_failed' for name,_ in stuck.events)
retry_yaw=m._t3_retry_orientation(clean,'left',np.eye(3),clean.center,np.array([.65,.1,.82,.92]),2)
assert not np.allclose(retry_yaw,np.eye(3)) and np.allclose(retry_yaw.T@retry_yaw,np.eye(3))
assert np.allclose(m._t3_retry_orientation(clean,'left',np.eye(3),clean.center,np.array([.65,.1,.82,.92]),1),np.eye(3))
class CarryFake(BottleFake):
 def __init__(self,miss=False):
  super().__init__();self.held=True;self.miss=miss
 def carry_offset(self,side,obj):return self.center-self.tcp_pos
 def move(self,side,p,R=None,**kwargs):
  if self.miss and kwargs.get('stage')=='carry':p=np.asarray(p)+np.array([.1,0.,0.])
  yield from super().move(side,p,R,**kwargs)
with patch.object(m,'_base',return_value=bottle_base):
 missed_carry=CarryFake(miss=True)
 try:list(m._t3_checked_basket_drop(missed_carry,'left','ketchup',np.array([.65,.1,.82,.92]),np.eye(3),''))
 except m.RecoveryUnreachable:pass
 else:raise AssertionError('T3 missed carry target was lowered/released')
 assert missed_carry.held and not any(stage=='place' for stage,_ in missed_carry.moves)
 reached=CarryFake()
 list(m._t3_checked_basket_drop(reached,'left','ketchup',np.array([.65,.1,.82,.92]),np.eye(3),''))
 assert not reached.held and any(name=='carry_verified' for name,_ in reached.events)
 class DisturbedCarry(CarryFake):
  def __init__(self,drop=False):
   super().__init__();self.drop=drop;self.basket=np.array([.65,.1,.82,.92])
   self.env.object_center=lambda obj:self.basket.copy() if obj=='basket' else np.r_[self.center,self.center[2]+.10]
  def move(self,side,p,R=None,**kwargs):
   yield from super().move(side,p,R,**kwargs)
   if kwargs.get('stage')=='carry':
    if self.drop:self.center[2]=.72;self.held=False
    else:self.basket[0]+=.20
 for drop in (False,True):
  disturbed=DisturbedCarry(drop=drop)
  try:list(m._t3_checked_basket_drop(disturbed,'left','ketchup',np.array([.65,.1,.82,.92]),np.eye(3),''))
  except m.RecoveryUnreachable:pass
  else:raise AssertionError('Moving basket or dropped object accepted before lowering')
  assert not any(stage=='place' for stage,_ in disturbed.moves)
print('PASS failed grasp before carry; live pose reread; goal skip; bounded exhaustion preserving state; unreachable object; transient goal settling without regrasp; persistent placement failure still retries; T2 completed-entry wait and displaced-entry retry; T5 cached partial-door reentry; T3 clearance/reach guards, alternate yaw, live basket and held-object checks before lower/release')
