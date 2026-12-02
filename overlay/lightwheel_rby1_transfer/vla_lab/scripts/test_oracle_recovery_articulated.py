import sys,types,importlib.util,json,ast
from pathlib import Path
import numpy as np
from unittest.mock import patch
root=Path('/home/jm/robot_sim/lightwheel_rby1_transfer')
sys.path[:0]=[str(root/'scripts'),str(root/'vla_lab/scripts')]
b=types.ModuleType('oracle');b.BAR_XSHIFT=-.008;b.T7_CLEAR=np.array([.3,.45,1.1]);b.UP=np.array([0.,0.,1.]);b.bar_grasp_frame=lambda *a:(np.array([1.,0.,0.]),np.eye(3));b.tilt_frame=lambda *a:(np.array([1.,0.,0.]),np.eye(3));b.ready_R=lambda *a:np.eye(3);b.vertical=lambda *a:np.eye(3);b.size_of=lambda *a:np.array([.144,.144,.066]);b.door_angle=lambda o,*a:o.env.knob;b.rot_about=lambda *a:np.eye(3);sys.modules['oracle']=b
import oracle_recovery_articulated as m
from oracle_recovery_pickplace import RecoveryUnreachable
class E:
 def __init__(self,q=0.,gain=1.,recoil=False):
  self.q=q;self.gain=gain;self.recoil=recoil;self.recoiled=False;self.knob=0.;self.grip_open={'left':True,'right':True};self.handle_reads=[]
  names=['StorageFurniture136_Drawer001_joint','StorageFurniture136_Drawer003_joint']
  data=types.SimpleNamespace(joint_names=names,joint_pos_limits=np.array([[[0.,.22962856],[0.,.22962856]]]))
  self.success=types.SimpleNamespace(arts={'cabinet':None},scene=types.SimpleNamespace(articulations={'cabinet':types.SimpleNamespace(data=data)}))
  self.home_pose={'left':(np.array([.3,.3,.95]),np.eye(3))};self.meta={'objects':[]}
 def fixture_joints(self,k):return {'StorageFurniture136_Drawer001_joint':self.q,'StorageFurniture136_Drawer003_joint':self.q}
 def handle_point(self,body):self.handle_reads.append(self.q);return np.array([.7-self.q,.0,1.])
 def knob_center(self):return np.array([.42,0.,.78])
 def reset(self,*a):raise AssertionError('reset forbidden')
 def set_world_pose(self,*a):raise AssertionError('teleport forbidden')
class O:
 def __init__(self,env):self.env=env;self.max_skill_attempts=2;self.events=[];self.moves=[];self.desired={'left':env.home_pose['left']};self.stage='';self.last_pull=False
 def tcp(self,s):return self.desired[s]
 def event(self,n,**kw):self.events.append((n,kw))
 def move(self,s,p,R=None,**kw):
  stage=kw.get('stage','');p=np.array(p);old=self.desired[s][0];self.moves.append(stage)
  if stage.endswith(':pull'):self.env.q=min(.22962856,self.env.q+max(0.,old[0]-p[0])*self.env.gain);self.last_pull=True
  if stage.endswith(':push_coarse'):self.env.q=.06 if self.env.gain else self.env.q
  if stage.endswith(':push_fine'):self.env.q=max(0.,self.env.q-.02*self.env.gain)
  if stage=='turn':self.env.knob+=.9*self.env.gain
  self.desired[s]=(p,np.eye(3) if R is None else R);yield
 def grip(self,s,close,*a,**kw):
  self.env.grip_open[s]=not close
  if not close and self.last_pull and self.env.recoil and not self.env.recoiled:self.env.q=max(0.,self.env.q-.08);self.env.recoiled=True
  self.last_pull=False;yield
 def wait(self,*a):yield
 def home(self,s,**kw):yield from self.move(s,self.env.home_pose[s][0],stage='home')
def run(g):
 count=0
 while True:
  try:next(g);count+=1;assert count<500
  except StopIteration as e:return e.value,count
checks=[]
o=O(E(recoil=True));ans,n=run(m.recover_drawer_open(o,target=.16));assert ans and o.env.q>=.16 and len([x for x in o.events if x[0]=='drawer_open_attempt'])==2 and max(o.env.handle_reads)>0;checks.append('failed release retained and live handle re-read on same-scene retry')
o=O(E(q=.10));ans,n=run(m.recover_drawer_open(o,target=.16));assert ans and .16<=o.env.q<.19;checks.append('remaining opening stroke avoids full initial stroke')
o=O(E(gain=0))
try:run(m.recover_drawer_open(o,target=.16));raise AssertionError('must stop on exhaustion')
except RecoveryUnreachable:assert len([x for x in o.events if x[0]=='drawer_open_attempt'])==2
checks.append('bounded stall raises without reset or skipped state')
o=O(E(q=.04));ans,n=run(m.recover_drawer_close(o));assert ans and o.env.q<=.0007 and not any(x.endswith('push_coarse') for x in o.moves);checks.append('partial closure skips coarse reopening stroke')
o=O(E(q=.0009));ans,n=run(m.recover_drawer_close(o));assert ans and n==0;checks.append('official closed criterion accepted even when optional margin is smaller')
o=O(E());run(m.plan_T6(o));assert .65<=o.env.knob<=2*np.pi-.65 and 'turn' in o.moves;checks.append('T6 verifies retained knob angle after release and retreat')
o=O(E());o.env.knob=.9;run(m.plan_T6(o));assert 'turn' not in o.moves;checks.append('T6 skips redundant rotation for an already-on knob')
def fail_open(*a,**kw):
 raise RecoveryUnreachable('blocked drawer')
 yield
with patch.object(m,'recover_drawer_open',fail_open),patch.object(m,'recover_rim_place',side_effect=AssertionError('must not pick bowl before drawer opens')):
 try:run(m.plan_T7(O(E())));raise AssertionError('expected opening failure')
 except RecoveryUnreachable:pass
checks.append('T7 bowl skill gated by verified drawer opening')
def ok_open(*a,**kw):yield

def fail_bowl(*a,**kw):
 raise RecoveryUnreachable('bowl not lifted')
 yield
with patch.object(m,'recover_drawer_open',ok_open),patch.object(m,'bowl_ready_for_drawer_close',lambda o:False),patch.object(m,'size_of',lambda *a:np.array([.144,.144,.066])),patch.object(m,'recover_rim_place',fail_bowl),patch.object(m,'recover_drawer_close',side_effect=AssertionError('must not close after failed pickup')):
 try:run(m.plan_T9(O(E(.1722))));raise AssertionError('expected bowl failure')
 except RecoveryUnreachable:pass
checks.append('T9 closing gated by verified bowl placement')
class BowlGeometry:
 def get_bbox_points(self,trans,rot):
  return np.asarray(trans)+np.array([[x,y,z] for x in [-.072,.072] for y in [-.072,.072] for z in [-.033,.033]])
o=O(E(.19533944));data=types.SimpleNamespace(body_com_pos_w=np.array([[[.49230943,.01195915,.77507734]]]),body_com_quat_w=np.array([[[1.,0.,0.,0.]]]),body_com_vel_w=np.zeros((1,1,6)))
o.env.success.geometry={'bowl':BowlGeometry()};o.env.success.env=object();o.env.success.scene.rigid_objects={'bowl':types.SimpleNamespace(data=data)};o.env.success_key=lambda name:name;o.env.to_robot=lambda p:np.asarray(p);o.env.link_box=lambda body:(np.array([.36015940,-.16146644,.72909631]),np.array([.66138831,.16212497,.83050539]))
with patch.object(m.predicates,'gripper_obj_far',lambda *a:np.array(True)):
 assert m.bowl_ready_for_drawer_close(o)
 before=data.body_com_pos_w.copy();data.body_com_pos_w[0,0,0]=.70
 assert not m.bowl_ready_for_drawer_close(o)
 data.body_com_pos_w[:]=before;data.body_com_pos_w[0,0,2]+=.08
 assert not m.bowl_ready_for_drawer_close(o)
 data.body_com_pos_w[:]=before;data.body_com_vel_w[0,0,0]=.1
 assert not m.bowl_ready_for_drawer_close(o)
 data.body_com_vel_w[:]=0
 checks.append('T9 physical open drawer accepts settled bowl and rejects outside, suspended, or moving bowl')
 with patch.object(m.predicates,'gripper_obj_far',lambda *a:np.array(False)):
  assert not m.bowl_ready_for_drawer_close(o)
 checks.append('T9 physical pre-close gate requires released grippers')
 def close_and_reach_official(current):
  assert m.bowl_ready_for_drawer_close(current)
  assert not current.final_official
  current.env.q=0.;current.final_official=True;yield
 o.final_official=False
 with patch.object(m,'bowl_placed_and_released',lambda current:current.final_official),patch.object(m,'recover_drawer_open',side_effect=AssertionError('already physically placed')),patch.object(m,'recover_rim_place',side_effect=AssertionError('must not re-grasp placed bowl')),patch.object(m,'recover_drawer_close',close_and_reach_official):
  run(m.plan_T9(o));assert o.final_official
 checks.append('T9 closes physically occupied open drawer while official containment is false, then requires official final containment')
source=(root/'vla_lab/scripts/oracle_recovery_articulated.py').read_text();tree=ast.parse(source);forbidden={'reset','reset_scene','set_world_pose','set_joint_positions','update','step'}
assert not [(x.func.attr) for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr in forbidden]
checks.append('no reset, teleport, physics-step, or success-update call sites')
print(json.dumps({'status':'PASS','checks':checks},indent=2))
