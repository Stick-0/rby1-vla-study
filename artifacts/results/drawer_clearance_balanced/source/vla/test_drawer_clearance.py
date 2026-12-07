"""CPU-only tests for whole-cabinet contact rejection; no simulator imports."""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lightwheel_rby1_transfer/vla_lab/scripts'))
import oracle_strategy_drawer_clearance as policy

DRAWER='/World/Scene/storage_furniture_right_group_1/StorageFurniture136_Drawer001'
ROOT=DRAWER.rsplit('/',1)[0]
BAR=DRAWER+'/Collisions/StorageFurniture136_Drawer001_Collider1_m'
WALL=DRAWER+'/Collisions/StorageFurniture136_Drawer001_Collider4_m'
ROBOT='/World/Robot/right_gripper/ee_finger_r2'


def stub():
    obj=object.__new__(policy.DrawerStrategyOracle)
    obj.__dict__.update(_clearance_pending=[],_unexpected=[],_clearance_frames=0,_allowed_frames=0,
        _clearance_contact_counts={},_clearance_subscription_error=None,_pending_contacts={},
        drawer_body=types.SimpleNamespace(prim_path=DRAWER),selected_finger='ee_finger_r2',
        handle_bar_path=BAR,phase='pull',failure_reason=None,
        _release_start_tcp=np.zeros(3),_maximum_release_impulse=0.,
        _oracle=types.SimpleNamespace(stage='drawer:single_finger_pull'),
        env=types.SimpleNamespace(tcp=lambda side:(np.zeros(3),np.eye(3))))
    return obj


def callback_for(obj):
    capture={}
    def subscribe(fn): capture['callback']=fn; return object()
    physx=types.ModuleType('omni.physx')
    physx.get_physx_simulation_interface=lambda:types.SimpleNamespace(subscribe_contact_report_events=subscribe)
    pxr=types.ModuleType('pxr')
    pxr.PhysicsSchemaTools=types.SimpleNamespace(intToSdfPath=lambda x:x)
    with mock.patch.dict(sys.modules,{'omni.physx':physx,'pxr':pxr}): obj._subscribe_contacts()
    return capture['callback']


def emit(callback,robot=ROBOT,actor=DRAWER,collider=BAR,impulse=1.,reverse=False,position=(1.,2.,3.)):
    actors=[robot,actor]; colliders=[robot+'/collisions/finger_mesh',collider]
    if reverse:actors.reverse();colliders.reverse()
    h=types.SimpleNamespace(actor0=actors[0],actor1=actors[1],collider0=colliders[0],collider1=colliders[1],contact_data_offset=0,num_contact_data=1)
    callback([h],[types.SimpleNamespace(impulse=np.array([impulse,0.,0.]),position=np.asarray(position))])


def observe(obj,measurement=None):
    with mock.patch.object(policy.PreviousOracle,'observe',return_value=measurement or {}): return obj.observe()


def report(obj):
    with mock.patch.object(policy.PreviousOracle,'strategy_report',return_value={'passed':True}):return obj.strategy_report()


class ContactClassificationTests(unittest.TestCase):
    def test_only_precise_hook_identity_and_phase_allowed(self):
        phases=['initial','park_other_arm','open','approach','insert','insert_settle','pull','pull_settle',
                'hook_unload','hook_release','withdraw','retreat_hook_arm','bowl','finished','rejected','unknown']
        for phase in phases:
            for link in ['ee_finger_r2','ee_finger_r1','ee_finger_l1','ee_right','ee_left','right_arm_4']:
                for actor in [DRAWER,ROOT+'/StorageFurniture136_Drawer002',ROOT+'/StorageFurniture136']:
                    for shape in [BAR,WALL,'',BAR+'_not_the_same_shape']:
                        with self.subTest(phase=phase,link=link,actor=actor,shape=shape):
                            expected=phase in ('pull','pull_settle','hook_release') and link=='ee_finger_r2' and actor==DRAWER and shape==BAR
                            self.assertEqual(policy.contact_allowed(link,actor,shape,phase,'ee_finger_r2',DRAWER,BAR),expected)

    def test_callback_accepts_both_actor_orders(self):
        for reverse in [False,True]:
            obj=stub();emit(callback_for(obj),reverse=reverse);measured=observe(obj)
            self.assertEqual(measured['unexpected_cabinet_contacts'],[])
            self.assertEqual(obj._allowed_frames,1)
            self.assertEqual(obj._pending_contacts,{'ee_finger_r2':1.})
            self.assertEqual(measured['cabinet_contacts'][0]['points_world'],[[1.,2.,3.]])

    def test_same_finger_on_wrong_collider_rejected(self):
        obj=stub();emit(callback_for(obj),collider=WALL);observe(obj)
        self.assertIn('Unexpected robot/cabinet contact',obj.failure_reason)
        obj.phase='finished';self.assertFalse(report(obj)['passed'])

    def test_fixed_cabinet_and_other_drawer_are_monitored(self):
        for actor in [ROOT+'/StorageFurniture136',ROOT+'/StorageFurniture136_Drawer002']:
            obj=stub();emit(callback_for(obj),actor=actor,collider=actor+'/wall');observe(obj)
            self.assertIsNotNone(obj.failure_reason)
            self.assertEqual(obj._pending_contacts,{})

    def test_initial_approach_and_post_pull_contacts_cannot_escape_gate(self):
        for phase,stage in [('approach','drawer:high_front_staging'),('withdraw','drawer:vertical_clearance_withdraw'),
                            ('retreat_hook_arm','drawer:right_arm_clear_retreat'),('bowl','bowl:place')]:
            obj=stub();obj.phase=phase;obj._oracle.stage=stage
            emit(callback_for(obj));observe(obj)
            self.assertIsNotNone(obj.failure_reason,(phase,stage))
            obj.phase='finished';self.assertFalse(report(obj)['passed'])

    def test_mixed_intended_and_palm_contact_rejects(self):
        obj=stub();cb=callback_for(obj);emit(cb)
        emit(cb,robot='/World/Robot/left_gripper/ee_left',collider=WALL)
        measured=observe(obj)
        self.assertEqual(len(measured['cabinet_contacts']),2)
        self.assertEqual(len(measured['unexpected_cabinet_contacts']),1)
        self.assertEqual(obj._allowed_frames,1)
        self.assertIsNotNone(obj.failure_reason)

    def test_zero_impulse_and_other_fixture_do_not_count_as_cabinet_hit(self):
        obj=stub();cb=callback_for(obj);emit(cb,impulse=0)
        emit(cb,actor='/World/Scene/microwave',collider='/World/Scene/microwave/wall')
        self.assertEqual(observe(obj)['cabinet_contacts'],[])
        self.assertIsNone(obj.failure_reason)

    def test_callback_decode_error_rejects_instead_of_silent_pass(self):
        obj=stub();cb=callback_for(obj);cb([types.SimpleNamespace(actor0=ROBOT)],[])
        observe(obj);self.assertIn('Contact instrumentation failed',obj.failure_reason)
        obj.phase='finished';self.assertFalse(report(obj)['passed'])

    def test_nonfinite_contact_data_rejects(self):
        for impulse,position in [(np.nan,(1.,2.,3.)),(np.inf,(1.,2.,3.)),(1.,(np.nan,2.,3.))]:
            obj=stub();emit(callback_for(obj),impulse=impulse,position=position);observe(obj)
            self.assertIsNotNone(obj._clearance_subscription_error)
            self.assertIn('Contact instrumentation failed',obj.failure_reason)

    def test_hook_release_is_only_allowed_within_measured_corridor(self):
        valid=dict(tcp=[0.,0.,.01],fingers_open=True,finger_axis_degrees=8.)
        cases=[({},.10,True),({'tcp':[.0031,0.,.01]},.10,False),
               ({'tcp':[0.,0.,.0201]},.10,False),({'tcp':[0.,0.,-.0011]},.10,False),
               ({'fingers_open':False},.10,False),({'finger_axis_degrees':10.01},.10,False),
               ({},policy.HOOK_RELEASE_MAX_IMPULSE_NS+.001,False)]
        for changes,impulse,expected in cases:
            with self.subTest(changes=changes,impulse=impulse):
                obj=stub();obj.phase='hook_release'
                emit(callback_for(obj),impulse=impulse)
                measured=observe(obj,{**valid,**changes})
                self.assertEqual(not measured['unexpected_cabinet_contacts'],expected)
                self.assertEqual(obj.failure_reason is None,expected)

    def test_hook_release_missing_measured_start_fails_closed(self):
        obj=stub();obj.phase='hook_release';obj._release_start_tcp=None
        emit(callback_for(obj),impulse=.05)
        observe(obj,dict(tcp=[0.,0.,.01],fingers_open=True,finger_axis_degrees=8.))
        self.assertIsNotNone(obj.failure_reason)

    def test_later_clean_frames_cannot_clear_prior_collision(self):
        obj=stub();cb=callback_for(obj);emit(cb,collider=WALL);observe(obj)
        observe(obj);obj.phase='finished'
        self.assertEqual(report(obj)['clearance']['unexpected_contact_frames'],1)
        self.assertFalse(report(obj)['passed'])

    def test_method_not_accepted_until_finished_and_observed(self):
        obj=stub();obj.phase='finished';self.assertFalse(report(obj)['passed'])
        observe(obj);obj.phase='withdraw';self.assertFalse(report(obj)['passed'])
        obj.phase='finished';self.assertTrue(report(obj)['passed'])


if __name__=='__main__': unittest.main(verbosity=2)
