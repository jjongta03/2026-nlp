import unittest
from unittest.mock import patch
import numpy as np
from lane_planner import LanePlanner
from driving import CameraDriver

class MarkedOvertakeTests(unittest.TestCase):
    def test_future_yawed_body_prevents_tight_merge_after_only_centre_clearance(self):
        p=self.ready()
        self.run_scene(p,[self.car(y=25.,v=1.),self.car(x=-4.3,y=.05,v=1.,identity=2)],speed=8.)
        self.assertEqual(p.lane,1)
        self.assertEqual(p.info['reason'],'front_follow_merge_blocked')

    def test_rear_vehicle_fully_cleared_still_allows_overtake(self):
        p=self.ready()
        self.run_scene(p,[self.car(y=25.,v=1.),self.car(x=-4.3,y=-10.,v=1.,identity=2)],speed=8.)
        self.assertEqual(p.lane,-1)

    def test_source_clearance_accounts_for_yaw_before_accelerating(self):
        p=self.ready(-1);p.source_lane=1;p.start_offset=2.15;p.elapsed=1.5;p.duration=3.
        p.transition_active=True;p.active_id=1
        cap=self.run_scene(p,[self.car(x=2.15,y=8.,v=1.)],speed=8.,ego=0.)
        self.assertLess(cap*3.6,28.8)
        self.assertTrue(any(v['reason']=='lane_change_clearance' for v in p.info['speed_limits']))

    def test_finished_nominal_reference_does_not_prove_actual_body_clear(self):
        p=self.ready(-1);p.source_lane=1;p.start_offset=2.15;p.elapsed=4.;p.duration=3.
        p.transition_active=True;p.active_id=1
        self.run_scene(p,[self.car(y=10.,v=1.)],speed=8.)
        self.assertTrue(any(v['reason']=='front_braking' for v in p.info['speed_limits']))
        self.assertFalse(any(v['reason']=='lane_change_clearance' for v in p.info['speed_limits']))

    def signal_driver(self):
        d=CameraDriver(use_detector=False);d.road=np.array([0.,0.,-2.15])
        d.path_y=np.arange(3.,60.,.5);d.path_x=d.path_y*0-2.15;d.planner=self.ready()
        d.light_hits=3;return d

    def test_hidden_red_creeps_within_existing_stop_buffer(self):
        d=self.signal_driver();d.signal_red=True;d.light_distance=23.5;d.light_trigger_age=4.
        d.perceive=lambda _:(1.,False,False,None)
        with patch.object(d.planner,'update',return_value=100./3.6):
            command=d.control(np.zeros((180,320,3),np.uint8),0.,0.,dt=.02)
        self.assertTrue(d.diagnostics['red']);self.assertTrue(d.diagnostics['signal_visibility_creep'])
        self.assertGreater(command[1],0.);self.assertLessEqual(command[1],1.5)
        self.assertGreater(d.diagnostics['stop_line'],3.)

    def test_early_virtual_stop_initializes_occlusion_reobservation(self):
        d=self.signal_driver();d.signal_red=True;d.light_distance=25.5
        d.perceive=lambda _:(1.,False,False,None)
        with patch.object(d.planner,'update',return_value=100./3.6):
            for _ in range(60):command=d.control(np.zeros((180,320,3),np.uint8),0.,0.,dt=.06)
        self.assertTrue(d.diagnostics['red']);self.assertTrue(d.diagnostics['signal_visibility_creep'])
        self.assertGreater(command[1],0.);self.assertLessEqual(command[1],1.5)

    def test_red_approach_preserves_a_reobservation_buffer(self):
        d=self.signal_driver();d.light_distance=28.;d.perceive=lambda _:(1.,True,False,None)
        with patch.object(d.planner,'update',return_value=100./3.6):
            command=d.control(np.zeros((180,320,3),np.uint8),18.,0.,dt=.02)
        self.assertLess(command[1],15.);self.assertTrue(d.diagnostics['red'])

    def test_front_braking_keeps_localization_and_velocity_uncertainty_margin(self):
        cap=LanePlanner.following_cap(1.15,3.)
        self.assertGreater(cap,0.)
        self.assertLessEqual(cap*LanePlanner.REACTION+cap*cap/(2*LanePlanner.BRAKING),1.15-.5+1e-9)
        self.assertEqual(LanePlanner.following_cap(1.15,0.),0.)
        self.assertLess(LanePlanner.following_cap(1.3,3.),2.6)

    def test_short_marking_gap_keeps_known_other_lane_vehicle_out_of_front_lane(self):
        p=self.ready(-1);yy=np.arange(3.,50.,.5);xx=yy*0-2.15
        self.run_scene(p,[self.car(y=10.)],mark=(yy,xx),ego=-2.15)
        for _ in range(12):self.run_scene(p,[self.car(y=10.)],ego=-2.15)
        self.assertEqual(p.lane,-1)
        self.assertGreater(p.marked_tracks[1]['lateral'],1.8)

    def test_brief_opposite_lane_alias_does_not_flip_an_established_track(self):
        p=self.ready(-1);yy=np.arange(3.,50.,.5);xx=yy*0-2.15
        self.run_scene(p,[self.car(y=10.)],mark=(yy,xx),ego=-2.15)
        for _ in range(6):self.run_scene(p,[self.car(y=10.)],mark=(yy,-xx),ego=-2.15)
        self.assertEqual(p.lane,-1)
        self.assertGreater(p.marked_tracks[1]['lateral'],1.8)

    def test_gradual_observed_cut_in_updates_retained_lane_position(self):
        p=self.ready(-1);yy=np.arange(3.,50.,.5);xx=yy*0-2.15
        for i in range(12):self.run_scene(p,[self.car(x=-.1*i,y=10.)],mark=(yy,xx),ego=-2.15)
        self.assertLess(p.marked_tracks[1]['lateral'],1.2)

    def test_yawed_body_brakes_for_actual_corner_overlap(self):
        p=self.ready();o=self.car(x=.2*8-2.15-.65*np.sqrt(1.04),y=8.,v=0.)
        with patch.object(p,'track',return_value=[o]):
            cap=p.update([],4.,0.,.06,lambda y:.2*np.asarray(y)-2.15,
                lambda y:np.asarray(y)*0+np.arctan(.2),lambda y:np.asarray(y)*0,4.3,1.)
        self.assertLess(cap*3.6,100.)
        self.assertTrue(any(v['reason']=='front_braking' for v in p.info['speed_limits']))

    def test_curve_does_not_merge_beside_an_overlapping_body(self):
        p=self.ready();y=6.;front=self.car(x=.015*y*y,y=y,v=1.)
        side=self.car(x=-4.3,y=.05,v=1.,identity=2)
        center=lambda y:.015*np.asarray(y)**2-2.15
        heading=lambda y:np.arctan(.03*np.asarray(y))
        curve=lambda y:.03/(1+(.03*np.asarray(y))**2)**1.5
        with patch.object(p,'track',return_value=[front,side]):
            p.update([],8.,0.,.06,center,heading,curve,4.3,1.,visible_horizon=60.)
        self.assertEqual(p.lane,1)
        self.assertEqual(p.info['reason'],'front_follow_merge_blocked')

    def ready(self,lane=1):
        p=LanePlanner();p.initialized=True;p.lane=p.source_lane=lane
        p.target=p.offset=p.start_offset=lane*2.15;p.elapsed=p.lane_age=10.
        return p
    def car(self,x=0.,y=5.,v=1.,identity=1):
        return dict(id=identity,x=x,y=y,width=2.1,physical_width=2.1,length=5.,velocity=v,
            hits=10,missed=0.,kind='car',lateral_velocity=0.)
    def run_scene(self,p,objects,speed=3.,mark=None,ego=2.15):
        z=lambda y:np.asarray(y)*0
        with patch.object(p,'track',return_value=objects):
            return p.update([],speed,0.,.06,lambda y:z(y)-ego,z,z,4.3,1.,trusted_markings=mark,visible_horizon=90.)
    def test_actual_marking_rejects_vehicle_in_other_lane(self):
        p=self.ready(-1);yy=np.arange(3.,50.,.5);xx=yy*0-2.15
        self.run_scene(p,[self.car(y=10.)],mark=(yy,xx),ego=-2.15)
        self.assertEqual(p.lane,-1)
    def test_verified_front_uses_earlier_ttc_while_uncertain_front_does_not(self):
        yy=np.arange(3.,65.,.5);xx=yy*0-2.15
        early=self.ready();late=self.ready()
        self.run_scene(early,[self.car(y=45.,v=2.)],speed=10.,mark=(yy,xx))
        self.run_scene(late,[self.car(y=45.,v=2.)],speed=10.)
        self.assertEqual(early.lane,-1);self.assertEqual(late.lane,1)
    def test_close_moving_front_can_escape_from_rest(self):
        p=self.ready();cap=self.run_scene(p,[self.car(y=4.,v=1.)],speed=0.)
        self.assertEqual(p.lane,-1);self.assertTrue(p.escape_active)
        self.assertGreater(cap,0.);self.assertLessEqual(cap*3.6,10.)
    def test_stationary_front_does_not_trigger_creep_into_it(self):
        p=self.ready();cap=self.run_scene(p,[self.car(y=2.8,v=0.)],speed=0.)
        self.assertEqual(p.lane,1);self.assertEqual(cap,0.)
    def test_slow_straight_escape_keeps_target_until_body_clear(self):
        p=self.ready(-1);p.source_lane=1;p.start_offset=2.15;p.elapsed=6.5;p.duration=3.
        p.last_lane_change_age=3.6;p.transition_active=True;p.active_id=1
        for _ in range(18):self.run_scene(p,[self.car(y=4.,v=1.)],speed=1.)
        self.assertEqual(p.lane,-1);self.assertTrue(p.changing);self.assertTrue(p.escape_active)
    def test_close_escape_keeps_bounded_large_steering(self):
        d=CameraDriver(use_detector=False);d.road=np.array([0.,0.,-2.15]);d.path_y=np.arange(3.,60.,.5)
        d.path_x=d.path_y*0-2.15;d.planner=self.ready();d.perceive=lambda _:(1.,False,False,None)
        with patch.object(d.planner,'track',return_value=[self.car(y=4.5,v=1.)]):
            command=d.control(np.zeros((180,320,3),np.uint8),10.8,0.,dt=.06)
        self.assertTrue(d.planner.escape_active);self.assertLess(command[0],-20.)
        self.assertGreaterEqual(command[0],-30.);self.assertGreater(command[1],0.);self.assertLessEqual(command[1],10.)
