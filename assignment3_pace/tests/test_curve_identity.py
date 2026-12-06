import unittest
from unittest.mock import patch
import numpy as np
from road_pose import anchored_curve,curve_lateral,offset_target
from driving import CameraDriver
from lane_planner import LanePlanner


class CurveIdentityTests(unittest.TestCase):
    def planner(self,lane=1):
        p=LanePlanner();p.initialized=True;p.lane=p.source_lane=lane
        p.target=p.offset=p.start_offset=lane*2.15;p.elapsed=p.lane_age=10.
        return p

    def test_hidden_near_road_does_not_clamp_to_first_visible_row(self):
        d=CameraDriver(use_detector=False);d.road=np.array([.04,.2,2.])
        d.path_y=np.array([7.,8.,9.]);d.path_x=np.polyval(d.road,d.path_y)
        np.testing.assert_allclose(d.center([0.,3.,7.]),np.polyval(d.road,[0.,3.,7.]))

    def test_pose_anchor_preserves_a_consistent_curve(self):
        y=np.arange(3.,12.1,.5);prior=np.array([.015,-.1,2.15])
        curve,bad,shift=anchored_curve(y,np.polyval(prior,y),prior,4.3)
        np.testing.assert_allclose(curve,prior,atol=1e-8);self.assertFalse(bad)

    def test_lane_marker_alias_cannot_shift_ego_by_one_lane(self):
        y=np.arange(3.,12.1,.5);prior=np.array([.015,-.1,2.15])
        x=np.polyval(prior,y)+4.3*np.hypot(1,2*prior[0]*y+prior[1])
        curve,bad,shift=anchored_curve(y,x,prior,4.3)
        self.assertAlmostEqual(shift,4.3)
        self.assertLess(abs(curve[2]-prior[2]),.05)

    def test_partial_curve_extrapolation_cannot_reverse_ego_lane(self):
        y=np.arange(3.,12.1,.5);prior=np.array([-.03,-.1,2.15])
        observed=np.polyval([-.017,.45,-2.7],y)
        curve,_,_=anchored_curve(y,observed,prior,4.3)
        self.assertGreater(curve[2],1.5)

    def test_steady_lane_does_not_recover_to_an_uncommanded_opposite_lane(self):
        p=self.planner();zero=lambda y:np.asarray(y)*0
        with patch.object(p,'track',return_value=[]):
            for _ in range(20):p.update([],4.,0.,.06,lambda y:zero(y)+3.7,zero,zero,4.3,1.)
        self.assertEqual(p.lane,1)
        self.assertEqual(p.info['recovery_evidence_s'],0.)

    def scene(self,p,object_x,object_y,steer):
        car=dict(id=1,x=object_x,y=object_y,width=2.1,physical_width=2.1,length=5.,
            velocity=1.,hits=10,missed=0.,lateral_velocity=0.,kind='car')
        with patch.object(p,'track',return_value=[car]):
            return p.update([],10.,steer,.06,lambda y:-.04*np.asarray(y)**2+.15*np.asarray(y)+2.4,
                lambda y:np.arctan(-.08*np.asarray(y)+.15),
                lambda y:-.08/(1+(-.08*np.asarray(y)+.15)**2)**1.5,4.3,1.,visible_horizon=90.)

    def test_100_second_style_adjacent_car_is_not_an_inside_corner_overtake(self):
        p=self.planner(-1);self.scene(p,-8.4,14.3,-3.)
        self.assertEqual(p.lane,-1)
        self.assertFalse(p.info['actual_corridor_front'])
        self.assertTrue(p.info['inside_lane_lock'])

    def test_actual_near_front_on_the_turn_remains_protected(self):
        import math
        p=self.planner(-1);parameter=8.;offset=-2.15
        slope=-.08*parameter+.15;n=1/math.hypot(1.,slope)
        x=-.04*parameter**2+.15*parameter+2.4+offset*n
        y=parameter-offset*slope*n
        steer=math.atan(3.24*2*x/(y+1.2)**2)/.4*30
        cap=self.scene(p,x,y,steer)
        self.assertTrue(p.info['actual_corridor_front'])
        self.assertTrue(p.lane==1 or cap<10.)

    def test_inner_and_outer_car_use_curve_normal_not_same_camera_depth(self):
        radius=20.;y=np.arange(-3.,19.6,.025);x=radius-np.sqrt(radius**2-y*y)
        theta=.8;points=[[radius-(radius-off)*np.cos(theta),(radius-off)*np.sin(theta)] for off in [-2.15,2.15]]
        np.testing.assert_allclose(curve_lateral(y,x,points),[-2.15,2.15],atol=.003)

    def test_curved_lane_target_stays_on_inner_and_outer_physical_radius(self):
        radius=20.;y=np.arange(-3.,18.,.01);x=radius-np.sqrt(radius**2-y*y)
        for offset in [-2.15,2.15]:
            tx,ty,_,_=offset_target(y,x,np.full(y.shape,offset),7.)
            self.assertLess(abs(np.hypot(tx-radius,ty)-(radius-offset)),.003)

    def test_arc_target_cannot_extrapolate_past_visible_lane(self):
        y=np.arange(-3.,8.1,.1);x=np.zeros_like(y)
        tx,ty,_,_=offset_target(y,x,np.full(y.shape,2.15),100.)
        self.assertAlmostEqual(tx,2.15);self.assertLessEqual(ty,8.1)
