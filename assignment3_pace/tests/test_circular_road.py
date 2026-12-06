import unittest
from unittest.mock import patch
import numpy as np
from road_markings import centre_paint,near_circle,circle_profile
from driving import CameraDriver
from lane_planner import LanePlanner


class CircularRoadTests(unittest.TestCase):
    def arc(self,radius=10.,sign=1.):
        circle=np.array([-sign*(radius-2.15),-1.2,radius,sign])
        yy=np.arange(3.5,min(11.5,radius-1.7),.2)
        xx=circle[0]+sign*np.sqrt(radius**2-(yy-circle[1])**2)
        return circle,yy,xx

    def test_near_left_and_right_arcs_recover_metric_radius(self):
        for sign in (-1.,1.):
            truth,yy,xx=self.arc(sign=sign);observed=near_circle(yy,xx)
            self.assertIsNotNone(observed)
            self.assertTrue(np.allclose(observed,truth,atol=.001))

    def test_far_only_arc_does_not_define_local_pose(self):
        yy=np.arange(20.,35.,.5);xx=30-np.sqrt(50**2-(yy-10)**2)
        self.assertIsNone(near_circle(yy,xx))

    def test_straight_paint_does_not_hallucinate_a_hairpin(self):
        yy=np.arange(3.5,12.,.5)
        self.assertIsNone(near_circle(yy,2.+.1*yy))

    def test_prior_inconsistent_parallel_arc_is_rejected(self):
        _,yy,xx=self.arc()
        self.assertIsNone(near_circle(yy,xx,np.array([0.,0.,-3.])) )

    def test_circle_profile_stops_before_camera_depth_turnback(self):
        circle,_,_=self.arc();coef,yy,xx=circle_profile(circle)
        self.assertLessEqual(yy[-1],circle[1]+circle[2]-.39)
        self.assertTrue(np.allclose(np.hypot(xx-circle[0],yy-circle[1]),circle[2]))
        self.assertLess(abs(np.polyval(coef,-1.2)-2.15),.01)

    def test_two_visible_legs_use_the_existing_approach_branch(self):
        xx=np.arange(-10.,10.,.12);yy=np.arange(3.,20.,.5)
        free=np.ones((len(yy),len(xx)),np.uint8);paint=np.zeros_like(free,dtype=bool)
        for x in (-2.,2.):
            j=int(np.argmin(abs(xx-x)));paint[:,j:j+2]=True
        ambiguous,_=centre_paint(paint,free,xx,yy)
        selected,_=centre_paint(paint,free,xx,yy,expected=yy*0-2.)
        self.assertIsNone(ambiguous);self.assertIsNotNone(selected)
        self.assertTrue((selected[1]<-1.7).all())

    def test_inner_target_stays_in_lane_with_feasible_radius(self):
        p=LanePlanner();p.initialized=True;p.lane=p.source_lane=-1
        p.target=p.offset=p.start_offset=-2.13;p.elapsed=p.lane_age=10.
        radius=9.64;z=lambda y:np.asarray(y)*0
        with patch.object(p,'track',return_value=[]):
            p.update([],4.,-29.,.06,lambda y:z(y)+2.13,z,lambda y:z(y)-1/radius,
                4.26,1.,ego_pose=(-2.13,0.))
        self.assertEqual(p.lane,-1)
        self.assertAlmostEqual(p.target,-1.59,places=2)
        self.assertGreater(abs(p.target),p.EGO_HALF_WIDTH+.15)

    def test_steady_corner_reference_follows_the_lane_circle(self):
        d=CameraDriver(use_detector=False);circle,_,_=self.arc()
        d.circle_pose=circle;d.circle_travel=0.;d.circle_active=True
        d.road,d.path_y,d.path_x=circle_profile(circle)
        p=LanePlanner();p.initialized=True;p.lane=p.source_lane=-1
        p.target=p.offset=p.start_offset=-2.15;p.elapsed=p.lane_age=10.;p.changing=False
        d.planner=p;d.perceive=lambda _:(1.,False,False,None)
        with patch.object(p,'update',return_value=100./3.6):
            command=d.control(np.zeros((180,320,3),np.uint8),0.,0.,dt=.02)
        x,y=d.diagnostics['target_point_camera_metres']
        self.assertLess(abs(np.hypot(x-circle[0],y-circle[1])-(circle[2]-2.15)),.15)
        self.assertTrue(d.diagnostics['curved_transfer'])
        self.assertLessEqual(abs(command[0]),30.)

