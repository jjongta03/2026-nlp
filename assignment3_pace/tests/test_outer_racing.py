"""Early full-speed passing and traffic-aware outside-corner selection."""
import unittest
import math
from unittest.mock import patch
import numpy as np
from lane_planner import LanePlanner
from driving import CameraDriver


class OuterRacingTests(unittest.TestCase):
    def settled(self,lane=1):
        p=LanePlanner(race_mode=True);p.initialized=True;p.lane=p.source_lane=lane
        p.start_offset=p.offset=p.target=lane*2.15;p.elapsed=p.lane_age=10.
        return p

    def car(self,x=0.,y=20.,identity=1):
        return dict(id=identity,x=x,y=y,width=2.1,physical_width=2.1,length=5.,
                    velocity=2.,hits=10,missed=0.,kind='car',lateral_velocity=0.)

    def corner(self,p,cars=(),speed=10.,visibility=None,k=None):
        ego=p.ego_lateral if p.changing else p.lane*2.15
        if k is None:
            bend=lambda y:np.clip(np.asarray(y)-55.,0.,19.8)
            center=lambda y:20.-np.sqrt(400.-bend(y)**2)-ego
            heading=lambda y:np.arcsin(bend(y)/20.)
            curve=lambda y:np.where(np.asarray(y)>55.,.05,0.)
        else:
            center=lambda y:.5*k*np.asarray(y)**2-ego
            heading=lambda y:np.arctan(k*np.asarray(y))
            curve=lambda y:k/(1+(k*np.asarray(y))**2)**1.5
        with patch.object(p,'track',return_value=list(cars)):
            return p.update([],speed,0.,.06,center,heading,curve,4.3,1.,visibility,
                            visible_horizon=90.)

    def test_clear_outer_lane_is_chosen_before_corner(self):
        p=self.settled(1)
        for _ in range(9):
            self.corner(p)
            if p.lane==-1:break
        self.assertEqual(p.lane,-1)
        self.assertEqual(p.info['reason'],'outer_corner_clear')

    def test_occupied_outer_lane_keeps_clear_inside_without_side_braking(self):
        p=self.settled(1)
        for _ in range(9):cap=self.corner(p,[self.car(x=-4.3)])
        self.assertEqual(p.lane,1)
        self.assertEqual(cap*3.6,100.)
        self.assertFalse(p.info['outer_corner_clear'])

    def test_outside_blocked_lead_changes_into_clear_inside(self):
        p=self.settled(-1)
        for _ in range(9):
            self.corner(p,[self.car()])
            if p.lane==1:break
        self.assertEqual(p.lane,1)

    def test_merge_to_outside_restarts_when_it_clears_during_turn(self):
        p=self.settled(1)
        for _ in range(9):self.corner(p,[self.car(x=.5*.03*20.**2-4.3)],k=.03)
        self.assertEqual(p.lane,1)
        for _ in range(4):
            self.corner(p,k=.03)
            if p.lane==-1:break
        self.assertEqual(p.lane,-1)
        self.assertTrue(p.changing)

    def test_unseen_outside_cannot_be_assumed_empty(self):
        p=self.settled(1)
        for _ in range(9):self.corner(p,visibility={-1:0.,1:1.})
        self.assertEqual(p.lane,1)

    def test_long_body_beside_car_prevents_outside_merge(self):
        p=self.settled(1);side=self.car(x=-4.3,y=-4.)
        side['length']=12.
        for _ in range(9):self.corner(p,[side])
        self.assertEqual(p.lane,1)

    def test_far_front_starts_passing_without_reducing_max_command(self):
        p=self.settled();z=lambda y:np.asarray(y)*0
        with patch.object(p,'track',return_value=[self.car(y=100.)]):
            cap=p.update([],100/3.6,0.,.04,lambda y:z(y)-2.15,z,z,
                         4.3,1.,visible_horizon=110.)
        self.assertEqual(p.lane,-1)
        self.assertEqual(cap*3.6,100.)

    def test_default_driver_enables_outside_strategy(self):
        self.assertTrue(CameraDriver(use_detector=False).planner.race_mode)

    def test_resolved_far_camera_box_extends_to_100_metres(self):
        d=CameraDriver(use_detector=False);d.center=lambda y:np.asarray(y)*0
        focal=160/math.tan(math.radians(40));angle=math.radians(8)
        def observe(distance,score):
            v=90+focal*(1.5*math.cos(angle)-distance*math.sin(angle))/(distance*math.cos(angle)+1.5*math.sin(angle))
            d._detections=[dict(class_id=0,score=score,box=[157.,60.,163.,v+1.])]
            return d.learned_obstacles(np.zeros((180,320,3),np.uint8))
        self.assertAlmostEqual(observe(100.,.9)[0]['y'],100.,places=5)
        self.assertEqual(observe(100.,.3),[])
        self.assertEqual(observe(115.,.9),[])

    def test_gentle_clear_outer_corner_does_not_force_80_kmh_to_old_corner_cap(self):
        d=CameraDriver(use_detector=False);d.planner=self.settled(-1);d.corner_budget=8.
        def observe(_):
            d.road=np.array([.005,0.,2.15])
            d.path_y=np.arange(3.,90.,.5);d.path_x=np.polyval(d.road,d.path_y)
            d.half_width=4.3;d.obstacles=[]
            return 1.,False,False,None
        d.perceive=observe
        command=d.control(np.full((180,320,3),100,np.uint8),80.,0.,dt=.04)
        self.assertGreaterEqual(command[1],80.)
        self.assertLessEqual(command[1],100.)
