"""Lane decisions, camera-range reliability, and conditional corner speed."""
import math
import json
from pathlib import Path
import cv2
import unittest
from unittest.mock import patch
import numpy as np
from lane_planner import LanePlanner
from driving import CameraDriver


class CornerEarlyTests(unittest.TestCase):
    def planner(self, width=4.3):
        p=LanePlanner();p.initialized=True;p.lane=p.source_lane=1
        p.target=p.offset=p.start_offset=width/2
        p.elapsed=5.;p.duration=1.;p.lane_age=5.
        return p

    def car(self, x=0., y=55., velocity=3., identity=1, missed=0.):
        return dict(id=identity,x=x,y=y,width=2.1,physical_width=2.1,length=5.,
                    velocity=velocity,hits=10,missed=missed,lateral_velocity=0.,kind='car')

    def straight(self,p,objects,speed=18.,horizon=90.):
        zero=lambda y:np.asarray(y)*0
        with patch.object(p,'track',return_value=objects):
            return p.update([],speed,0.,.06,lambda y:zero(y)-2.15,zero,zero,4.3,1.,visible_horizon=horizon)

    def test_confirmed_front_starts_change_before_old_ttc_threshold(self):
        p=self.planner();self.straight(p,[self.car()])
        self.assertLessEqual(p.info['ttc_s'],4.4)
        self.assertGreater(p.info['ttc_s'],p.info['maneuver_time_s']+.2)
        self.assertEqual(p.lane,-1)

    def test_visible_75m_front_is_used_but_unobserved_road_is_not_invented(self):
        for horizon,expected in [(90.,-1),(25.,1)]:
            p=self.planner();self.straight(p,[self.car(y=75.)],speed=25.,horizon=horizon)
            self.assertEqual(p.lane,expected)

    def test_stale_front_does_not_start_a_new_lane_change(self):
        p=self.planner();self.straight(p,[self.car(y=20.,missed=.2)])
        self.assertEqual(p.lane,1);self.assertFalse(p.info['front_fresh'])

    def test_far_car_across_tight_bend_does_not_trigger_straight_lane_change(self):
        p=self.planner()
        with patch.object(p,'track',return_value=[self.car(y=75.)]):
            p.update([],25.,0.,.06,lambda y:.01*np.asarray(y)**2-2.15,
                lambda y:np.arctan(.02*np.asarray(y)),
                lambda y:.02/(1+(.02*np.asarray(y))**2)**1.5,
                4.3,1.,visible_horizon=90.)
        self.assertEqual(p.info['front_range_m'],60.)
        self.assertFalse(p.info['front_fresh'])
        self.assertEqual(p.lane,1)

    def test_blocked_merge_brakes_for_the_newly_visible_far_front(self):
        p=self.planner()
        cap=self.straight(p,[self.car(y=70.,velocity=0.),self.car(x=-4.3,y=3.,velocity=27.,identity=2)],speed=27.78)
        self.assertEqual(p.lane,1);self.assertLess(cap,27.78)
        self.assertTrue(any(x['track']==1 and x['reason']=='front_braking' for x in p.info['speed_limits']))

    def test_clear_inside_of_current_bend_is_not_abandoned_for_next_opposite_bend(self):
        p=self.planner(width=5.)
        grid=np.arange(0,90.1,.1)
        psi=.009*np.minimum(grid,25)-.04*np.maximum(0,grid-50)
        xx=np.r_[0,np.cumsum((np.tan(psi[1:])+np.tan(psi[:-1]))*.05)]
        center=lambda y:np.interp(y,grid,xx)-2.5
        heading=lambda y:.009*np.minimum(np.asarray(y),25)-.04*np.maximum(0,np.asarray(y)-50)
        curve=lambda y:np.where(np.asarray(y)<25,.009,np.where(np.asarray(y)>50,-.04,0))
        with patch.object(p,'track',return_value=[]):
            for _ in range(12):p.update([],10.,0.,.06,center,heading,curve,5.,1.,visible_horizon=89.5)
        self.assertGreater(p.info['time_gain_s'],p.MIN_TIME_GAIN)
        self.assertEqual(p.lane,1);self.assertTrue(p.info['inside_lane_lock'])
        self.assertEqual(p.info['reason'],'clear_inside_corner')

    def test_far_detector_range_requires_resolved_high_confidence_box(self):
        d=CameraDriver(use_detector=False);d.center=lambda y:np.asarray(y)*0
        rgb=np.zeros((180,320,3),np.uint8)
        def observations(distance,score):
            # Project a ground contact independently with the camera pinhole.
            focal=160/math.tan(math.radians(40));a=math.radians(8)
            v=90+focal*(1.5*math.cos(a)-distance*math.sin(a))/(distance*math.cos(a)+1.5*math.sin(a))
            d._detections=[dict(class_id=0,score=score,box=[157.,61.,163.,v+1.])]
            return d.learned_obstacles(rgb)
        far=observations(75.,.9)
        self.assertEqual(len(far),1);self.assertAlmostEqual(far[0]['y'],75.,places=5)
        self.assertEqual(observations(75.,.3),[])
        self.assertEqual(len(observations(45.,.3)),1)

    def corner_driver(self, error=0.):
        d=CameraDriver(use_detector=False);d.planner=self.planner()
        def observe(_):
            d.road=np.array([.01,0.,-2.15-error])
            d.path_y=np.arange(3.,90.,.5);d.path_x=np.polyval(d.road,d.path_y)
            d.half_width=4.3;d.obstacles=[]
            return 1.,False,False,None
        d.perceive=observe
        return d

    def test_corner_speed_budget_rises_only_with_chassis_margin(self):
        image=np.zeros((180,320,3),np.uint8)
        stable=self.corner_driver()
        for _ in range(30):stable.control(image,20.,0.,dt=.06)
        self.assertGreater(stable.corner_budget,3.55)
        self.assertTrue(stable.diagnostics['corner_speed_boost_ready'])
        unstable=self.corner_driver(error=.7);unstable.corner_budget=4.
        unstable.control(image,20.,0.,dt=.06)
        self.assertEqual(unstable.corner_budget,3.2)
        self.assertFalse(unstable.diagnostics['corner_speed_boost_ready'])
        json.dumps(unstable.diagnostics)
        json.dumps(stable.diagnostics)

    def test_night_grass_cannot_mask_the_whole_lower_image_as_a_car(self):
        p=Path(__file__).parent/'fixtures/night_grass_false_car.png'
        rgb=cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
        d=CameraDriver(use_detector=False)
        self.assertEqual(d.confirm_edge_vehicles(rgb,[dict(class_id=0,score=.99,box=[2,71,318,179])]),[])

    def test_wide_real_car_materials_survive_blue_and_warm_night_lighting(self):
        d=CameraDriver(use_detector=False)
        for colour in [(65,125,195),(205,210,220),(225,160,55),(60,155,185),(185,85,55)]:
            for gain in [0.,.3,.8]:
                material=np.array(colour,dtype=float);grey=material@np.array([.299,.587,.114])
                material=grey+.6*(material-grey)
                light=np.minimum(np.array([.11,.13,.20])+gain*np.array([1.30,1.12,.82]),1.35)
                rgb=np.zeros((180,320,3),np.uint8);rgb[70:]=np.clip(material*light,0,255).astype(np.uint8)
                detections=[dict(class_id=0,score=.99,box=[2,71,318,179])]
                self.assertEqual(d.confirm_edge_vehicles(rgb,detections),detections,(colour,gain))




    def test_near_sport_body_remains_visible_when_neural_detector_misses(self):
        class MissingDetector:
            def detect(self,rgb):return []
        image=cv2.imdecode(np.frombuffer((Path(__file__).parent/'fixtures/near_missed_sport.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
        d=CameraDriver(use_detector=False,detector_mode='confirmed');d.detector=MissingDetector()
        d.perceive(image)
        bikes=[o for o in d.obstacles if o['kind']=='bike' and o.get('colour_fallback')]
        self.assertEqual(len(bikes),1)
        self.assertLess(bikes[0]['y'],4.);self.assertTrue(bikes[0]['body_range'])

    def test_near_fitted_bike_is_checked_against_actual_swept_path(self):
        for x,should_brake in [(-2.2,True),(-4.3,False)]:
            p=self.planner();o=self.car(x=x,y=3.,velocity=1.)
            o.update(kind='bike',width=2.,physical_width=1.15,length=2.2,body_range=True)
            cap=self.straight(p,[o],speed=15.)
            if should_brake:self.assertLess(cap,15.)
            else:self.assertEqual(cap*3.6,100.)


    def test_clipped_bike_uncertainty_reaches_swept_path_but_separated_lane_stays_fast(self):
        for x,margin,brakes in [(-3.4,.65,True),(-3.4,.25,False),(-2.9,.25,False),(-4.3,.65,False)]:
            p=self.planner();o=self.car(x=x,y=3.,velocity=1.)
            o.update(kind='bike',width=1.1,physical_width=1.15,length=2.2,
                body_range=True,position_margin=margin)
            cap=self.straight(p,[o],speed=15.)
            if brakes:self.assertLess(cap,15.)
            else:self.assertEqual(cap*3.6,100.)
