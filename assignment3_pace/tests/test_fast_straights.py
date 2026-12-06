"""Fast-copy guarantees: earlier straight passing, unchanged tight curves."""
import math
import unittest
from unittest.mock import patch
import numpy as np
from lane_planner import LanePlanner


class FastStraightTests(unittest.TestCase):
    def scene(self, speed=18., y=55., curve=0., side=None):
        p=LanePlanner();p.initialized=True;p.lane=p.source_lane=1
        p.target=p.offset=p.start_offset=2.15;p.elapsed=p.lane_age=10.
        lead=dict(id=1,x=.5*curve*y*y,y=y,width=2.1,physical_width=2.1,
                  length=5.,velocity=3.,hits=10,missed=0.,kind='car')
        objects=[lead]+([] if side is None else [side])
        with patch.object(p,'track',return_value=objects):
            cap=p.update([],speed,0.,.04,lambda z:.5*curve*np.asarray(z)**2-2.15,
                lambda z:np.arctan(curve*np.asarray(z)),
                lambda z:curve/(1+(curve*np.asarray(z))**2)**1.5,
                4.3,1.,visible_horizon=90.)
        return p,cap

    def test_straight_merge_is_shorter_without_braking_at_clear_gap(self):
        p,cap=self.scene()
        self.assertEqual(p.lane,-1)
        self.assertLess(p.duration,1.9)
        self.assertGreaterEqual(cap,18.)
        self.assertLessEqual(5.774*abs(p.target-p.start_offset)/p.duration**2,7.5+1e-8)

    def test_turn_keeps_original_duration_and_acceleration(self):
        p,_=self.scene(curve=.04,y=15.)
        self.assertFalse(p.straight_overtake)
        self.assertAlmostEqual(p.duration_for(4.3),math.sqrt(5.774*4.3/2.8))

    def test_low_speed_escape_keeps_existing_steering_reference(self):
        p=LanePlanner();p.straight_overtake=True;p.speed=3.
        self.assertAlmostEqual(p.duration_for(4.3),math.sqrt(5.774*4.3/2.8))

    def test_adjacent_body_still_blocks_merge_without_adding_side_brake(self):
        side=dict(id=2,x=-4.3,y=-1.,width=2.1,physical_width=2.1,
                  length=5.,velocity=3.,hits=10,missed=0.,kind='car')
        p,_=self.scene(y=22.,side=side)
        self.assertEqual(p.lane,1)
        self.assertTrue(all(q['track']!=2 for q in p.info['speed_limits']))

    def test_daylight_merge_does_not_chase_a_bike_crossing_the_shared_line(self):
        p=LanePlanner();p.predict_merging_front=True
        p.initialized=True;p.lane=p.source_lane=-1
        p.target=p.offset=p.start_offset=-2.15;p.elapsed=p.lane_age=10.
        lead=dict(id=1,x=1.6,y=12.,width=.9,physical_width=.9,length=2.2,
                  velocity=2.,hits=10,missed=0.,kind='bike',
                  lateral_velocity=1.4,lateral_hits=8)
        zero=lambda y:np.asarray(y)*0
        with patch.object(p,'track',return_value=[lead]):
            p.update([],8.,0.,.04,lambda y:zero(y)+2.15,zero,zero,
                     4.3,1.,visible_horizon=90.)
        self.assertEqual(p.lane,-1)
        self.assertEqual(p.info['reason'],'front_follow_merge_blocked')

    def test_illumination_comes_from_rgb_and_stays_stable(self):
        from driving import CameraDriver
        for brightness,expected in [(5,False),(90,True)]:
            d=CameraDriver(use_detector=False)
            d.perceive=lambda _:(1.,False,False,None)
            image=np.full((180,320,3),brightness,np.uint8)
            d.control(image,0.,0.)
            self.assertEqual(d.bright_scene,expected)
            self.assertEqual(d.planner.predict_merging_front,expected)
            d.control(255-image,0.,0.)
            self.assertEqual(d.bright_scene,expected)

