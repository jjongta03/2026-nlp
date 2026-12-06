"""Light association and public-rule waiting; no simulator internals needed."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from driving import CameraDriver


class TrafficLightTests(unittest.TestCase):
    def masks(self):
        return np.zeros((180,320),bool),np.zeros((180,320),bool)

    def test_near_green_is_not_overridden_by_far_red(self):
        d=CameraDriver(use_detector=False)
        red,green=self.masks();red[55:57,205:207]=True;green[40:42,230:232]=True
        self.assertEqual(d.observe_lights(red,green),(False,True))
        self.assertLess(d.light_distance,30.)

    def test_lost_near_light_does_not_switch_to_distant_red(self):
        d=CameraDriver(use_detector=False)
        red,green=self.masks();green[40:42,230:232]=True
        d.observe_lights(red,green)
        green[:]=False;red[55:57,205:207]=True
        self.assertEqual(d.observe_lights(red,green),(False,False))
        self.assertEqual(d.light_state,'green')

    def test_occluded_panel_allows_only_bounded_visibility_creep(self):
        d=CameraDriver(use_detector=False)
        d.signal_red=True;d.light_state='red';d.light_distance=22.;d.light_hits=4
        d.perceive=lambda _: (1.,False,False,None)
        image=np.zeros((180,320,3),np.uint8)
        self.assertEqual(d.control(image,0,0,dt=.1)[1],0.)
        for _ in range(34):command=d.control(image,0,0,dt=.1)
        self.assertTrue(d.signal_red)
        self.assertGreater(command[1],0.)
        self.assertLessEqual(command[1],1.5)

    def test_visible_red_is_not_released_by_timer(self):
        d=CameraDriver(use_detector=False)
        d.signal_red=True;d.light_state='red';d.light_distance=22.;d.light_hits=4
        d.perceive=lambda _: (1.,True,False,None)
        for _ in range(40):command=d.control(np.zeros((180,320,3),np.uint8),0,0,dt=.1)
        self.assertTrue(d.signal_red)
        self.assertEqual(command[1],0.)

    def test_light_range_uses_luminous_panel_centre_height(self):
        d=CameraDriver(use_detector=False);red,green=self.masks()
        y=30.;height=2.97;x=d.half_width+1.
        depth=y*d.cos+(1.5-height)*d.sin
        u=int(round(160+d.focal*x/depth));v=int(round(90+d.focal*((1.5-height)*d.cos-y*d.sin)/depth))
        red[v-1:v+2,u-1:u+2]=True
        self.assertEqual(d.observe_lights(red,green),(True,False))
        self.assertLess(abs(d.light_distance-y),2.)

    def test_ego_turn_rotates_both_light_coordinates(self):
        import math
        d=CameraDriver(use_detector=False);d.light_distance=30.;d.light_lateral=5.3;d.light_hits=5
        d.corner_lane_width=4.5
        d.perceive=lambda _: (1.,False,False,None)
        speed=10.;dt=.06;steering=10.
        yaw=math.tan(steering*.4/30)/3.24*speed*dt
        # A fixed world point rotates about the rear-axle instantaneous centre,
        # whose camera coordinates include both the axle and camera offsets.
        centre_x=3.24/math.tan(steering*.4/30);centre_y=-1.64-1.2
        px,py=5.3-centre_x,30.-centre_y
        expected_x=centre_x+px*math.cos(yaw)-py*math.sin(yaw)
        expected_y=centre_y+px*math.sin(yaw)+py*math.cos(yaw)
        d.control(np.zeros((180,320,3),np.uint8),speed*3.6,steering,dt=dt)
        self.assertAlmostEqual(d.light_distance,expected_y)
        self.assertAlmostEqual(d.light_lateral,expected_x)


    def test_hidden_panel_clock_never_marks_red_as_green(self):
        d=CameraDriver(use_detector=False);d.signal_red=True;d.light_state='red'
        d.light_distance=22.;d.light_hits=5;d.light_trigger_age=5.
        d.perceive=lambda _: (1.,False,False,None)
        d.control(np.zeros((180,320,3),np.uint8),0,0,dt=.06)
        self.assertTrue(d.signal_red);self.assertEqual(d.light_state,'red')

    def test_visible_red_stops_visibility_creep_immediately(self):
        d=CameraDriver(use_detector=False);d.signal_red=True;d.light_state='red'
        d.light_distance=22.;d.light_hits=5;d.light_trigger_age=5.
        d.perceive=lambda _: (1.,True,False,None)
        command=d.control(np.zeros((180,320,3),np.uint8),1.5,0,dt=.06)
        self.assertEqual(command[1],0.)


if __name__=='__main__':
    unittest.main()
