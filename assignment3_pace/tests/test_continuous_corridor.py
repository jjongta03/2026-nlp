import unittest
from unittest.mock import patch
import numpy as np
from corridor_planner import RoadCorridorPlanner


class ContinuousCorridorTests(unittest.TestCase):
    def car(self,lateral,y,ego=-2.15,identity=1):
        return dict(id=identity,x=lateral-ego,y=y,width=2.1,physical_width=2.1,
                    length=5.,velocity=2.,kind='car',hits=10,missed=0.,lateral_velocity=0.)

    def scene(self,p,cars=(),ego=-2.15,speed=20.):
        z=lambda y:np.asarray(y)*0
        with patch.object(p,'track',return_value=list(cars)):
            return p.update([],speed,0.,.04,lambda y:z(y)-ego,z,z,
                            4.3,1.,visible_horizon=110.)

    def test_empty_road_can_stay_on_centre_marking(self):
        p=RoadCorridorPlanner();cap=self.scene(p,ego=0.)
        self.assertEqual(p.target,0.)
        self.assertFalse(p.changing)
        self.assertEqual(cap*3.6,100.)

    def test_empty_current_path_is_not_changed_just_to_return_to_centre(self):
        p=RoadCorridorPlanner();self.scene(p,ego=.8)
        self.assertAlmostEqual(p.target,.8)
        self.assertFalse(p.changing)

    def test_only_needed_lateral_distance_is_used_to_pass(self):
        p=RoadCorridorPlanner();cap=self.scene(p,[self.car(-2.15,60.)])
        self.assertGreater(p.target,.5)
        self.assertLess(p.target,1.5)
        self.assertLess(p.target-p.start_offset,4.3)
        self.assertEqual(cap*3.6,100.)

    def test_nearer_front_on_the_other_side_is_not_chased(self):
        p=RoadCorridorPlanner()
        self.scene(p,[self.car(-2.15,60.),self.car(2.15,25.,identity=2)])
        self.assertLess(p.target,0.)

    def test_close_stationary_bumper_still_stops(self):
        p=RoadCorridorPlanner();car=self.car(-2.15,2.8);car['velocity']=0.
        self.assertEqual(self.scene(p,[car],speed=0.),0.)

    def test_resolved_parallel_motorcycle_does_not_stop_passing_car(self):
        planner = RoadCorridorPlanner()
        self.scene(planner, ego=0.)
        bike = self.car(2.6, 3., ego=0.)
        bike.update(kind='bike', width=1.3, physical_width=1.15, length=2.1,
                    body_range=True, body_center_y=4.05, body_yaw=0.,
                    pose_length=2.1, pose_width=.8, position_margin=.25)
        self.assertAlmostEqual(self.scene(planner, [bike], ego=0.)*3.6, 100.)
        bike['x'] = .6
        self.assertLess(self.scene(planner, [bike], ego=0.)*3.6, 10.)

    def test_measured_front_cutin_still_gets_braking_protection(self):
        p=RoadCorridorPlanner();car=self.car(-2.7,10.,ego=0.)
        car.update(lateral_velocity=1.,lateral_hits=5)
        cap=self.scene(p,[car],ego=0.,speed=15.)
        self.assertLess(cap,15.)
        self.assertTrue(any(q['reason']=='cut_in_braking' for q in p.info['speed_limits']))

    def test_abort_before_crossing_when_motorcycle_enters_target(self):
        planner = RoadCorridorPlanner()
        planner.initialized = planner.transition_active = True
        planner.source_lane, planner.lane = -1, 1
        planner.start_offset, planner.target = -2.15, 1.4
        planner.elapsed, planner.duration = .2, 1.4
        motorcycle = self.car(1.4, 9.)
        motorcycle.update(kind='bike', physical_width=.9, width=.9)
        self.scene(planner, [motorcycle], speed=12.)
        self.assertEqual(planner.lane, -1)
        self.assertLess(planner.target, 0.)

    def test_side_crop_keeps_observed_road_position(self):
        p=RoadCorridorPlanner();p.initialized=True;p.target=p.start_offset=p.offset=-.888
        p.elapsed=5.;p.duration=1.;p.lane=p.source_lane=-1
        p.marked_tracks={1:dict(lateral=2.4,age=1.3,proof=0.)}
        car=self.car(1.7,5.,ego=-.888)
        car.update(range_censored=True,physical_width=2.7,length=9.5)
        self.scene(p,[car],ego=-.888,speed=6.)
        self.assertAlmostEqual(p.info['tracks'][0]['road_lateral_m'],2.4)
        self.assertLess(p.target,0.)

    def test_low_speed_escape_uses_larger_steering(self):
        from driving import CameraDriver
        d=CameraDriver(use_detector=False);p=d.planner
        p.initialized=True;p.lane=1;p.source_lane=-1;p.start_offset=-.4;p.target=.9;p.offset=-.4
        p.elapsed=.4;p.duration=1.;p.transition_active=p.changing=True
        d.road=np.array([0.,0.,.4]);d.path_y=np.arange(3.,90.,.5);d.path_x=d.path_y*0+.4
        d.perceive=lambda _:(1.,False,False,None)
        command=d.control(np.full((180,320,3),100,np.uint8),10.8,0.,dt=.04)
        self.assertGreater(command[0],20.)
        self.assertLessEqual(command[0],30.)
        self.assertGreater(d.diagnostics['low_speed_escape_steering_deg'],10.)
