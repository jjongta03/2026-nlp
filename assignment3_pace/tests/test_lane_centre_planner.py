"""Current production lane selection and conditional side-traffic protection."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lane_planner import LanePlanner


class LaneCentrePlannerTests(unittest.TestCase):
    def settled(self,lane=1,width=4.3):
        p=LanePlanner();p.initialized=True;p.lane=p.source_lane=lane
        p.target=p.offset=p.start_offset=lane*width*.5
        p.elapsed=5.;p.duration=1.;p.lane_age=5.
        return p

    def track(self,x=0.,y=15.,velocity=3.,vlat=0.,identity=1,kind='car'):
        return dict(id=identity,x=x,y=y,width=2.1,physical_width=2.1,length=5.,
            velocity=velocity,lateral_velocity=vlat,lateral_hits=5,missed=0.,hits=10,kind=kind)

    def scene(self,p,objects=(),speed=15.,ego=None,k=0.,width=4.3,dt=.06):
        if ego is None:ego=p.lane*width*.5 if p.initialized else 0.
        center=lambda y:.5*k*np.asarray(y)**2-ego
        heading=lambda y:np.arctan(k*np.asarray(y))
        curve=lambda y:k/(1+(k*np.asarray(y))**2)**1.5
        with patch.object(p,'track',return_value=list(objects)):
            return p.update([],speed,0.,dt,center,heading,curve,width,1.)

    def test_bootstrap_selects_a_lane_centre_not_the_road_centre(self):
        p=LanePlanner();self.scene(p)
        self.assertEqual(p.target,2.15)
        self.assertNotEqual(p.target,0.)

    def test_clear_road_permits_the_full_100_kmh_limit(self):
        p=self.settled();cap=self.scene(p,speed=25.)
        self.assertEqual(cap*3.6,100.)
        self.assertEqual(p.target,2.15)
        self.assertFalse(p.info['lane_change'])

    def test_static_adjacent_traffic_never_reduces_keep_lane_speed(self):
        for lane in (-1,1):
            for y in (-4.,0.,4.,15.,40.):
                with self.subTest(lane=lane,y=y):
                    p=self.settled(lane)
                    other=self.track(x=-lane*4.3,y=y)
                    cap=self.scene(p,[other],speed=25.)
                    self.assertEqual(cap*3.6,100.)
                    self.assertEqual(p.info['speed_limits'],[])

    def test_overtake_target_is_the_other_lane_centre(self):
        p=self.settled();car=self.track(x=0.,y=25.)
        self.scene(p,[car],speed=18.)
        self.assertEqual(p.target,-2.15)
        self.assertEqual(p.info['reason'],'faster_front_lane')
        self.assertTrue(p.info['lane_change'])

    def test_distant_front_vehicle_does_not_cause_early_lane_change(self):
        p=self.settled();self.scene(p,[self.track(y=45.)],speed=6.)
        self.assertEqual(p.target,2.15)

    def test_front_vehicle_still_gets_minimum_stopping_distance_protection(self):
        p=self.settled();car=self.track(y=5.)
        parallel=self.track(x=-4.3,y=-1.,velocity=15.,identity=2)
        cap=self.scene(p,[car,parallel],speed=15.)
        self.assertLess(cap,15.)

    def test_waits_for_actual_side_body_clearance_before_crossing(self):
        p=self.settled();front=self.track(y=18.)
        side=self.track(x=-4.3,y=-3.,identity=2)
        self.scene(p,[front,side],speed=20.)
        self.assertEqual(p.target,2.15)
        self.assertTrue(all(x['track']!=2 for x in p.info['speed_limits']))

    def test_profitable_change_starts_after_side_vehicle_is_fully_passed(self):
        p=self.settled();front=self.track(y=18.)
        side=self.track(x=-4.3,y=-9.,identity=2)
        self.scene(p,[front,side],speed=20.)
        self.assertEqual(p.target,-2.15)
        self.assertTrue(all(x['track']!=2 for x in p.info['speed_limits']))

    def test_rear_of_long_truck_behind_camera_does_not_mean_truck_has_cleared(self):
        p=self.settled(-1);front=self.track(y=35.)
        truck=self.track(x=4.3,y=-1.5,identity=2);truck['length']=9.5
        self.scene(p,[front,truck],speed=14.)
        self.assertEqual(p.target,-2.15)
        self.assertTrue(all(x['track']!=2 for x in p.info['speed_limits']))

    def test_optional_lane_change_is_deferred_without_braking_for_side_car(self):
        p=self.settled();p.corner_sign=-1;p.corner_vote=-1.
        side=self.track(x=-4.3,y=-2.,velocity=3.)
        cap=self.scene(p,[side],speed=3.)
        self.assertEqual(p.target,2.15)
        self.assertEqual(cap*3.6,100.)

    def test_cutin_towards_our_lane_brakes_only_when_bodies_would_overlap(self):
        p=self.settled();cut=self.track(x=-2.75,y=10.,vlat=1.)
        cap=self.scene(p,[cut],speed=15.)
        self.assertLess(cap,15.)
        self.assertEqual(p.info['cutin_tracks'],[1])
        self.assertTrue(any(x['reason']=='cut_in_braking' for x in p.info['speed_limits']))

    def test_steady_vehicle_near_shared_line_does_not_get_a_cutin_penalty(self):
        p=self.settled();car=self.track(x=-2.75,y=10.,vlat=0.)
        self.assertEqual(self.scene(p,[car],speed=15.)*3.6,100.)

    def test_vehicle_moving_away_does_not_get_a_cutin_penalty(self):
        p=self.settled();car=self.track(x=-2.75,y=10.,vlat=-1.)
        self.assertEqual(self.scene(p,[car],speed=15.)*3.6,100.)

    def test_car_still_well_inside_its_own_lane_does_not_trigger_cutin_braking(self):
        p=self.settled();car=self.track(x=-4.3,y=10.,vlat=1.)
        self.assertEqual(self.scene(p,[car],speed=15.)*3.6,100.)

    def test_ego_can_pass_before_cutin_without_braking_into_side_car(self):
        p=self.settled();car=self.track(x=-2.75,y=-5.,vlat=1.)
        self.assertEqual(self.scene(p,[car],speed=25.)*3.6,100.)

    def test_lane_centre_follows_road_width(self):
        for width in (3.6,4.3,5.):
            p=self.settled(width=width);self.scene(p,width=width)
            self.assertAlmostEqual(p.target,width*.5)
            self.assertGreater(p.target-1.24,.4)

    def test_empty_inside_of_a_shallow_corner_is_not_an_automatic_lane_change(self):
        p=self.settled(-1);p.corner_sign=1;p.corner_vote=1.
        self.scene(p,[],k=.005)
        self.assertEqual(p.target,-2.15)

    def test_tight_corner_does_not_start_a_discretionary_cross_lane_move(self):
        p=self.settled(-1);p.corner_sign=1;p.corner_vote=1.
        self.scene(p,[],k=.04)
        self.assertEqual(p.target,-2.15)

    def test_occupied_inside_corner_keeps_the_outside_lane(self):
        p=self.settled(-1);p.corner_sign=1;p.corner_vote=1.
        # right lane relative to the ego in the left lane, on a right bend
        y=18.;x=.5*.025*y*y+4.3
        self.scene(p,[self.track(x=x,y=y)],k=.025)
        self.assertEqual(p.target,-2.15)

    def test_a_committed_lane_change_is_not_reversed_midway(self):
        p=self.settled();self.scene(p,[self.track(y=20.)],speed=18.)
        self.assertEqual(p.target,-2.15)
        for _ in range(10):
            self.scene(p,[self.track(x=-4.3,y=10.)],speed=18.,ego=2.15)
            self.assertEqual(p.target,-2.15)

    def test_road_width_adjustment_does_not_restart_a_lane_change(self):
        p=self.settled()
        for _ in range(3):self.scene(p,width=4.8)
        self.assertGreater(p.elapsed,5.)
        self.assertFalse(p.changing)
        self.assertEqual(p.target,2.4)

    def test_rear_cutin_keeps_acceleration_instead_of_braking_into_it(self):
        p=self.settled();car=self.track(x=-2.75,y=-6.,velocity=4.2,vlat=1.)
        cap=self.scene(p,[car],speed=3.)
        self.assertEqual(cap*3.6,100.)
        self.assertEqual(p.info['cutin_actions'],[dict(track=1,action='accelerate_clear')])

    def test_rear_body_already_crossing_line_is_still_tracked_as_a_cutin(self):
        p=self.settled();car=self.track(x=-1.9,y=-6.,velocity=4.2,vlat=1.)
        cap=self.scene(p,[car],speed=3.)
        self.assertEqual(cap*3.6,100.)
        self.assertEqual(p.info['cutin_tracks'],[1])

    def test_wide_fitted_image_of_adjacent_suv_does_not_brake_keep_lane(self):
        p=self.settled(width=3.6)
        side=self.track(x=-3.6,y=2.)
        side.update(width=4.,physical_width=1.95,length=4.8,fitted=True)
        self.assertEqual(self.scene(p,[side],speed=20.,width=3.6)*3.6,100.)

    def test_rear_wheel_range_does_not_hide_a_close_truck_bumper(self):
        p=self.settled();truck=self.track(y=3.)
        truck.update(length=8.,physical_width=2.4)
        self.assertEqual(self.scene(p,[truck],speed=5.),0.)

    def test_long_adjacent_truck_overhang_does_not_limit_keep_lane(self):
        p=self.settled();truck=self.track(x=-4.3,y=3.)
        truck.update(length=12.,physical_width=2.7)
        self.assertEqual(self.scene(p,[truck],speed=25.)*3.6,100.)

    def test_lane_recovery_does_not_start_another_front_obstacle_lane_change(self):
        p=self.settled();front=self.track(y=10.)
        cap=self.scene(p,[front],speed=15.,ego=.9)
        self.assertEqual(p.target,2.15)
        self.assertLess(cap,15.)

    def test_uncertain_road_defers_lane_change_but_still_brakes_for_front(self):
        p=self.settled();front=self.track(y=10.)
        with patch.object(p,'track',return_value=[front]):
            cap=p.update([],15.,0.,.06,lambda y:np.asarray(y)*0-2.15,
                         lambda y:np.asarray(y)*0,lambda y:np.asarray(y)*0,4.3,.2)
        self.assertEqual(p.target,2.15)
        self.assertLess(cap,15.)

    def test_large_pose_error_recovers_to_the_nearest_lane_before_crossing(self):
        p=self.settled();p.last_lane_change_age=1.1
        for _ in range(7):
            self.scene(p,ego=-3.7,speed=4.)
            if p.lane==-1:break
        self.assertEqual(p.lane,-1)
        self.assertEqual(p.target,-2.15)
        self.assertEqual(p.start_offset,-3.7)
        self.assertEqual(p.info['reason'],'nearest_lane_recovery')

    def test_normal_lane_error_does_not_change_the_selected_lane(self):
        p=self.settled();self.scene(p,ego=1.3,speed=4.)
        self.assertEqual(p.lane,1)
        self.assertEqual(p.target,2.15)

    def test_nearer_same_speed_target_lead_is_not_worth_changing_lanes(self):
        p=self.settled()
        self.scene(p,[self.track(y=25.),self.track(x=-4.3,y=15.,identity=2)],speed=18.)
        self.assertEqual(p.lane,1)
        self.assertLess(p.info['lane_forecasts'][1]['eta_s'],p.info['lane_forecasts'][-1]['eta_s'])

    def test_farther_but_slower_target_lead_is_also_rejected(self):
        p=self.settled()
        self.scene(p,[self.track(y=22.,velocity=8.),self.track(x=-4.3,y=35.,velocity=1.,identity=2)],speed=18.)
        self.assertEqual(p.lane,1)

    def test_closer_target_front_is_rejected_even_if_it_is_faster(self):
        p=self.settled()
        self.scene(p,[self.track(y=22.,velocity=2.),self.track(x=-4.3,y=16.,velocity=14.,identity=2)],speed=15.)
        self.assertEqual(p.lane,1)
        self.assertTrue(p.info['nearer_target_front'])

    def test_rejected_nearby_side_lead_does_not_add_a_speed_limit(self):
        baseline=self.settled();p=self.settled()
        front=self.track(y=45.,velocity=20.)
        before=self.scene(baseline,[front],speed=20.)
        after=self.scene(p,[front,self.track(x=-4.3,y=8.,velocity=1.,identity=2)],speed=20.)
        self.assertEqual(after,before)
        self.assertTrue(all(v['track']!=2 for v in p.info['speed_limits']))

    def test_clear_current_straight_does_not_chase_a_car_in_the_other_lane(self):
        p=self.settled()
        for _ in range(20):self.scene(p,[self.track(x=-4.3,y=18.,velocity=2.)],speed=20.)
        self.assertEqual(p.lane,1)
        self.assertEqual(p.info['reason'],'current_lane_clear')

    def corner_scene(self,p,objects=(),speed=10.,dt=.06,width=4.3,start=70.):
        # A visible right bend starts70m ahead; enough straight remains to
        # finish a lane change. Its centreline radius is20m.
        ego=p.lane*width*.5
        def bend(y):return np.clip(np.asarray(y)-start,0.,19.8)
        def center(y):return 20.-np.sqrt(400.-bend(y)**2)-ego
        def heading(y):return np.arcsin(bend(y)/20.)
        def curve(y):return np.where(np.asarray(y)>start,.05,0.)
        with patch.object(p,'track',return_value=list(objects)):
            return p.update([],speed,0.,dt,center,heading,curve,width,1.,visible_horizon=89.5)

    def test_long_clear_corner_uses_inside_only_after_measured_time_gain(self):
        p=self.settled(-1,width=5.)
        for _ in range(10):
            self.corner_scene(p,width=5.,start=65.)
            if p.lane==1:break
        self.assertEqual(p.lane,1)
        self.assertEqual(p.info['reason'],'faster_corner_lane')
        self.assertGreater(p.info['time_gain_s'],p.MIN_TIME_GAIN)

    def test_occupied_inside_corner_does_not_pull_a_clear_outer_lane_behind_a_car(self):
        p=self.settled(-1)
        for _ in range(12):self.corner_scene(p,[self.track(x=4.3,y=30.,velocity=2.)])
        self.assertEqual(p.lane,-1)

    def test_near_slow_inside_lead_can_make_the_outer_corner_lane_faster(self):
        p=self.settled(1)
        for _ in range(10):
            self.corner_scene(p,[self.track(y=30.,velocity=2.)])
            if p.lane==-1:break
        self.assertEqual(p.lane,-1)
        self.assertEqual(p.info['reason'],'faster_front_lane')

    def test_corner_preference_must_persist_before_discretionary_change(self):
        p=self.settled(-1,width=5.)
        for _ in range(4):self.corner_scene(p,width=5.)
        self.assertEqual(p.lane,-1)

    def test_stopped_bumper_does_not_start_an_infeasible_forward_lane_change(self):
        p=self.settled()
        cap=self.scene(p,[self.track(y=2.8,velocity=0.)],speed=0.)
        self.assertEqual(p.lane,1)
        self.assertEqual(cap,0.)

    def test_inside_corner_does_not_override_a_nearer_same_speed_target_lead(self):
        p=self.settled(-1)
        for _ in range(12):
            self.corner_scene(p,[self.track(y=25.,velocity=3.),self.track(x=4.3,y=15.,velocity=3.,identity=2)])
        self.assertEqual(p.lane,-1)

    def test_same_vehicle_straddling_both_lanes_is_not_a_corner_overtake_opportunity(self):
        p=self.settled(-1)
        for _ in range(12):self.corner_scene(p,[self.track(x=2.15,y=25.,velocity=3.)],speed=6.)
        self.assertEqual(p.lane,-1)
        self.assertTrue(p.info['shared_front_blocker'])

    def test_corner_does_not_bypass_front_distance_trigger_to_chase_a_distant_car(self):
        p=self.settled(1)
        for _ in range(12):self.corner_scene(p,[self.track(y=45.,velocity=2.)])
        self.assertEqual(p.lane,1)

    def test_still_ahead_target_front_is_not_removed_by_speculative_overtaking(self):
        p=self.settled()
        self.scene(p,[self.track(y=25.,velocity=3.),self.track(x=-4.3,y=3.,velocity=3.,identity=2)],speed=18.)
        self.assertEqual(p.lane,1)
        self.assertEqual(p.info['lane_forecasts'][-1]['cleared_side_tracks'],[])
        self.assertEqual(p.info['lane_forecasts'][-1]['front_track'],2)
        self.assertTrue(p.info['nearer_slower_target_front'])

    def test_body_safely_inside_target_lane_does_not_wait_for_tiny_centre_error(self):
        p=self.settled();p.elapsed=1.1;p.duration=1.;p.transition_active=True
        for _ in range(4):self.scene(p,ego=1.65,speed=6.)
        self.assertFalse(p.changing)
        self.assertGreater(p.info['lane_body_margin_m'],.06)
        self.assertEqual(p.target,2.15)

    def test_small_centre_error_does_not_finish_merge_with_fast_outward_drift(self):
        p=self.settled();p.elapsed=1.1;p.duration=1.;p.transition_active=True
        angle=.1
        for _ in range(4):
            with patch.object(p,'track',return_value=[]):
                p.update([],25.,0.,.06,lambda y:np.asarray(y)*np.tan(angle)-1.9/np.cos(angle),
                    lambda y:np.asarray(y)*0+angle,lambda y:np.asarray(y)*0,4.3,1.)
        self.assertTrue(p.changing)

    def test_overtake_reference_begins_at_actual_pose_without_a_sideways_jump(self):
        p=self.settled()
        self.scene(p,[self.track(y=20.)],speed=18.,ego=1.65)
        self.assertEqual(p.lane,-1)
        self.assertAlmostEqual(p.start_offset,p.ego_lateral)
        self.assertAlmostEqual(float(p.reference()),1.65)



if __name__=='__main__':unittest.main()
