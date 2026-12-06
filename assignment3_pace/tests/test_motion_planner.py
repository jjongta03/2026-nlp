"""Behavioural checks for TTC gating, lane persistence and corner occupancy."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from motion_planner import MotionPlanner


class MotionPlannerTests(unittest.TestCase):
    def run_scene(self, planner, objects=(), speed=14., k=0., frames=8):
        center=lambda y: .5*k*np.asarray(y)**2
        heading=lambda y: np.arctan(k*np.asarray(y))
        curve=lambda y: k/(1+(k*np.asarray(y))**2)**1.5
        for _ in range(frames):
            cap=planner.update(list(objects),speed,0.,.06,center,heading,curve,4.3,1.)
        return cap

    def obstacle(self,x=1.5,y=30.,width=1.8,**kw):
        return dict(x=x,y=y,width=width,kind='car',score=.95,material='learned_vehicle',box=(150,70,30,30),**kw)

    def test_clear_straight_does_not_change_lane_or_reduce_cruise(self):
        p=MotionPlanner();cap=self.run_scene(p,frames=100)
        self.assertEqual(p.target,0.)
        self.assertEqual(p.info['reason'],'keep_lane')
        self.assertGreater(cap*3.6,68.)

    def test_vehicle_outside_driving_corridor_does_not_trigger_overtake(self):
        p=MotionPlanner();self.run_scene(p,[self.obstacle(x=4.8,y=12.)])
        self.assertEqual(p.target,0.)
        self.assertIsNone(p.active_id)

    def test_same_distance_changes_lane_only_at_high_closing_speed(self):
        slow,fast=MotionPlanner(),MotionPlanner()
        obj=self.obstacle(y=30.)
        self.run_scene(slow,[obj],speed=5.5)
        self.run_scene(fast,[obj],speed=18.)
        self.assertEqual(slow.target,0.)
        self.assertLess(fast.target,-.5)
        self.assertLess(fast.info['ttc_s'],slow.info['ttc_s'])
        self.assertGreater(fast.info['maneuver_time_s'],1.)

    def test_first_seen_too_close_brakes_instead_of_assuming_lane_changed(self):
        p=MotionPlanner();cap=self.run_scene(p,[self.obstacle(y=7.)],speed=18.,frames=1)
        self.assertLess(cap,18.)
        self.assertGreater(p.duration,1.)

    def test_unconfirmed_single_far_detection_does_not_change_lane(self):
        p=MotionPlanner();self.run_scene(p,[self.obstacle(y=22.)],speed=18.,frames=1)
        self.assertIsNone(p.active_id)

    def test_illuminated_paint_is_not_a_near_car(self):
        p=MotionPlanner();o=self.obstacle(x=-1.,y=3.,width=.65)
        o['material']='glass'
        self.run_scene(p,[o],speed=15.)
        self.assertEqual(p.tracks,[])
        self.assertEqual(p.target,0.)

    def test_empty_right_corner_uses_inside_lane(self):
        p=MotionPlanner();self.run_scene(p,k=.025)
        self.assertEqual(p.corner_sign,1)
        self.assertGreater(p.target,1.)
        self.assertEqual(p.info['reason'],'corner_inside_clear')

    def test_empty_left_corner_uses_inside_lane(self):
        p=MotionPlanner();self.run_scene(p,k=-.025)
        self.assertEqual(p.corner_sign,-1)
        self.assertLess(p.target,-1.)

    def test_occupied_inside_corner_uses_outside_lane(self):
        p=MotionPlanner();k=.025;y=18.
        inside=self.obstacle(x=.5*k*y*y+2.,y=y)
        self.run_scene(p,[inside],k=k)
        self.assertLess(p.target,-1.)
        self.assertEqual(p.info['reason'],'corner_outside_inside_occupied')

    def test_outside_vehicle_does_not_prevent_clear_inside_corner(self):
        p=MotionPlanner();k=.025;y=18.
        outside=self.obstacle(x=.5*k*y*y-2.,y=y)
        self.run_scene(p,[outside],k=k)
        self.assertGreater(p.target,1.)

    def test_blocked_both_sides_follows_without_zigzag(self):
        p=MotionPlanner();objects=[self.obstacle(x=-1.8,y=14.,width=2.4),self.obstacle(x=1.8,y=14.,width=2.4)]
        cap=self.run_scene(p,objects)
        self.assertEqual(p.target,0.)
        self.assertEqual(p.info['reason'],'blocked_follow')
        self.assertLess(cap,14.)

    def test_missing_a_frame_does_not_cancel_an_active_overtake(self):
        p=MotionPlanner();self.run_scene(p,[self.obstacle(y=20.)],speed=18.)
        target=p.target
        self.run_scene(p,[],speed=18.,frames=3)
        self.assertEqual(p.target,target)
        self.assertIsNotNone(p.active_id)

    def test_cropped_side_vehicle_does_not_respawn_as_a_new_front_obstacle(self):
        p=MotionPlanner()
        obj=self.obstacle(x=4.,y=5.)
        for _ in range(3):p.track([obj],0.,0.,.06,lambda y:0.)
        identity=p.tracks[0]['id']
        cropped=dict(obj,y=7.,range_censored=True)
        for _ in range(9):p.track([cropped],18.,0.,.06,lambda y:0.)
        self.assertEqual(len(p.tracks),1)
        self.assertEqual(p.tracks[0]['id'],identity)
        self.assertLess(p.tracks[0]['y'],0.)

    def test_corner_does_not_change_into_either_blocked_lane(self):
        p=MotionPlanner();k=.025;y=18.
        objects=[self.obstacle(x=.5*k*y*y+side*2.,y=y,width=2.4) for side in (-1,1)]
        self.run_scene(p,objects,k=k)
        self.assertEqual(p.target,0.)
        self.assertEqual(p.info['reason'],'blocked_follow')

    def test_cropped_box_cannot_reuse_an_identity_far_outside_the_camera(self):
        p=MotionPlanner();obj=self.obstacle(x=-28.,y=3.,width=2.)
        p.track([obj],0.,0.,.06,lambda y:0.)
        identity=p.tracks[0]['id']
        visible=self.obstacle(x=-1.,y=2.4,width=2.,range_censored=True)
        p.track([visible],0.,0.,.06,lambda y:0.)
        front=[t for t in p.tracks if abs(t['x']+1.)<.5]
        self.assertEqual(len(front),1)
        self.assertNotEqual(front[0]['id'],identity)

    def test_unseen_inside_lane_is_not_assumed_empty(self):
        p=MotionPlanner();k=.025
        for _ in range(8):
            p.update([],14,0,.06,lambda y:.5*k*np.asarray(y)**2,
                lambda y:np.arctan(k*np.asarray(y)),lambda y:k/(1+(k*np.asarray(y))**2)**1.5,
                4.3,1.,{-1:1.,1:0.})
        self.assertLess(p.target,-1.)
        self.assertEqual(p.info['reason'],'corner_outside_inside_unseen')

    def test_corner_lane_change_waits_for_a_bike_beside_the_rear(self):
        p=MotionPlanner();p.corner_sign=1;p.corner_vote=1.
        bike=self.obstacle(x=2.3,y=-3.,width=.85)
        bike.update(kind='bike',length=2.2)
        self.run_scene(p,[bike],speed=0.,frames=3)
        p.corner_sign=1;p.corner_vote=1.
        self.run_scene(p,[],k=.025,frames=1)
        self.assertEqual(p.target,0.)
        self.assertEqual(p.info['reason'],'rear_clearance_wait')

    def test_lost_rear_bike_has_growing_lateral_uncertainty(self):
        p=MotionPlanner();p.corner_sign=1;p.corner_vote=1.
        bike=self.obstacle(x=4.8,y=-3.8,width=.85)
        bike.update(kind='bike',length=2.2)
        p.track([bike],0.,0.,.06,lambda y:0.)
        p.tracks[0].update(hits=20,missed=1.)
        self.run_scene(p,[],speed=9.,k=.025,frames=1)
        self.assertEqual(p.target,0.)
        self.assertEqual(p.info['reason'],'rear_clearance_wait')

    def test_rear_uncertainty_does_not_hold_a_vehicle_that_has_cleared(self):
        p=MotionPlanner();p.corner_sign=1;p.corner_vote=1.
        bike=self.obstacle(x=4.8,y=-8.,width=.85)
        bike.update(kind='bike',length=2.2)
        p.track([bike],0.,0.,.06,lambda y:0.)
        p.tracks[0].update(hits=20,missed=1.)
        self.run_scene(p,[],speed=9.,k=.025,frames=1)
        self.assertGreater(p.target,1.)

    def test_unobserved_front_identity_expires_without_returning_to_centre(self):
        p=MotionPlanner()
        p.track([self.obstacle(x=0.,y=7.)],0.,0.,.06,lambda y:0.)
        p.tracks[0]['hits']=10
        p.active_id=p.tracks[0]['id']
        p.target=p.start_offset=p.offset=-2.
        self.run_scene(p,[],speed=0.,frames=30)
        self.assertIsNone(p.active_id)
        self.assertEqual(p.tracks,[])
        self.assertEqual(p.target,-2.)
        self.assertEqual(p.cruise_offset,-2.)

    def test_a_nearer_visible_vehicle_explains_an_occluded_front_track(self):
        p=MotionPlanner()
        p.track([self.obstacle(x=0.,y=9.)],0.,0.,.06,lambda y:0.)
        p.tracks[0]['hits']=10
        identity=p.tracks[0]['id'];p.active_id=identity
        for _ in range(30):
            p.track([self.obstacle(x=0.,y=5.,width=2.7)],0.,0.,.06,lambda y:0.)
        self.assertIn(identity,[t['id'] for t in p.tracks])

    def test_close_truck_corner_brakes_even_when_its_centre_clears_the_turn(self):
        p=MotionPlanner();p.target=p.start_offset=p.offset=p.cruise_offset=-1.96
        truck=self.obstacle(x=2.89,y=1.63,width=1.7,length=9.5,physical_width=2.7,position_margin=.15)
        cap=p.update([truck],25.5/3.6,-18.74,.06,lambda y:np.asarray(y)*0,
            lambda y:0.,lambda y:np.asarray(y)*0,4.3,1.)
        self.assertEqual(cap,0.)

    def test_truck_clear_of_actual_turn_does_not_trigger_near_corner_braking(self):
        p=MotionPlanner();p.target=p.start_offset=p.offset=p.cruise_offset=-1.96
        truck=self.obstacle(x=5.,y=4.,width=2.7,length=9.5,physical_width=2.7,position_margin=.15)
        cap=p.update([truck],25.5/3.6,-18.74,.06,lambda y:np.asarray(y)*0,
            lambda y:0.,lambda y:np.asarray(y)*0,4.3,1.)
        self.assertGreater(cap*3.6,60.)

    def test_same_cropped_edge_keeps_identity_across_a_metric_pose_jump(self):
        p=MotionPlanner()
        old=self.obstacle(x=-2.,y=5.)
        old.update(kind='bike',length=2.2,box=(0,75,50,90))
        for _ in range(3):p.track([old],0.,0.,.06,lambda y:0.)
        identity=p.tracks[0]['id']
        fragment=dict(old,x=-5.,y=7.,box=(0,79,10,39))
        p.track([fragment],0.,0.,.06,lambda y:0.)
        self.assertEqual(len(p.tracks),1)
        self.assertEqual(p.tracks[0]['id'],identity)
        self.assertLess(p.tracks[0]['x'],-3.5)

    def test_old_edge_box_does_not_claim_a_later_vehicle(self):
        p=MotionPlanner()
        old=self.obstacle(x=-2.,y=5.)
        old.update(kind='bike',length=2.2,box=(0,75,50,90))
        p.track([old],0.,0.,.06,lambda y:0.)
        identity=p.tracks[0]['id']
        p.tracks[0].update(hits=10,missed=2.)
        fragment=dict(old,x=-5.,y=7.,box=(0,79,10,39))
        p.track([fragment],0.,0.,.06,lambda y:0.)
        self.assertNotIn(identity,[t['id'] for t in p.tracks])

    def test_lateral_motion_continues_through_a_short_camera_dropout(self):
        p=MotionPlanner()
        for i in range(31):
            p.track([self.obstacle(x=i*.06,y=15.)],0.,0.,.06,lambda y:0.)
        t=p.tracks[0];before=t['x']
        self.assertGreater(t['lateral_velocity'],.8)
        p.track([],0.,0.,.3,lambda y:0.)
        self.assertGreater(p.tracks[0]['x']-before,.2)
        self.assertLess(p.tracks[0]['x']-before,.4)

    def test_parallel_motion_does_not_invent_a_lateral_lane_change(self):
        p=MotionPlanner()
        for _ in range(30):p.track([self.obstacle(x=4.,y=15.)],0.,0.,.06,lambda y:0.)
        self.assertAlmostEqual(p.tracks[0]['lateral_velocity'],0.)


if __name__=='__main__':
    unittest.main()
