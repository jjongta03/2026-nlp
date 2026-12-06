import unittest
from unittest.mock import patch
import numpy as np
from lane_planner import LanePlanner


class NearBodyGuardTests(unittest.TestCase):
    def run_scene(self,x,y=4.,steering=20.,verified=True):
        p=LanePlanner();p.initialized=True;p.lane=p.source_lane=1
        p.target=p.offset=p.start_offset=2.15;p.elapsed=5.;p.duration=1.;p.lane_age=5.
        obj=dict(id=1,x=x,y=y,width=2.1,physical_width=2.1,length=5.,velocity=1.7,
            lateral_velocity=0.,lateral_hits=0,missed=0.,hits=10,kind='car',credible_body_pose=True,appearance_confirmed=True)
        obj['credible_body_pose']=obj['appearance_confirmed']=verified
        p.tracks=[obj]
        with patch.object(p,'track',return_value=[obj]):
            p.update([],8.,20.,.04,lambda y:np.asarray(y)*0-2.15,
                lambda y:np.asarray(y)*0,lambda y:np.asarray(y)*0,4.3,1.)
        return p.near_body_cap(8.,steering,lambda y:0.)[1]

    def test_corrected_steering_is_used_instead_of_obsolete_measured_turn(self):
        self.assertNotIn('near_body_braking',[q['reason'] for q in self.run_scene(2.6,steering=0.)])

    def test_unverified_near_detection_cannot_trigger_extra_body_braking(self):
        self.assertNotIn('near_body_braking',[q['reason'] for q in self.run_scene(2.6,verified=False)])

    def test_near_body_in_measured_turn_is_checked_despite_lane_separation(self):
        self.assertIn('near_body_braking',[q['reason'] for q in self.run_scene(2.6)])

    def test_separated_adjacent_body_does_not_activate_close_guard(self):
        self.assertNotIn('near_body_braking',[q['reason'] for q in self.run_scene(4.3)])
        self.assertNotIn('near_body_braking',[q['reason'] for q in self.run_scene(2.6,12.)])


if __name__=='__main__':unittest.main()
