import unittest
from lane_planner import LanePlanner

class ContinuousFollowingTests(unittest.TestCase):
    def test_near_following_limit_is_continuous_at_the_old_stop_boundary(self):
        below=LanePlanner.following_cap(1.1999,3.)
        above=LanePlanner.following_cap(1.2001,3.)
        self.assertGreater(below,.5)
        self.assertLess(abs(below-above),.01)

    def test_stationary_front_remains_stopped_at_short_gaps(self):
        for gap in (-1.,0.,.35,.7,1.2):self.assertEqual(LanePlanner.following_cap(gap,0.),0.)

    def test_moving_front_cannot_pull_us_into_a_physically_overlapping_gap(self):
        for gap in (-1.,0.,.35,.5):self.assertEqual(LanePlanner.following_cap(gap,5.),0.)

    def test_close_following_is_always_slower_than_lead_vehicle(self):
        for gap in (.51,.7,.9,1.2):
            cap=LanePlanner.following_cap(gap,3.)
            self.assertGreater(cap,0.)
            self.assertLess(cap,3.)
