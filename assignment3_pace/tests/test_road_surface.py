import unittest
import numpy as np
from road_surface import RoadSurfaceMemory


class RoadSurfaceTests(unittest.TestCase):
    @staticmethod
    def straight(offset=0.):
        m=RoadSurfaceMemory()
        x=m.origin[0]+np.arange(m.size)*m.res
        m.values[:]=np.where(abs(x[None,:]+offset)<4.3,1.,-1.)
        m.stamps[:]=0.
        return m

    def test_straight_road_does_not_change_clear_command(self):
        m=self.straight()
        steer,speed,info=m.guard(15.,0.,0.,100.)
        self.assertEqual((steer,speed),(0.,100.))
        self.assertFalse(info['active'])

    def test_unknown_surface_does_not_invent_emergency_braking(self):
        m=RoadSurfaceMemory()
        self.assertEqual(m.guard(12.,5.,8.,65.)[:2],(8.,65.))

    def test_observed_road_edges_supply_pose_and_width(self):
        m=self.straight(1.8)
        pose=m.pose(4.3)
        self.assertIsNotNone(pose)
        self.assertAlmostEqual(pose[0],1.8,delta=.15)
        self.assertAlmostEqual(pose[1],0.,delta=.01)
        self.assertAlmostEqual(m.width,4.3,delta=.15)

    def test_safety_guard_turns_before_right_wheel_reaches_grass(self):
        m=self.straight(2.5)
        steer,speed,info=m.guard(9.,10.,12.,55.)
        self.assertTrue(info['active'])
        self.assertLess(steer,12.)
        self.assertLess(info['selected_violation_m'],info['original_violation_m'])

    def test_world_grid_rolling_preserves_observed_location(self):
        m=self.straight()
        before=m.distance(np.array([0.,4.]),np.array([12.,12.]))[0]
        m.predict(0.,10.,0.)
        after=m.distance(np.array([0.,4.]),np.array([2.,2.]))[0]
        np.testing.assert_allclose(before,after,atol=.01)

    def test_excluded_vehicle_pixels_do_not_become_fake_grass(self):
        m=RoadSurfaceMemory()
        xs=np.arange(-18.,18.01,.12);ys=np.arange(3.,90.01,.5)
        valid=np.ones((len(ys),len(xs)),bool)
        grass=np.ones_like(valid,np.uint8)
        for _ in range(3):m.observe(grass,valid,np.ones_like(grass),xs,ys)
        self.assertFalse(np.any(m.values))

    def test_unavoidable_imminent_wheel_exit_brakes_without_forced_minimum_speed(self):
        m=self.straight(3.1)
        _,cap,info=m.guard(10.,20.,20.,100.)
        self.assertTrue(info['active'])
        self.assertEqual(cap,0.)

    def test_stationary_edge_recovery_selects_inward_only_at_creep_speed(self):
        m=self.straight(2.9)
        steer,cap,info=m.guard(0.,0.,15.,100.)
        self.assertTrue(info['creep_recovery'])
        self.assertLess(steer,0.)
        self.assertGreater(cap,0.);self.assertLessEqual(cap,3.6)

    def test_edge_recovery_cannot_override_a_zero_front_or_signal_speed_limit(self):
        m=self.straight(3.1)
        self.assertEqual(m.guard(0.,0.,15.,0.)[1],0.)


if __name__=='__main__':unittest.main()
