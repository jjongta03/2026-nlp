import math
import unittest
import numpy as np
from road_pose import RoadMemory
from motion_planner import MotionPlanner


class VisualRoadMemoryTests(unittest.TestCase):
    def straight(self):
        m=RoadMemory();y=np.arange(3.5,7.01,.25)
        m.observe((y,np.full(len(y),1.8)),.9);m.predict(0.,4.,0.)
        return m

    def test_previously_seen_road_supplies_unseen_under_car_pose(self):
        m=self.straight();pose=m.local();self.assertIsNotNone(pose)
        self.assertAlmostEqual(pose[0],-1.8,places=8)
        self.assertAlmostEqual(pose[1],0.,places=8)

    def test_far_return_leg_cannot_overwrite_under_car_road(self):
        m=self.straight();before=m.local()
        y=np.arange(10.,20.,.5);m.observe((y,np.full(len(y),-5.)),.9)
        self.assertTrue(np.allclose(m.local()[2],before[2]))

    def test_discontinuous_new_branch_is_rejected(self):
        m=self.straight();before=m.local()
        y=np.arange(3.5,7.01,.25);m.observe((y,np.full(len(y),6.3)),.9)
        self.assertTrue(np.allclose(m.local()[2],before[2]))

    def test_circle_pose_survives_a_camera_blind_interval(self):
        for sign in (-1,1):
            m=RoadMemory();r=math.hypot(12.,1.64);y=np.arange(3.5,7.01,.2)
            x=sign*(12.-np.sqrt(r*r-(y+2.84)**2))
            m.observe((y,x),.9)
            steering=sign*math.atan(3.24/12.)/.4*30
            for _ in range(8):m.predict(*MotionPlanner.ego_motion(5.,steering,.1))
            pose=m.local();self.assertIsNotNone(pose)
            self.assertAlmostEqual(pose[0],0.,delta=.12)
            self.assertAlmostEqual(pose[1],sign*math.atan(1.64/12.),delta=.06)


if __name__=='__main__':unittest.main()
