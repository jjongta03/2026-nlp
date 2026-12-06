import unittest
import numpy as np
from motion_planner import MotionPlanner


class MotionPoseGateTests(unittest.TestCase):
    def test_fitted_body_uses_its_centre_for_camera_frame_transport(self):
        import math
        p=MotionPlanner();p.next_id=2
        t=dict(id=1,x=0.,y=6.6,body_center_y=10.,body_yaw=0.,pose_length=6.8,pose_width=2.35,
               body_range=True,width=2.35,physical_width=2.35,length=6.8,kind='car',
               velocity=0.,age=1.,missed=0.,hits=20,box=(120,40,60,80))
        p.tracks=[t]
        dx,dy,yaw=p.ego_motion(10.,20.,.1)
        p.track([],10.,20.,.1,lambda y:0.)
        self.assertAlmostEqual(t['x'],-dx*math.cos(yaw)-(11.2-dy)*math.sin(yaw),places=6)
        self.assertAlmostEqual(t['body_center_y'],-dx*math.sin(yaw)+(11.2-dy)*math.cos(yaw)-1.2,places=6)
        self.assertAlmostEqual(t['body_yaw'],-yaw)

    def tracked(self):
        p=MotionPlanner()
        p.tracks=[dict(id=1,x=-3.6,y=3.,width=1.15,physical_width=1.15,length=2.2,
            velocity=1.7,age=1.,missed=0.,hits=20,kind='bike',body_range=True,
            box=(0,60,50,100),credible_body_pose=True,lateral_velocity=0.)]
        p.next_id=2
        return p

    def observation(self,x,y,box=(0,60,50,100)):
        return dict(x=x,y=y,width=1.15,physical_width=1.15,length=2.2,kind='bike',
            body_range=True,range_censored=False,position_margin=.65,box=box,material='learned_motorcycle')

    def test_edge_fragment_cannot_teleport_a_known_side_bike_in_front(self):
        p=self.tracked()
        result=p.track([self.observation(-1.,.5)],0.,0.,.02,lambda y:0.)
        self.assertEqual(len(result),1);t=result[0]
        self.assertTrue(t['pose_rejected']);self.assertFalse(t['body_range'])
        self.assertAlmostEqual(t['x'],-3.6);self.assertAlmostEqual(t['y'],3.+1.7*.02)
        self.assertEqual(t['missed'],0.);self.assertEqual(t['id'],1)

    def test_gradual_clipped_cut_in_motion_still_updates_position(self):
        p=self.tracked();p.tracks[0]['velocity']=0.
        for i in range(1,7):
            result=p.track([self.observation(-3.6+.06*i,3.)],0.,0.,.06,lambda y:0.)
            self.assertFalse(result[0]['pose_rejected'])
        self.assertGreater(result[0]['x'],-3.4)
        self.assertGreater(result[0]['lateral_velocity'],.2)

    def test_unknown_clipped_vehicle_keeps_original_near_detection(self):
        p=MotionPlanner()
        result=p.track([self.observation(-1.,.5)],0.,0.,.02,lambda y:0.)
        self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0]['x'],-1.)
        self.assertAlmostEqual(result[0]['y'],.5)
        self.assertTrue(result[0]['body_range'])

    def test_new_large_occluding_body_is_not_discarded_as_old_pose_noise(self):
        p=self.tracked()
        result=p.track([self.observation(-1.,.5,box=(0,0,150,180))],0.,0.,.02,lambda y:0.)
        self.assertEqual(len(result),1)
        self.assertFalse(result[0]['pose_rejected']);self.assertFalse(result[0]['credible_body_pose'])
        self.assertGreater(result[0]['x'],-2.)
        self.assertTrue(result[0]['body_range'])
