"""Copied into isolated candidates; no privileged state enters these checks."""
from pathlib import Path
import sys,math,unittest
from unittest.mock import patch
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from driving import CameraDriver
from lane_planner import LanePlanner
from motion_planner import MotionPlanner
from vehicle_geometry import fit_vehicle,DIMENSIONS

class RevisionRegressionTests(unittest.TestCase):
    def test_full_frame_grass_cannot_establish_a_car(self):
        im=cv2.imdecode(np.frombuffer((ROOT/'tests/fixtures/full_frame_grass_false_car.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        d=CameraDriver(use_detector=False)
        self.assertEqual(d.confirm_edge_vehicles(rgb,[dict(class_id=0,score=.99,box=[0,0,320,180])]),[])

    def test_full_frame_real_vehicle_colour_is_not_rejected_as_grass(self):
        d=CameraDriver(use_detector=False);rgb=np.full((180,320,3),[225,160,55],np.uint8)
        boxes=[dict(class_id=0,score=.99,box=[0,0,320,180])]
        self.assertEqual(d.confirm_edge_vehicles(rgb,boxes),boxes)

    def test_rotated_full_body_rear_contains_every_rectangle_corner(self):
        fit=fit_vehicle((0,70,26,64),'full_delivery',-1.)
        self.assertIsNotNone(fit)
        w,length,_=DIMENSIONS['full_delivery'];a=fit['yaw']
        corners=[fit['center_y']-math.sin(a)*x+math.cos(a)*y for x in [-w/2,w/2] for y in [-length/2,length/2]]
        self.assertAlmostEqual(fit['y'],max(.35,min(corners)),places=7)

