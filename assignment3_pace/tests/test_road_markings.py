import unittest
from pathlib import Path
import cv2
import numpy as np
from driving import CameraDriver
from road_markings import centre_paint,marking_pose

class CentreMarkingTests(unittest.TestCase):
    def test_metric_clearance_rejects_boundary_paint_on_a_curve(self):
        xs=np.arange(-10.,16.,.12);ys=np.arange(3.,18.,.5);x,y=np.meshgrid(xs,ys)
        radius=np.hypot(x-20.,y);free=(abs(radius-20.)<4.3).astype(np.uint8)
        paint=(abs(radius-20.)<.14)|(abs(radius-15.7)<.14)|(abs(radius-24.3)<.14)
        rows,width=centre_paint(paint,free,xs,ys)
        self.assertIsNotNone(rows);yy,xx=rows
        self.assertLess(np.median(abs(np.hypot(xx-20.,yy)-20.)),.2)
        self.assertIsNotNone(width);self.assertLess(abs(width-4.3),.6)

    def test_missing_paint_is_unknown_instead_of_a_guessed_lane(self):
        xs=np.arange(-10.,10.,.12);ys=np.arange(3.,25.,.5)
        self.assertEqual(centre_paint(np.zeros((len(ys),len(xs)),bool),np.ones((len(ys),len(xs)),np.uint8),xs,ys),(None,None))

    def camera(self,name,prior):
        d=CameraDriver(use_detector=True,detector_mode='confirmed')
        d.road=np.array(prior);d.path_y=np.arange(3.,20.,.5);d.path_x=np.polyval(d.road,d.path_y)
        d.road_initialized=True
        data=np.fromfile(Path(__file__).parent/'fixtures'/name,np.uint8)
        rgb=cv2.cvtColor(cv2.imdecode(data,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        d.perceive(rgb);return d

    def test_reported_outer_motorcycle_is_outside_measured_centre_paint(self):
        d=self.camera('curve_outer_motorcycle.png',[-.02679,-.05876,2.9528])
        self.assertIsNotNone(d.trusted_markings)
        yy,xx=d.trusted_markings;side,_,_=marking_pose(yy,xx,[[-5.3528,13.0901]])
        self.assertGreater(side[0],1.)

    def test_reported_real_corner_front_stays_in_its_lane(self):
        d=self.camera('curve_real_front.png',[-.03,-.1,2.5])
        self.assertIsNotNone(d.trusted_markings)
        yy,xx=d.trusted_markings;side,_,_=marking_pose(yy,xx,[[-5.0934,7.1474]])
        self.assertLess(side[0],-1.)

    def test_reported_far_outer_vehicle_uses_visible_centreline_beyond28m(self):
        d=self.camera('curve_far_outer_vehicle.png',[.0065335,.005382,2.7820])
        self.assertIsNotNone(d.trusted_markings)
        yy,xx=d.trusted_markings;self.assertGreater(yy[-1],30.)
        side,_,_=marking_pose(yy,xx,[[2.72274,33.86164]])
        self.assertGreater(side[0],1.)
