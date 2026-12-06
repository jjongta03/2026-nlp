import unittest
from pathlib import Path
import cv2
import numpy as np
from driving import CameraDriver
from motion_planner import MotionPlanner

class ClearanceEvidenceTests(unittest.TestCase):
    def test_tall_cropped_body_is_fit_in_3d_instead_of_dragged_into_ego_path(self):
        d=CameraDriver(use_detector=False)
        d.road=np.array([0.,.05,.7]);d.center=lambda y:.05*np.asarray(y)+.7
        d.planner.tracks=[dict(large_body_observed=True,missed=0.,box=(206,0,113,123))]
        d._detections=[dict(class_id=0,score=.96,box=[206.,0.,319.,123.])]
        obs=d.learned_obstacles(np.zeros((180,320,3),np.uint8))
        self.assertEqual(len(obs),1)
        self.assertTrue(obs[0]['body_range'])
        self.assertGreater(obs[0]['x'],3.1)

    def test_current_near_inner_edge_corrects_a_side_track_drifting_outward(self):
        for direction in (-1,1):
            p=MotionPlanner()
            p.tracks=[dict(id=1,kind='car',x=direction*3.24,y=2.34,width=2.4,physical_width=2.1,length=5.,
                velocity=2.,lateral_velocity=0.,age=10.,missed=0.,hits=100,
                box=(189 if direction>0 else 2,0,129,168),appearance_confirmed=True)]
            o=dict(kind='car',x=direction*1.37,y=2.58,width=1.88,physical_width=2.1,length=5.,
                box=p.tracks[0]['box'],range_censored=True,appearance_confirmed=True,score=.98)
            result=p.track([o],0.,0.,.04,lambda y:0.)
            self.assertEqual(len(result),1)
            self.assertLess(abs(result[0]['x']),2.1)

    def test_receded_vertically_resolved_box_cannot_keep_stale_near_range(self):
        p=MotionPlanner()
        p.tracks=[dict(id=1,kind='car',x=6.4,y=2.4,width=2.5,physical_width=2.7,length=9.5,
          velocity=.69,lateral_velocity=0.,age=10.,missed=0.,hits=280,
          box=(277,33,42,55),appearance_confirmed=True)]
        o=dict(kind='car',x=8.25,y=11.24,width=2.54,physical_width=2.7,length=9.5,
          box=(277,33,42,55),range_censored=True,appearance_confirmed=True)
        p.track([o],0.,30.,.04,lambda y:.8)
        self.assertEqual(len(p.tracks),2)
        self.assertGreater(p.tracks[0]['missed'],0.)
        self.assertAlmostEqual(p.tracks[1]['y'],11.24)

    def test_near_clipped_same_vehicle_still_matches(self):
        p=MotionPlanner()
        p.tracks=[dict(id=1,kind='car',x=2.4,y=2.4,width=2.5,physical_width=2.7,length=9.5,
          velocity=.69,lateral_velocity=0.,age=10.,missed=0.,hits=280,box=(277,33,42,55))]
        o=dict(kind='car',x=2.6,y=3.5,width=2.54,physical_width=2.7,length=9.5,
          box=(277,33,42,55),range_censored=True)
        p.track([o],0.,30.,.04,lambda y:0.)
        self.assertEqual(len(p.tracks),1)
        self.assertEqual(p.tracks[0]['missed'],0.)

    def test_empty_cloudy_terrain_cannot_remain_a_vehicle(self):
        rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer((Path(__file__).parent/'fixtures/cloudy_grass_false_car.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        d=CameraDriver(use_detector=False)
        self.assertEqual(d.confirm_edge_vehicles(rgb,[dict(class_id=0,score=.99,box=[0,40,320,127])]),[])
