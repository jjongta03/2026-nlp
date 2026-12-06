"""Runtime preprocessing and suppression regressions without simulator imports."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detector import VehicleDetector, MODEL_PATH


class DetectorTests(unittest.TestCase):
    def test_rgb_channels_and_exact_letterbox(self):
        rgb = np.zeros((180,320,3), np.uint8)
        rgb[:,:,0] = 255
        tensor = VehicleDetector.preprocess(rgb)
        self.assertEqual(tensor.shape, (1,3,224,384))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(tensor.flags.c_contiguous)
        np.testing.assert_allclose(tensor[0,:,0,0], 114/255)
        np.testing.assert_array_equal(tensor[0,:,100,100], [1,0,0])

    def test_reject_wrong_image_shape_and_type(self):
        for image in (np.zeros((320,180,3),np.uint8), np.zeros((180,320,3),np.float32)):
            with self.assertRaises(ValueError): VehicleDetector.preprocess(image)

    def test_class_aware_nms_and_inverse_letterbox(self):
        # Two overlapping cars merge; a colocated motorcycle remains separate.
        output = np.array([[[120,121,120], [64,65,64], [48,48,48], [24,24,24],
                            [.9,.7,.1], [.1,.1,.8]]], dtype=np.float32)
        detections = VehicleDetector.decode(output)
        self.assertEqual([d['class_id'] for d in detections], [0,1])
        np.testing.assert_allclose(detections[0]['box'], [80,40,120,60])

    def test_empty_and_corrupt_output(self):
        self.assertEqual(VehicleDetector.decode(np.zeros((1,6,4),np.float32)), [])
        for output in (np.zeros((1,84,100)), np.full((1,6,4),np.nan)):
            with self.assertRaises(ValueError): VehicleDetector.decode(output)

    def test_ground_projection_uses_whole_box_bottom(self):
        from driving import CameraDriver
        driver = CameraDriver(use_detector=False)
        class FakeDetector:
            def detect(self, rgb):
                return [dict(class_id=1,score=.9,box=[150,65,170,77])]
        driver.detector = FakeDetector()
        obstacles = driver.learned_obstacles(np.zeros((180,320,3),np.uint8))
        self.assertEqual(len(obstacles),1)
        self.assertEqual(obstacles[0]['kind'],'bike')
        self.assertAlmostEqual(obstacles[0]['y'],float(driver.ground(160,76)[1]))

    def test_first_seen_weak_edge_fragment_is_not_fitted_as_a_full_bike(self):
        from driving import CameraDriver
        driver=CameraDriver(use_detector=False)
        class FakeDetector:
            def detect(self,rgb):
                return [dict(class_id=1,score=.489,box=[0,113,29,179]),
                        dict(class_id=1,score=.323,box=[275,115,319,179]),
                        dict(class_id=1,score=.77,box=[0,88,76,179])]
        driver.detector=FakeDetector()
        self.assertEqual(driver.learned_obstacles(np.zeros((180,320,3),np.uint8)),[])

    def test_established_bike_survives_a_weak_cropped_detection(self):
        from driving import CameraDriver
        driver=CameraDriver(use_detector=False)
        driver.planner.tracks=[dict(kind='bike',hits=10,missed=0.,box=(0,100,40,79),appearance_confirmed=True)]
        class FakeDetector:
            def detect(self,rgb):
                return [dict(class_id=1,score=.489,box=[0,113,29,179])]
        driver.detector=FakeDetector()
        self.assertEqual(len(driver.learned_obstacles(np.zeros((180,320,3),np.uint8))),1)

    def test_recorded_road_edge_cannot_establish_a_bike_even_at_high_confidence(self):
        import cv2
        from driving import CameraDriver
        rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer((Path(__file__).parent/'fixtures/road_edge_false_bike.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        detections=[dict(class_id=1,score=.99,box=[0,88,76,179])]
        self.assertEqual(CameraDriver(use_detector=False).confirm_edge_vehicles(rgb,detections),[])

    def test_recorded_clipped_sport_bike_keeps_body_evidence(self):
        import cv2
        from driving import CameraDriver
        rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer((Path(__file__).parent/'fixtures/clipped_sport_bike.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        detections=[dict(class_id=1,score=.9,box=[254,91,319,179])]
        self.assertEqual(len(CameraDriver(use_detector=False).confirm_edge_vehicles(rgb,detections)),1)

    def test_truck_occlusion_cannot_extend_the_road_into_the_vehicle(self):
        import cv2
        from driving import CameraDriver
        rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer((Path(__file__).parent/'fixtures/truck_road_occlusion.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        driver=CameraDriver()
        driver.perceive(rgb)
        # Visible paint and grass bend left. The old free-space mask placed
        # the path >5m rightward, through the truck's hidden road boundary.
        self.assertLess(abs(float(driver.center(8.))),1.)
        self.assertLess(float(driver.center(12.)),0.)

    def test_low_first_seen_road_edge_cannot_establish_a_car(self):
        import cv2
        from driving import CameraDriver
        rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer((Path(__file__).parent/'fixtures/road_edge_false_car.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        detections=[dict(class_id=0,score=.99,box=[289,115,319,179])]
        self.assertEqual(CameraDriver(use_detector=False).confirm_edge_vehicles(rgb,detections),[])

    def test_previously_established_car_survives_lower_body_crop(self):
        from driving import CameraDriver
        driver=CameraDriver(use_detector=False)
        driver.planner.tracks=[dict(kind='car',hits=10,missed=0.,box=(275,90,45,89),appearance_confirmed=True)]
        detections=[dict(class_id=0,score=.6,box=[289,115,319,179])]
        self.assertEqual(len(driver.confirm_edge_vehicles(np.zeros((180,320,3),np.uint8),detections)),1)

    def test_perspective_width_does_not_hold_car_beside_clear_truck(self):
        from driving import CameraDriver
        driver = CameraDriver(use_detector=False)
        depth = 8*driver.cos+1.5*driver.sin
        u = 160+driver.focal*(-4)/depth
        v = 90+driver.focal*(1.5*driver.cos-8*driver.sin)/depth
        w = driver.focal*4.4/depth
        class FakeDetector:
            def detect(self, rgb):
                return [dict(class_id=0,score=.95,box=[u-w/2,20,u+w/2,v+1])]
        driver.detector = FakeDetector()
        rgb = np.zeros((180,320,3),np.uint8)
        driver.obstacles = driver.learned_obstacles(rgb)
        driver.perceive = lambda _: (1.,False,False,None)
        command = driver.control(rgb,20,0,dt=.06)
        self.assertGreater(command[1],20.)

    def test_fusion_replaces_bike_parts_and_retains_other_vehicles(self):
        from driving import CameraDriver
        truck = dict(kind='car',box=(200,30,50,60))
        old_bike = dict(kind='bike',box=(100,80,8,10))
        learned_bike = dict(kind='bike',box=(96,65,20,35))
        learned_car = dict(kind='car',box=(0,0,320,180))
        fused = CameraDriver.fuse_obstacles([truck,old_bike],[learned_bike,learned_car])
        self.assertEqual(fused,[truck,learned_bike])
        self.assertEqual(CameraDriver.fuse_obstacles([truck,old_bike],[]),[truck,old_bike])
        # A mistaken neural bike label must not erase a legacy car hazard.
        car_inside_bike_box = dict(kind='car',box=old_bike['box'])
        self.assertEqual(CameraDriver.fuse_obstacles([car_inside_bike_box],[learned_bike]),
                         [car_inside_bike_box,learned_bike])

    @unittest.skipUnless(MODEL_PATH.is_file(), 'trained ONNX not exported yet')
    def test_night_mode_keeps_daytime_commands_identical_to_legacy(self):
        import cv2
        from driving import CameraDriver
        def unexpected_inference(_):
            raise AssertionError('daytime mode called the neural detector')
        for weather in ('clear','cloudy','sunset'):
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer((ROOT/'tests/fixtures'/f'{weather}.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            driver = CameraDriver(use_detector=True,detector_mode='night')
            driver.detector.detect = unexpected_inference
            legacy = CameraDriver(use_detector=False)
            for _ in range(3):
                self.assertEqual(driver.control(rgb,20,2,dt=.06),legacy.control(rgb,20,2,dt=.06))

    @unittest.skipUnless(MODEL_PATH.is_file(), 'trained ONNX not exported yet')
    def test_real_model_produces_finite_rgb_only_commands(self):
        import cv2
        from driving import CameraDriver
        driver = CameraDriver(use_detector=True,detector_mode='full')
        for weather in ('clear','night','near_motorcycle'):
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer((ROOT/'tests/fixtures'/f'{weather}.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            command = driver.control(rgb,20,0,dt=.06)
            self.assertTrue(np.isfinite(command).all())
            self.assertTrue(-30 <= command[0] <= 30 and 0 <= command[1] <= 100)
            self.assertTrue(all(0 <= o['score'] <= 1 for o in driver.obstacles))

    @unittest.skipUnless(MODEL_PATH.is_file(), 'trained ONNX not exported yet')
    def test_learned_controller_protocol_without_local_metrics(self):
        import base64
        import cv2
        import json
        import os
        import subprocess
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer((ROOT/'tests/fixtures/night.png').read_bytes(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        packet = dict(rgb=base64.b64encode(rgb.tobytes()).decode(),time=0.,step=0,speed_kmh=20.,steering_deg=0.)
        result = subprocess.run([sys.executable,'-u',str(ROOT/'controller.py')],cwd=ROOT,
            env=dict(os.environ,ASSIGNMENT3_USE_DETECTOR='1',ASSIGNMENT3_DEVICE='cpu'),
            input=json.dumps(packet)+'\n',text=True,capture_output=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(len(result.stdout.splitlines()),1)
        command = json.loads(result.stdout)
        self.assertEqual(len(command),2)
        self.assertTrue(-30 <= command[0] <= 30 and 0 <= command[1] <= 100)


if __name__ == '__main__':
    unittest.main()
