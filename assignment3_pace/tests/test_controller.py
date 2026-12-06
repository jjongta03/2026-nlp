"""Protocol and perception regressions, independent of simulator internals."""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import controller
from driving import CameraDriver


class ControllerTests(unittest.TestCase):
    def setUp(self):
        # These fixtures lock down the independent colour-perception fallback.
        setting = patch.dict(os.environ, {'ASSIGNMENT3_USE_DETECTOR':'0'})
        setting.start()
        self.addCleanup(setting.stop)

    def image(self, weather='clear'):
        image = cv2.imdecode(np.frombuffer((ROOT/'tests'/'fixtures'/f'{weather}.png').read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(image)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def packet(self, image):
        return json.dumps(dict(rgb=base64.b64encode(image.tobytes()).decode(),
                               step=0, time=0., speed_kmh=0., steering_deg=0.))+'\n'

    def run_controller(self, text):
        return subprocess.run([sys.executable, '-u', str(ROOT/'controller.py')],
                              input=text, text=True, capture_output=True, timeout=15, cwd=ROOT)

    def test_stdout_protocol_without_local_metrics(self):
        result = self.run_controller(self.packet(self.image()))
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 1)
        steer, speed = json.loads(lines[0])
        self.assertTrue(-30 <= steer <= 30)
        self.assertTrue(0 <= speed <= 100)

    def test_metrics_do_not_change_commands_or_print_to_stdout(self):
        image = self.image()
        commands = []
        for metrics in (None, dict(progress=99, lane_reward=0, collision_count=100, traffic_violations=30)):
            controller.driver = CameraDriver()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                commands.append(controller.control(image, 20, 0, metrics))
            self.assertEqual(output.getvalue(), '')
        self.assertEqual(commands[0], commands[1])

    def test_weather_frames_have_finite_bounded_commands(self):
        for weather in ('clear', 'cloudy', 'sunset', 'night'):
            with self.subTest(weather=weather):
                driver = CameraDriver()
                command = driver.control(self.image(weather), 25., 5., dt=.06)
                self.assertTrue(np.isfinite(command).all())
                self.assertTrue(-30 <= command[0] <= 30 and 0 <= command[1] <= 100)
                self.assertGreater(driver.diagnostics['confidence'], .5)

    def test_bus_is_detected_before_its_wheels_reach_image_roi(self):
        driver = CameraDriver()
        driver.control(self.image(), 0, 0)
        self.assertTrue(any(o['width'] > 2 and o['y'] < 20 for o in driver.obstacles))
        obstacle=min((t for t in driver.planner.tracks if t['width']>2 and t['y']<20),key=lambda t:t['y'])
        lateral=next(t['road_lateral_m'] for t in driver.planner.info['tracks'] if t['id']==obstacle['id'])
        self.assertGreater(abs(driver.planner.target-lateral),driver.planner.TYRE_HALF_WIDTH+obstacle.get('physical_width',obstacle['width'])/2+.15)
        self.assertAlmostEqual(abs(driver.diagnostics['desired_offset']),abs(driver.planner.cruise_offset))

    def test_target_lane_alone_does_not_release_braking(self):
        driver=CameraDriver(race_mode=False)
        driver.offset=-2.
        command=driver.control(self.image(),25.,0.)
        self.assertLess(command[1],100.)
        protection=[p for p in driver.planner.info['speed_limits'] if p['reason']=='immediate_path_braking']
        self.assertTrue(protection)
        limited=min(protection,key=lambda p:p['speed_kmh'])
        tracked=next(t for t in driver.planner.tracks if t['id']==limited['track'])
        relative=max(0.,command[1]/3.6-tracked['velocity'])
        needed=relative*.2+relative*relative/10.+.7
        self.assertLessEqual(needed,max(0.,tracked['y']-2.)+.01)
        self.assertIsNotNone(driver.diagnostics['planner']['ttc_s'])

    def test_bright_streetlight_does_not_turn_shadow_grass_into_nearby_cars(self):
        driver = CameraDriver()
        command = driver.control(self.image('night_lit'), 0, 0)
        self.assertTrue(driver.is_night)
        self.assertFalse(any(o['y'] < 5 and o['width'] > 1.5 for o in driver.obstacles))
        self.assertGreater(command[1], 5)

    def test_near_motorcycle_remains_detected_at_bottom_image_border(self):
        driver = CameraDriver()
        driver.control(self.image('sunset'), 0, 0)
        command = driver.control(self.image('near_motorcycle'), 5, 0)
        self.assertTrue(any(o['y'] < 4 and o['width'] > .4 for o in driver.obstacles))
        self.assertLessEqual(command[1], 8)

    def test_suv_window_does_not_get_projected_to_distant_ground(self):
        driver=CameraDriver()
        driver.control(self.image(),0,0)
        command=driver.control(self.image('near_suv'),20,0)
        right_suv=[o for o in driver.obstacles if o['box'][0]>240 and o['box'][3]>30]
        self.assertTrue(right_suv)
        self.assertLess(min(o['y'] for o in right_suv),2.5)
        self.assertLess(command[1],5.)

    def test_sunset_illumination_does_not_use_cloudy_material_palette(self):
        driver=CameraDriver()
        driver.control(self.image('sunset'),0,0)
        red=np.array([220.,60.,45.])
        grey=red@np.array([.299,.587,.114])
        observed=(grey+(red-grey)*.9)*np.array([1.05,.78,.58])
        self.assertEqual(driver.material(observed/driver.base)[1],'sport')




    def straight_scene(self,driver,obstacles=()):
        def perceive(_):
            driver.obstacles=list(obstacles)
            return 1.,False,False,None
        driver.perceive=perceive
        return np.zeros((180,320,3),np.uint8)

    def centred_fast_scene(self,driver,obstacles=()):
        driver.road=np.array([0.,0.,-2.15])
        driver.path_y=np.array([3.,120.]);driver.path_x=np.array([-2.15,-2.15])
        p=driver.planner;p.initialized=True;p.lane=p.source_lane=1
        p.target=p.start_offset=p.offset=2.15;p.elapsed=5.;p.duration=1.;p.lane_age=5.
        return self.straight_scene(driver,obstacles)

    def test_long_clear_centred_straight_requests_the_100_kmh_ceiling(self):
        driver=CameraDriver(use_detector=False)
        rgb=self.centred_fast_scene(driver)
        command=driver.control(rgb,80.,0.,dt=.06)
        self.assertAlmostEqual(command[0],0.)
        self.assertEqual(command[1],100.)

    def test_adjacent_lane_car_does_not_reduce_clear_straight_command(self):
        driver=CameraDriver(use_detector=False)
        obj=dict(x=-4.3,y=8.,width=2.1,physical_width=2.1,length=5.,kind='car',box=(10,60,30,30))
        rgb=self.centred_fast_scene(driver,[obj])
        command=driver.control(rgb,80.,0.,dt=.06)
        self.assertEqual(command[1],100.)
        self.assertEqual(driver.planner.info['speed_limits'],[])

    def test_outward_lane_drift_is_corrected_without_a_side_vehicle_penalty(self):
        driver=CameraDriver(use_detector=False)
        rgb=self.centred_fast_scene(driver)
        driver.road=np.array([0.,-.1,-2.6])
        driver.path_x=-2.6-.1*driver.path_y
        command=driver.control(rgb,80.,0.,dt=.06)
        self.assertLess(command[0],0.)
        self.assertLess(command[1],30.)
        self.assertEqual(driver.planner.info['speed_limits'],[])

    def test_nearby_marker_identity_jump_does_not_move_the_road_by_one_lane(self):
        driver=CameraDriver(use_detector=False);driver.road_initialized=True
        driver.path_y=np.array([3.,40.]);driver.path_x=np.array([-2.15,-2.15])
        ys=np.arange(3.,25.,.5);measured=np.full_like(ys,-2.15+4.3)
        result=driver.associate_road_centres(ys,measured,25.)
        self.assertLess(np.max(np.abs(result+2.15)),.01)

    def test_new_road_beyond_previous_visibility_is_not_frozen_to_a_prior(self):
        driver=CameraDriver(use_detector=False);driver.road_initialized=True
        driver.path_y=np.array([3.,10.]);driver.path_x=np.zeros(2)
        ys=np.arange(12.,25.,.5);measured=.02*ys*ys
        np.testing.assert_allclose(driver.associate_road_centres(ys,measured),measured)

    def test_small_near_road_innovations_are_smoothed_in_the_correct_direction(self):
        driver=CameraDriver(use_detector=False);driver.road_initialized=True
        driver.path_y=np.array([3.,40.]);driver.path_x=np.zeros(2)
        ys=np.arange(3.,12.,.5)
        result=driver.associate_road_centres(ys,np.full_like(ys,.4))
        self.assertTrue((result>0).all());self.assertTrue((result<.4).all())

    def test_grass_boundary_displacement_is_not_erased_as_a_paint_identity_jump(self):
        driver=CameraDriver(use_detector=False);driver.road_initialized=True
        driver.path_y=np.array([3.,40.]);driver.path_x=np.zeros(2)
        ys=np.arange(3.,12.,.5)
        result=driver.associate_road_centres(ys,np.full_like(ys,4.3))
        self.assertEqual(driver.road_mode_shift,0.)
        self.assertTrue((result>.5).all())

    def test_impossible_near_hairpin_fit_uses_the_visible_tangent(self):
        ys=np.arange(3.,16.,.5);cs=.25*ys*ys-2.5*ys
        coeff,uncertain=CameraDriver.fit_road_curve(ys,cs)
        self.assertTrue(uncertain)
        self.assertEqual(coeff[0],0.)

    def test_plausible_curve_is_not_flattened(self):
        ys=np.arange(3.,16.,.5);cs=.015*ys*ys+.1*ys-2.
        coeff,uncertain=CameraDriver.fit_road_curve(ys,cs)
        self.assertFalse(uncertain)
        np.testing.assert_allclose(coeff,[.015,.1,-2.],atol=1e-10)

    def test_near_steering_path_and_lane_pose_use_the_same_observed_curve(self):
        driver=CameraDriver(use_detector=False)
        driver.perceive(self.image())
        near=np.arange(max(3.,driver.path_y[0]),12.1,.5)
        np.testing.assert_allclose(driver.center(near),np.polyval(driver.road,near),atol=.01)

    def test_predicted_points_behind_camera_do_not_distort_the_forward_curve(self):
        ys=np.arange(-4.,16.,.5);cs=.015*ys*ys+.1*ys-2.
        cs[ys<3.]=100.
        coeff,uncertain=CameraDriver.fit_road_curve(ys,cs)
        self.assertFalse(uncertain)
        np.testing.assert_allclose(coeff,[.015,.1,-2.],atol=1e-10)


    def test_close_large_vehicle_takes_precedence_after_passing_bike(self):
        driver=CameraDriver()
        image=self.straight_scene(driver,[dict(x=-2.,y=8.,center_y=11.4,
            width=2.35,length=6.8,yaw=0.,kind='car',material='truck',box=(60,30,80,50))])
        driver.pass_remaining=3.
        driver.pass_offset=-2.
        driver.pass_kind='bike'
        for _ in range(3):
            command=driver.control(image,24,0,dt=.06)
        self.assertGreaterEqual(driver.pass_offset,0.)
        self.assertGreaterEqual(driver.diagnostics['desired_offset'],0.)
        if abs(driver.pass_offset)<.01:self.assertLess(command[1],24.)


    def test_empty_input_exits_cleanly(self):
        result = self.run_controller('')
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')

    def test_malformed_input_fails_without_control_output(self):
        for bad in ('not json\n', '{"rgb":"bad"}\n'):
            result = self.run_controller(bad)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')

    def test_nonfinite_input_fails(self):
        packet = json.loads(self.packet(self.image()))
        packet['speed_kmh'] = float('nan')
        result = self.run_controller(json.dumps(packet)+'\n')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')


if __name__ == '__main__':
    unittest.main()
