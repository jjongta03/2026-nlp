import unittest

from corridor_planner import LaneCentrePassingPlanner, LowLightPassingPlanner, RoadCorridorPlanner
from driving import CameraDriver


class PlannerSelectionTests(unittest.TestCase):
    def test_only_use_lane_centres_if_two_tyre_margins_fit(self):
        for width, expected in ((None, RoadCorridorPlanner), (4., RoadCorridorPlanner),
                                (4.5, LaneCentrePassingPlanner)):
            with self.subTest(width=width):
                driver = CameraDriver(use_detector=False)
                driver.corner_lane_width = width
                driver.select_passing_planner()
                self.assertIsInstance(driver.planner, expected)

    def test_low_light_reduces_braking_and_lateral_acceleration_budgets(self):
        driver = CameraDriver(use_detector=False)
        driver.corner_lane_width, driver.is_night = 4.5, True
        driver.select_passing_planner()
        self.assertIsInstance(driver.planner, LowLightPassingPlanner)
        self.assertLess(driver.planner.BRAKING, LaneCentrePassingPlanner.BRAKING)
        driver.planner.speed = 20.
        self.assertGreaterEqual(driver.planner.duration_for(3.), 1.25)

    def test_late_width_observation_does_not_discard_active_tracks(self):
        driver = CameraDriver(use_detector=False)
        planner = driver.planner
        planner.initialized = True
        driver.corner_lane_width = 4.5
        driver.select_passing_planner()
        self.assertIs(driver.planner, planner)
