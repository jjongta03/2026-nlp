"""Check the short passing trajectories using actual tracked bodies."""
import unittest
from unittest.mock import patch

import numpy as np

from corridor_planner import RoadCorridorPlanner


def car(identity, x, y, length):
    return dict(id=identity, x=x, y=y, width=2.7, physical_width=2.7,
                length=length, velocity=2., kind='car', hits=12, missed=0.,
                lateral_velocity=0.)


def plan(ego, tracks):
    planner = RoadCorridorPlanner()
    planner.tracks = tracks

    def straight(y):
        return np.zeros_like(np.asarray(y), dtype=float)

    with patch.object(planner, 'track', return_value=tracks):
        planner.update([], 16., 0., .04, lambda y: straight(y) - ego,
                       straight, straight, 4.3, 1., visible_horizon=70.)
    return planner


class PassingClearanceTests(unittest.TestCase):
    def test_wait_until_rear_clears_adjacent_truck_on_either_side(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                ahead = car(1, 0., 17., 5.)
                alongside = car(2, -3.6 * direction, 1., 9.5)
                result = plan(2. * direction, [ahead, alongside])
                self.assertGreater(result.reference(.6) * direction, 1.6)

    def test_completed_pass_releases_road_for_next_overtake(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                ahead = car(1, 0., 17., 5.)
                behind = car(2, -3.6 * direction, -22., 9.5)
                result = plan(2. * direction, [ahead, behind])
                self.assertLess(result.target * direction, 0.)
