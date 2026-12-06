import math
import unittest
import numpy as np
from road_pose import CornerLine,observed_bend
from motion_planner import MotionPlanner


class LaneEnvelopeTests(unittest.TestCase):
    def test_sharper_opposite_turn_is_prepared_after_a_gentle_bend(self):
        line=CornerLine()
        curve=lambda y:np.where(np.asarray(y)<12.,.03,-.09)
        heading=lambda y:.03*min(float(y),12.)-.09*max(0.,float(y)-12.)
        for _ in range(20):line.update(curve,heading,4.5,-1,7.,.06,.9,False)
        self.assertEqual(line.phase,'entry');self.assertEqual(line.sign,-1)
        self.assertGreater(line.bias,.2)

    def test_dashed_paint_gap_does_not_cancel_a_confirmed_entry(self):
        line=CornerLine();curve=lambda y:np.where(np.asarray(y)<12.,.003,-.06)
        heading=lambda y:-max(0.,float(y)-10.)*.04
        for _ in range(8):line.update(curve,heading,4.5,-1,7.,.06,.9,False)
        before=line.bias
        for _ in range(3):line.update(lambda y:np.asarray(y)*0,lambda y:0.,4.5,-1,7.,.06,.2,False,near_observed=False)
        self.assertEqual(line.phase,'entry');self.assertGreater(line.bias,before)

    def test_left_and_right_approach_move_to_outside_without_leaving_lane(self):
        for sign in (-1,1):
            line=CornerLine();curve=lambda y:sign*np.where(np.asarray(y)<12.,.003,.06)
            heading=lambda y:sign*max(0.,float(y)-10.)*.04
            for _ in range(20):line.update(curve,heading,4.5,sign,8.,.06,.9,False)
            self.assertEqual(line.phase,'entry');self.assertLess(line.bias*sign,-.2)
            self.assertGreater(sign*(sign*2.25+line.bias),1.9)

    def test_no_entry_shift_when_yawed_body_uses_lane_clearance(self):
        line=CornerLine()
        shift=line.update(lambda y:np.where(np.asarray(y)<12.,.003,.06),lambda y:max(0.,float(y)-10.)*.04,3.6,1,8.,.06,.9,False,1.7)
        self.assertEqual(shift,0.)

    def test_constant_curve_is_not_mistaken_for_an_upcoming_corner(self):
        line=CornerLine()
        for _ in range(20):line.update(lambda y:np.asarray(y)*0+.06,lambda y:y*.06,4.5,1,8.,.06,.9,False)
        self.assertEqual(line.bias,0.)

    def test_fresh_paint_separates_straight_approach_from_turn(self):
        y=np.arange(3.5,38.,.5);x=-.03*np.maximum(0.,y-12.)**2
        curve,heading=observed_bend((y,x),lambda y:np.asarray(y)*0-.06,lambda y:-.06*y)
        self.assertLess(abs(float(curve(6.))),.005);self.assertLess(float(curve(18.)),-.025)

