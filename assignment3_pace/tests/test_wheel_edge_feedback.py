import unittest
from road_pose import wheel_edge_feedback


class WheelEdgeFeedbackTests(unittest.TestCase):
    def test_centred_lane_does_not_receive_a_correction(self):
        self.assertEqual(wheel_edge_feedback(2.15,0.,4.3),0.)

    def test_left_and_right_wheel_risk_steer_toward_road_centre(self):
        self.assertGreater(wheel_edge_feedback(-2.9,-.45,4.3),0.)
        self.assertLess(wheel_edge_feedback(2.9,.45,4.3),0.)

    def test_correction_is_small_and_mirrored(self):
        left=wheel_edge_feedback(-3.4,-.5,4.3)
        right=wheel_edge_feedback(3.4,.5,4.3)
        self.assertAlmostEqual(left,-right);self.assertLessEqual(abs(left),3.)

    def test_heading_alone_cannot_push_a_centred_car_across_shared_line(self):
        self.assertEqual(wheel_edge_feedback(2.15,.6,4.3),0.)


if __name__=='__main__':unittest.main()
