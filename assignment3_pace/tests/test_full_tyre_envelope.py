import unittest
from lane_planner import LanePlanner

class FullTyreEnvelopeTests(unittest.TestCase):
    def test_ego_envelope_contains_actual_unmodified_full_steer_tyres(self):
        from Box2D.b2 import world
        from gymnasium.envs.box2d.car_dynamics import Car
        for steer in (-1.,0.,1.):
            w=world(gravity=(0,0));car=Car(w,0,0,0)
            try:
                for _ in range(80):
                    car.steer(steer);car.step(.02);w.Step(.02,180,60)
                extent=max(abs(car.hull.GetLocalPoint(wheel.GetWorldPoint(vertex))[0])
                    for wheel in car.wheels for vertex in wheel.fixtures[0].shape.vertices)
                self.assertGreaterEqual(LanePlanner.TYRE_HALF_WIDTH,extent)
                if steer:self.assertLess(LanePlanner.TYRE_HALF_WIDTH-extent,.02)
            finally:car.destroy()
