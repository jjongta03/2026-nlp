"""Real rendered-scene regressions for monocular part-height fitting."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vehicle_geometry import fit_vehicle


class VehicleGeometryTests(unittest.TestCase):
    def test_full_sport_bike_box_agrees_with_recorded_near_vehicle(self):
        # Independent rendered observation: centre x=2.47, y=5.44m.
        result=fit_vehicle((219,72,59,49),'full_sport',-.1)
        self.assertIsNotNone(result)
        self.assertLess(abs(result['x']-2.47),.4)
        self.assertLess(abs(result['center_y']-5.44),.5)
        self.assertLess(result['y'],result['center_y'])

    def test_clipped_suv_pose_agrees_with_recorded_scene(self):
        # Recorded RGB box; simulator audit (not runtime input) measured the
        # SUV centre at x=2.64m,y=3.61m and yaw-right=0.218rad.
        result=fit_vehicle((257,53,63,47),'glass',.2)
        self.assertIsNotNone(result)
        self.assertLess(abs(result['x']-2.64),.8)
        self.assertLess(abs(result['center_y']-3.61),.8)
        self.assertLess(result['y'],2.5)

    def test_angled_vehicle_includes_corner_sweep(self):
        result=fit_vehicle((257,53,63,47),'glass',.2)
        self.assertGreater(result['width'],2.5)
        self.assertGreater(result['width'],result['physical_width'])
        self.assertTrue(all(math.isfinite(result[k]) for k in ('x','y','center_y','yaw','width')))

    def test_unknown_material_uses_caller_fallback(self):
        self.assertIsNone(fit_vehicle((100,60,30,20),'unknown'))

    def test_wide_delivery_box_keeps_full_bike_height(self):
        # Real side view, audited at x=4.12m,y=6.39m. The frame below the
        # delivery box is also green; aspect ratio alone cannot isolate cargo.
        result=fit_vehicle((265,71,49,32),'delivery',0.)
        self.assertLess(abs(result['center_y']-6.39),1.)
        self.assertGreater(result['x'],3.5)


if __name__=='__main__':
    unittest.main()
