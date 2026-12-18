import importlib.util
import math
import unittest
from pathlib import Path

p = Path(__file__).resolve().parents[1] / 'scripts/rack_pose/placement_geometry.py'
spec = importlib.util.spec_from_file_location('placement_geometry', p)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.data = {'frame_id': 'example',
                     'left': {'endpoint_a_m': [0, -0.6, .66], 'endpoint_b_m': [1, -0.6, .66], 'surface_normal': [0, 0, 1]},
                     'right': {'endpoint_a_m': [0, .6, .66], 'endpoint_b_m': [1, .6, .66], 'surface_normal': [0, 0, 3]}}

    def test_midpoint_and_rod_radius(self):
        out = module.candidate(self.data, .032)
        self.assertEqual(out['target']['left']['surface_midpoint_m'], (.5, -.6, .66))
        self.assertAlmostEqual(out['rod_center_m'][2], .676)
        self.assertEqual(out['rod_axis_left_to_right'], (0, 1, 0))
        self.assertAlmostEqual(out['support_spacing_m'], 1.2)

    def test_reject_degenerate_or_nonfinite_input(self):
        self.data['left']['endpoint_b_m'] = self.data['left']['endpoint_a_m']
        with self.assertRaises(ValueError):
            module.candidate(self.data, .032)
        self.data['left']['endpoint_b_m'] = [1, -.6, .66]
        self.data['left']['surface_normal'] = [0, 0, 0]
        with self.assertRaises(ValueError):
            module.candidate(self.data, .032)
        with self.assertRaises(ValueError):
            module.candidate(self.data, math.nan)


if __name__ == '__main__':
    unittest.main()
