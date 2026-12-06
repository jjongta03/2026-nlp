import unittest

import numpy as np

from road_markings import row_runs


class RowRunTests(unittest.TestCase):
    def test_empty_full_split_and_touching_image_boundaries(self):
        mask = np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1],
                         [1, 0, 1, 1, 0], [0, 1, 0, 0, 1]], dtype=bool)
        self.assertEqual(row_runs(mask), [[], [(0, 5)], [(0, 1), (2, 4)],
                                          [(1, 2), (4, 5)]])

    def test_reconstructs_each_foreground_pixel_in_each_row(self):
        src = np.random.default_rng(3).random((90, 310)) > .75
        result = np.zeros_like(src)
        for i, intervals in enumerate(row_runs(src)):
            for start, end in intervals:
                result[i, start:end] = True
        np.testing.assert_array_equal(src, result)
