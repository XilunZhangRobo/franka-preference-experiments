import tempfile
import unittest
from pathlib import Path

import numpy as np

from visual_prefs.cartesian_pilot import Table, calibration, orientation, validate


class CartesianControlTests(unittest.TestCase):
    def test_free_numeric_action_and_stop(self):
        validate({"waypoints": [[12.3, -87.4, 66, 15, -13, 22.5, 35]], "done": False})
        validate({"waypoints": [], "done": True})
        for invalid in (
            {"choice": "B", "waypoints": [], "done": True},
            {"waypoints": [[0, 0, 40, 0, 0, 0, float("nan")]], "done": False},
            {"waypoints": [[400, 0, 40, 0, 0, 0, 30]], "done": False},
        ):
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_six_axis_target_and_aperture(self):
        env = Table()
        target = np.array([30, -120, 130, 14, -16, 38, 45])
        observed = env.move(target)
        np.testing.assert_allclose(observed[:3], target[:3], atol=2)
        np.testing.assert_allclose(orientation(observed[3:6]), orientation(target[3:6]), atol=0.012)
        self.assertAlmostEqual(observed[-1], target[-1], delta=0.5)

    def test_two_released_rigid_covers_hide_the_bands(self):
        with tempfile.TemporaryDirectory() as folder:
            calibration(Path(folder))
