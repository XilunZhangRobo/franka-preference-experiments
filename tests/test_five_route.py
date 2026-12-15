"""Camera and swept-footprint regressions for the free-route diagnostic."""

import unittest

import numpy as np

from visual_prefs.five_route import SIZE, TableCamera, decode, layout, score
from visual_prefs.playback import Playback


class RouteGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scene, _, cls.start, cls.end, cls.paper = layout("teach", 731)
        cls.cam = TableCamera(Playback(scene, 6))

    def test_optical_axis_and_recognizable_anchors(self):
        # Derive the center ray independently from the declared agent camera look point.
        eye = np.array((0.70, -0.82, 1.55))
        look = np.array((0.015, -0.022, 0.925))
        central = eye + (0.75 - eye[2]) / (look[2] - eye[2]) * (look - eye)
        self.assertTrue(np.allclose(self.cam.unproject(np.array(SIZE) / 2 - 0.5), central[:2]))
        self.assertTrue(np.allclose(self.cam.project(self.start), [390.213, 339.876], atol=0.001))
        self.assertTrue(np.allclose(self.cam.project(self.end), [220.353, 288.281], atol=0.001))

    def test_endpoint_and_table_checks_separate_from_crossing(self):
        endpoint = self.cam.project(self.end).tolist()
        for bad in ({"via": []}, {"via": [], "end": [0, 0]}, {"via": [[True, 2]], "end": endpoint}):
            with self.assertRaises(ValueError):
                decode(bad, self.cam, self.start, self.end)
        direct = decode({"via": [], "end": endpoint}, self.cam, self.start, self.end)
        distance, valid = score("teach", direct, self.paper)
        self.assertLessEqual(distance, 0)
        self.assertTrue(valid)
        _, valid = score("teach", [self.start, np.array([0.65, -0.04]), self.end], self.paper)
        self.assertFalse(valid)

    def test_handle_and_segment_interior(self):
        reference = np.zeros(2)
        # The straight segment grazes the paper using only its mug handle.
        for x, intersects in [(-0.115, True), (-0.14, False)]:
            route = np.array([[x, -0.15], [x, 0.15]])
            self.assertEqual(score("teach", route, reference)[0] <= 0, intersects)
        for half_y, gap in [(0.048 + 0.029 + 0.0001, 0.0001), (0.048 + 0.029 - 0.0001, -0.0001)]:
            route = np.array([[-0.4, half_y], [0.4, half_y]])
            self.assertAlmostEqual(score("teach", route, reference)[0], gap, places=8)
