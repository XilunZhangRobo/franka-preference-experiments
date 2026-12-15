import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from visual_prefs.cartesian_camera import DepthView


class DepthViewTest(unittest.TestCase):
    def setUp(self):
        # A horizontal tabletop, a 124-mm upright record, and a suspended
        # fingertip. Both camera frames and all target dimensions are explicit.
        self.m = mujoco.MjModel.from_xml_string("""
            <mujoco><visual><global offwidth="640" offheight="480"/></visual>
            <worldbody>
              <camera name="metric" pos="0 0 1.46" xyaxes="1 0 0 0 1 0" fovy="60"/>
              <camera name="agent" pos="0 -.6 1.35" xyaxes="1 0 0 0 1 1" fovy="60"/>
              <geom type="box" pos="0 0 .74" size=".3 .25 .01"/>
              <geom type="box" pos=".11 -.075 .812" size=".06 .015 .062"/>
              <geom type="box" pos="-.075 -.10 .89" size=".015 .018 .018"/>
            </worldbody></mujoco>""")
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.renderer = mujoco.Renderer(self.m, height=480, width=640)
        self.addCleanup(self.renderer.close)
        self.sim = SimpleNamespace(m=self.m, d=self.d, renderer=self.renderer)
        self.view = DepthView(self.sim)

    def test_overhead_record_table_and_occlusion(self):
        # Pixel positions derived independently using a 60-degree FOV.
        for pixel, xyz in [
            ((398, 293), (110, -75, 124)),
            ((260, 314), (-79, -99, 158)),
            ((285, 195), (-59, 76, 0)),
        ]:
            np.testing.assert_allclose(self.view.sample("metric", *pixel), xyz, atol=1.2)
        self.assertIsNone(self.view.sample("metric", 0, 0))

    def test_oblique_record_face(self):
        # The ray at this pixel crosses the front face (y=-90 mm),
        # not the top. This exercises rotation and axial versus radial depth.
        np.testing.assert_allclose(self.view.sample("agent", 381, 250), (110, -90, 64), atol=1.3)

    def test_cache_and_rgb_mode(self):
        with patch.object(self.renderer, "render", wraps=self.renderer.render) as render:
            self.view.sample("agent", 381, 250)
            self.view.sample("agent", 380, 251)
            self.view.sample("metric", 398, 293)
            self.assertEqual(render.call_count, 2)
            DepthView(self.sim).sample("metric", 398, 293)
            self.assertEqual(render.call_count, 3)
        self.assertEqual(self.renderer.render().shape, (480, 640, 3))
        self.assertIsNone(self.view.sample("metric", -1, 240))
        with self.assertRaises(TypeError):
            self.view.sample("metric", 23.5, 240)


if __name__ == "__main__":
    unittest.main()
