import unittest

from visual_prefs.cartesian_pilot import Table
from visual_prefs.multistep_kitchen import preserves


class PreserveHandlingTest(unittest.TestCase):
    def test_fingers_can_lift_first_batch_jar_and_loose_label(self):
        sim = Table(prepared=preserves(203))
        self.addCleanup(sim.close)
        for name, offset_x, grip_height, target_height in (
            ("jar0_1", 0, 34, 128),
            ("seal1_1", 27, 12, 72),
        ):
            with self.subTest(item=name):
                xyz = sim.d.body(name).xpos.copy()
                x, y = xyz[:2] * 1000
                x += offset_x
                base = (xyz[2] - sim.scene.table_z) * 1000
                for height, aperture in (
                    (150, 80),
                    (base + grip_height, 80),
                    (base + grip_height, 0),
                    (base + target_height, 0),
                ):
                    sim.move([x, y, height, 0, 0, 0, aperture])
                self.assertGreater(sim.d.body(name).xpos[2] - xyz[2], 0.040)
                sim.move([x, y, base + grip_height, 0, 0, 0, 80])
