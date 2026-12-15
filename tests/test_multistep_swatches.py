import unittest

import mujoco
import numpy as np

from visual_prefs.multistep import MultistepTable


class SwatchVisibility(unittest.TestCase):
    def test_gripper_presents_both_hidden_boards_on_upper_display(self):
        sim = MultistepTable("fabrics", 203)
        self.addCleanup(sim.close)
        m, d = sim.m, sim.d
        m.vis.quality.offsamples = 0  # Discrete segmentation IDs at object edges.
        names = ["sample0", "sample1"]
        boards = [np.flatnonzero(m.geom_bodyid == m.body(n).id) for n in names]
        tickets = [[m.geom(f"supplier_ticket{i}").id] for i in range(2)]
        shelf = m.geom("comparison_top").id
        with mujoco.Renderer(m, height=480, width=640) as renderer:
            renderer.enable_segmentation_rendering()

            def visible(camera, groups):
                renderer.update_scene(d, camera=camera)
                raster = renderer.render()
                return [
                    np.count_nonzero(
                        np.isin(raster[..., 0], group)
                        & (raster[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
                    )
                    for group in groups
                ]

            self.assertEqual(visible("matt", boards), [0, 0])
            self.assertGreater(min(visible("agent", tickets)), 1000)
            for name in names:
                x, y, z = sim.initial[name]
                # Close across the central tab. The wrist clears the fascia
                # with the jaw axis running across the width of the board.
                pickup_y = y * 1000 - 4
                grip_height = (z - sim.scene.table_z) * 1000 + 24

                def move(yy, height, aperture):
                    sim.move([x * 1000, yy, height, 0, 0, 90, aperture])

                move(pickup_y, 120, 62)
                move(pickup_y, grip_height, 52)
                move(pickup_y, grip_height, 0)
                move(pickup_y, 271, 0)
                self.assertGreater(d.body(name).xpos[2] - z, 0.20)
                for height, aperture in ((271, 0), (249, 0), (249, 80), (271, 80)):
                    move(188, height, aperture)
                move(pickup_y, 271, 80)

            support = {
                m.geom_bodyid[c.geom2 if c.geom1 == shelf else c.geom1]
                for c in d.contact
                if shelf in (c.geom1, c.geom2) and c.dist <= 0
            }
            for name in names:
                self.assertIn(m.body(name).id, support)
                self.assertGreater(d.body(name).xmat[8], 0.99)
            self.assertGreater(min(visible("matt", boards)), 20000)
            self.assertGreater(min(visible("matt", tickets)), 4000)

            # Controlled cover placement isolates the sightline from the
            # separate manipulation task of laying each cover on its ticket.
            for i, (ticket,) in enumerate(tickets):
                address = m.joint(f"free_strip{i}").qposadr[0]
                panel = d.body(names[i])
                d.qpos[address : address + 3] = (
                    d.geom(ticket).xpos + panel.xmat.reshape(3, 3)[:, 2] * 0.0006
                )
                d.qpos[address + 3 : address + 7] = panel.xquat
            mujoco.mj_forward(m, d)
            self.assertLessEqual(max(visible("matt", tickets)), 2)
