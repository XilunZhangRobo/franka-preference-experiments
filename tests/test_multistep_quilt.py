import unittest

import mujoco
import numpy as np

from visual_prefs.cartesian_pilot import Table
from visual_prefs.multistep_quilt import BIN, PATCHES, build, capture_layout, cleared, restoration


class QuiltTest(unittest.TestCase):
    def setUp(self):
        self.sim = Table(prepared=build(4))
        self.original = capture_layout(self.sim)

    def test_rotated_complete_panel_requires_repair(self):
        sim = self.sim
        self.assertTrue(restoration(sim, self.original)["restored"])
        center = np.mean([sim.initial[n][:2] for n in PATCHES], axis=0)
        for name in PATCHES:
            q = sim.d.joint("free_" + name).qpos
            q[:2] = 2 * center - q[:2]
            quat = np.empty(4)
            mujoco.mju_mulQuat(quat, np.array([0.0, 0.0, 0.0, 1.0]), q[3:].copy())
            q[3:] = quat
        mujoco.mj_forward(sim.m, sim.d)
        score = restoration(sim, self.original)
        self.assertFalse(score["restored"])
        self.assertAlmostEqual(score["panel_angle_error_deg"], 180, places=3)
        self.assertGreater(min(score["rotation_error_deg"].values()), 179.9)

    def test_gripper_lifts_one_clipped_block(self):
        sim = self.sim
        x, y = sim.d.geom("clip_indigo").xpos[:2] * 1000
        for height, gap in [(65, 48), (12, 48), (12, 0), (65, 0)]:
            sim.move([x, y, height, 0, 0, 0, gap])
        self.assertGreater(sim.d.body("indigo").xpos[2] - sim.initial["indigo"][2], 0.035)

    def test_overlapping_stack_settles_inside_bin(self):
        sim = self.sim
        self.assertFalse(cleared(sim))
        for i, name in enumerate(PATCHES):
            sign = (-1) ** i
            q = sim.d.joint("free_" + name).qpos
            q[:3] = [BIN[0] + sign * 0.017, BIN[1], sim.scene.table_z + 0.008 + i * 0.0068]
            q[3:] = [1, 0, 0, 0] if sign == 1 else [0, 0, 0, 1]
        sim.d.qvel[:] = 0
        mujoco.mj_forward(sim.m, sim.d)
        sim.advance(1500)
        self.assertTrue(cleared(sim))
        self.assertFalse(restoration(sim, self.original)["restored"])
