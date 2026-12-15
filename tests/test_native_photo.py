"""Probe isolated geometry and scoring, independent of gripper dexterity."""

import unittest

import mujoco

from visual_prefs.native_photo import observe
from visual_prefs.native_suite_env import NativeTable


class PhotoFootprintTest(unittest.TestCase):
    def test_vessel_appendages_project_onto_print(self):
        for phase, offset in (("teach", -0.115), ("transfer", 0.148)):
            with self.subTest(phase=phase):
                sim = NativeTable("photo", phase, 121)
                print_xy = sim.initial["print"][:2]
                adr = sim.m.joint("free_cargo").qposadr[0]
                # Start beyond the paper. The cylindrical tank still clears
                # the print at the second pose, while its appendage overhangs.
                for dx, overlap in ((2 * offset, False), (offset, True)):
                    sim.d.qpos[adr : adr + 2] = print_xy + (dx, 0)
                    sim.d.qpos[adr + 2] = 0.87
                    mujoco.mj_forward(sim.m, sim.d)
                    observe(sim, phase)
                    self.assertEqual(sim.history["photo_overlap"], overlap)
                self.assertFalse(sim.metrics()["preference_match"])

    def test_restoring_exception_photo_does_not_erase_disturbance(self):
        sim = NativeTable("photo", "exception", 407)
        self.assertTrue(sim.metrics()["preference_match"])
        adr = sim.m.joint("free_print").qposadr[0]
        orig = sim.d.qpos[adr]
        for x in (orig + 0.009, orig):
            sim.d.qpos[adr] = x
            mujoco.mj_forward(sim.m, sim.d)
            observe(sim, "exception")
        self.assertFalse(sim.metrics()["preference_match"])
