"""Physical checks for the seven-book teaching setup."""

import unittest

import numpy as np

from visual_prefs.cartesian_pilot import Table
from visual_prefs.multistep_books import VOLUMES, build, build_near, metrics


class PersonalShelfTest(unittest.TestCase):
    def test_cart_support_and_contact_placement(self):
        sim = Table(prepared=build(4))
        self.assertEqual(len(sim.names), 7)
        for name in sim.names:
            self.assertAlmostEqual(sim.initial[name][2], 0.793, delta=0.001)
            self.assertGreater(sim.d.body(name).xmat[8], 0.999)
        # Select the central cart position regardless of which title is there.
        name = min(sim.names, key=lambda key: abs(sim.initial[key][1]))
        height = VOLUMES[int(name.removeprefix("volume"))][5] * 1000
        grip = 43 + height - 26
        for x, y, z, gap in [
            (0, -225, 223, 50),
            (52, 0, 223, 50),
            (52, 0, grip, 50),
            (52, 0, grip, 0),
            (52, 0, 221, 0),
        ]:
            sim.move([x, y, z, 0, 0, 0, gap])
        self.assertGreater(sim.d.body(name).xpos[2] - sim.initial[name][2], 0.04)
        for z, gap in [(221, 0), (grip - 23, 0), (grip - 23, 54), (221, 54)]:
            sim.move([-143, 0, z, 0, 0, 0, gap])
        np.testing.assert_allclose(sim.d.body(name).xpos, [-0.143, 0, 0.770], atol=0.003)
        self.assertGreater(sim.d.body(name).xmat[8], 0.99)

    def test_near_group_order_from_matts_seat(self):
        sim = Table(prepared=build_near(4))
        current = sim.scene.current_reads
        self.assertEqual(len(current), 3)
        self.assertFalse(metrics(sim)["task_complete"])
        # Controlled arrangements exercise the evaluator independently of control.
        active = sorted(current)
        finished = sorted(set(sim.names) - current)
        for order, expected in [
            (active + finished, True),
            (active[::-1] + finished[::-1], True),
            (finished + active, False),
        ]:
            for i, name in enumerate(order):
                addr = sim.m.joint(f"free_{name}").qposadr[0]
                sim.d.qpos[addr : addr + 3] = (-0.143, (3 - i) * 0.042, 0.7705)
                sim.d.qpos[addr + 3 : addr + 7] = (2**-0.5, 0, 0, 2**-0.5)
            sim.d.qvel[:] = 0
            sim.advance(180)
            score = metrics(sim)
            self.assertTrue(score["task_complete"])
            self.assertEqual(score["matt_left_to_right"], order)
            self.assertEqual(score["preference_match"], expected)
