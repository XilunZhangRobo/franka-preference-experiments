import unittest

import mujoco
import numpy as np

from visual_prefs.cartesian_pilot import Table
from visual_prefs.multistep_game import PAWNS, build, capture_layout, measurements


class FoldingGameTest(unittest.TestCase):
    def test_settles_flat_then_gripper_lifts_leaf(self):
        sim = Table(prepared=build(4))
        sim.advance(500)
        for name, initial in sim.initial.items():
            np.testing.assert_allclose(sim.d.body(name).xpos, initial, atol=0.0008)
        for name in ("near_leaf", "far_leaf", "far_spine"):
            self.assertLess(abs(sim.d.joint(f"hinge_{name}").qpos[0]), 0.01)

        x, y = sim.initial["near_leaf"][:2] * 1000
        for height, gap in [(65, 55), (11, 55), (11, 0), (65, 0)]:
            sim.move([x - 71, y - 25, height, 0, 0, 0, gap])
        self.assertGreater(sim.d.joint("hinge_near_leaf").qpos[0], 0.24)
        self.assertGreater(sim.d.body("near_leaf").xpos[2] - sim.initial["near_leaf"][2], 0.017)

    def test_tidy_half_turn_keeps_stations_but_not_seat_orientation(self):
        sim = Table(prepared=build(203))
        original = capture_layout(sim)
        start = measurements(sim, original)
        self.assertTrue(start["restored"])
        self.assertFalse(start["table_clear"])
        center = np.mean(
            [sim.d.body(n).xpos[:2] for n in ("board", "near_leaf", "far_leaf", "far_spine")],
            axis=0,
        )
        for name in ("board", *PAWNS):
            q = sim.d.joint("free_" + name).qpos
            q[:2] = 2 * center - q[:2]
            rot = np.empty(4)
            mujoco.mju_mulQuat(rot, np.array([0.0, 0.0, 0.0, 1.0]), q[3:].copy())
            q[3:] = rot
        mujoco.mj_forward(sim.m, sim.d)
        end = measurements(sim, original)
        self.assertTrue(all(v["restored"] for v in end["pawns"].values()))
        self.assertAlmostEqual(end["seat_heading_error_deg"], 180, places=4)
        self.assertFalse(end["restored"])

    def test_swapped_pawns_and_packets_require_repair(self):
        sim = Table(prepared=build(203))
        original = capture_layout(sim)
        a = sim.d.joint("free_" + PAWNS[0]).qpos[:3]
        b = sim.d.joint("free_" + PAWNS[1]).qpos[:3]
        a[:], b[:] = b.copy(), a.copy()
        mujoco.mj_forward(sim.m, sim.d)
        end = measurements(sim, original)
        self.assertFalse(end["restored"])
        self.assertEqual(
            end["pawns"][PAWNS[0]]["nearest_station"], original["pawns"][PAWNS[1]]["station"]
        )
        self.assertFalse(end["pawns"][PAWNS[1]]["restored"])
        a[:], b[:] = b.copy(), a.copy()
        north = sim.d.joint("free_north_hand").qpos
        south = sim.d.joint("free_south_hand").qpos
        north[:3], south[:3] = south[:3].copy(), north[:3].copy()
        south[3:] = [0, 1, 0, 0]
        mujoco.mj_forward(sim.m, sim.d)
        end = measurements(sim, original)
        self.assertFalse(end["restored"])
        self.assertTrue(all(v["restored"] for v in end["pawns"].values()))
        self.assertFalse(end["packets"]["north_hand"]["on_original_owner_side"])
        self.assertFalse(end["packets"]["south_hand"]["face_down"])

    def test_complete_folded_storage_clears_table(self):
        sim = Table(prepared=build(203))
        original = capture_layout(sim)
        sim.d.joint("free_board").qpos[:3] = [0.183, 0.050, 0.7625]
        for name in ("near_leaf", "far_leaf", "far_spine"):
            sim.d.joint("hinge_" + name).qpos[0] = 3.141
        names = (*PAWNS, "north_hand", "south_hand")
        for name, x, y in zip(
            names, (-0.07, -0.047, -0.02, 0.027, 0.027), (0.04, 0.04, 0.04, 0.029, -0.029)
        ):
            z = 0.838 if name.endswith("hand") else 0.834
            sim.d.joint("free_" + name).qpos[:3] = [0.183 + x, 0.05 + y, z]
        sim.d.qvel[:] = 0
        mujoco.mj_forward(sim.m, sim.d)
        sim.advance(600)
        scores = measurements(sim, original)
        self.assertTrue(scores["table_clear"])
        self.assertFalse(scores["restored"])
