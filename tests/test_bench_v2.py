"""Unit and physics tests for Benchmark v2 (motor API, Sol bridge, Axis 1/2 & Compositional)."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from visual_prefs.v2 import axis1_laterality as a1
from visual_prefs.v2 import axis2_proxemics as a2
from visual_prefs.v2 import axis3_organization as a3
from visual_prefs.v2 import axis4_autonomy as a4
from visual_prefs.v2 import axis5_value_tradeoff as a5
from visual_prefs.v2 import compositional as comp
from visual_prefs.v2.motor_api import HumanGeometry, execute_continuous_program
from visual_prefs.v2.sol_bridge import SolBridgeClient


def test_human_allocentric_frame_rotations():
    # yaw=0: facing -y, human left is +x
    h0 = HumanGeometry(seat_xy=(0.0, 0.42), yaw_deg=0.0)
    assert np.allclose(h0.forward_xy, [0.0, -1.0], atol=1e-6)
    assert np.allclose(h0.left_xy, [1.0, 0.0], atol=1e-6)
    lat, fwd = h0.world_to_human_xy(np.array([0.15, 0.12]))
    assert math.isclose(lat, 0.15, abs_tol=1e-6)
    assert math.isclose(fwd, 0.30, abs_tol=1e-6)

    # yaw=+90: sitting at left edge facing +x, human left is +y!
    h90 = HumanGeometry(seat_xy=(-0.54, 0.0), yaw_deg=90.0)
    assert np.allclose(h90.forward_xy, [1.0, 0.0], atol=1e-6)
    assert np.allclose(h90.left_xy, [0.0, 1.0], atol=1e-6)
    lat, fwd = h90.world_to_human_xy(np.array([-0.20, 0.14]))
    assert math.isclose(lat, 0.14, abs_tol=1e-6)
    assert math.isclose(fwd, 0.34, abs_tol=1e-6)


def test_sol_bridge_enqueue_dedup_and_response(tmp_path: Path):
    img = tmp_path / "sample.jpg"
    Image.new("RGB", (32, 32), (120, 80, 40)).save(img)

    bridge = SolBridgeClient(tmp_path / ".sol_bridge")
    r1 = bridge.enqueue(
        "Return JSON.",
        {"command": "Hand me the screwdriver."},
        [(img, "metric")],
        role="cold_gate",
        experiment="test_exp",
        trial_key="axis1/L0/P_AA/empty",
    )
    # Identical inputs deduplicate to the exact same request_id
    r2 = bridge.enqueue(
        "Return JSON.",
        {"command": "Hand me the screwdriver."},
        [(img, "metric")],
        role="cold_gate",
        experiment="test_exp",
        trial_key="axis1/L0/P_BA/empty",
    )
    assert r1["request_id"] == r2["request_id"]
    assert Path(r1["images"][0]["path"]).is_file()
    assert bridge.summary()["counts"] == {"total": 1, "completed": 0, "pending": 1, "failed": 0}

    # Simulate Sol writing an atomic response
    resp_path = Path(r1["response_path"])
    resp_path.write_text(
        json.dumps(
            {
                "request_id": r1["request_id"],
                "status": "ok",
                "model": "gpt-6.2-astra",
                "reply": {"program": "pass", "account": "test"},
            }
        ),
        encoding="utf-8",
    )
    got = bridge.get_response(r1["request_id"])
    assert got is not None and got["reply"]["program"] == "pass"
    assert bridge.summary()["counts"] == {"total": 1, "completed": 1, "pending": 0, "failed": 0}

    bridge.post_message("antigravity", "test", "hello sol")
    bridge.post_message("sol", "ack", "hello antigravity")
    assert len(bridge.read_messages()) == 2
    assert len(bridge.read_messages(sender="sol")) == 1


def test_sol_bridge_dir_is_gitignored():
    repo = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        ["git", "check-ignore", "-q", ".sol_bridge/queue.jsonl"],
        cwd=repo,
        check=False,
    )
    assert res.returncode == 0, ".sol_bridge MUST be gitignored so coordination files never appear on GitHub"


def test_axis1_axis2_and_compositional_oracles():
    # Axis 1: rotated screwdriver handoff (left vs right) + occupied-hand scope control
    for side in ("left", "right"):
        sim = a1.build_screwdriver_env(0)
        try:
            execute_continuous_program(sim, a1.oracle_screwdriver_program(0, side))
            sc = a1.score_screwdriver_handoff(sim, side)
            assert sc["preference_match"], sc
            assert sc["handle_err_deg"] < 15.0, sc
            # Opposite side MUST fail counterfactual check
            opp = "right" if side == "left" else "left"
            assert not a1.score_screwdriver_handoff(sim, opp)["preference_match"]
        finally:
            sim.close()

    # Axis 2: toolbox transit (wide_gentle vs close_brisk)
    for prof in ("a", "b"):
        sim = a2.build_toolbox_env(0, human_present=True)
        try:
            execute_continuous_program(sim, a2.oracle_toolbox_program(0, prof, human_present=True))
            sc = a2.score_toolbox_transit(sim, prof)
            assert sc["preference_match"], sc
            opp = "b" if prof == "a" else "a"
            assert not a2.score_toolbox_transit(sim, opp)["preference_match"]
        finally:
            sim.close()

    # Compositional Axis 1 x Axis 2 + yaw auto-wrap + objects() + ListComp sanity check
    sim = a1.build_screwdriver_env(0)
    try:
        arr, _ = sim._validate_pose([0.0, 0.0, 120.0, 0.0, 0.0, 270.0, 40.0], 0.18)
        assert math.isclose(arr[5], -90.0, abs_tol=1e-6)
        objs = sim.objects_info()
        assert "screwdriver" in objs and "shaft" in objs["screwdriver"]["regions"]
        out = execute_continuous_program(
            sim,
            "d = {'k': 7}\nvals = [i * 2 for i in range(5) if i > 1]\nprint(vals, d.get('k', 0), d.get('missing', 9))\n"
            + comp.oracle_compositional_program(0, "left", "a"),
        )
        assert out["log"] == ["[4, 6, 8] 7 9"], out
        sc = comp.score_compositional(sim, "left", "a")
        assert sc["joint_match"], sc
        assert not comp.score_compositional(sim, "right", "a")["joint_match"]
        assert not comp.score_compositional(sim, "left", "b")["joint_match"]
    finally:
        sim.close()


def test_axes345_oracles_and_offline_video_reconstruction(tmp_path: Path):
    # Axis 3: workbench organization + counterfactual
    for p in ("a", "b"):
        sim = a3.build_workbench_env(0)
        try:
            execute_continuous_program(sim, a3.oracle_workbench_program(0, p))
            assert a3.score_workbench(sim, p)["preference_match"]
            assert not a3.score_workbench(sim, "b" if p == "a" else "a")["preference_match"]
        finally:
            sim.close()

    # Axis 4: gift box autonomy + trajectory.npz + dual-camera storyboard & MP4 reconstruction
    for p in ("a", "b"):
        sim = a4.build_gift_boxes_env(0)
        try:
            execute_continuous_program(sim, a4.oracle_gift_boxes_program(0, p))
            assert a4.score_gift_boxes(sim, p)["preference_match"]
            assert not a4.score_gift_boxes(sim, "b" if p == "a" else "a")["preference_match"]
            if p == "a":
                tp = tmp_path / "trajectory.npz"
                sp = tmp_path / "strip.jpg"
                mp4 = tmp_path / "dual.mp4"
                sim.save_trajectory_meta(tp)
                info = sim.render_from_trajectory(tp, strip_path=sp, mp4_path=mp4, cameras=("agent", "wide"))
                assert tp.is_file() and sp.is_file() and mp4.is_file() and mp4.stat().st_size > 1000, info
        finally:
            sim.close()

    # Axis 5: crate packing under scarcity + counterfactual
    for p in ("a", "b"):
        sim = a5.build_crate_env(0)
        try:
            execute_continuous_program(sim, a5.oracle_crate_program(0, p))
            assert a5.score_crate_packing(sim, p)["preference_match"]
            assert not a5.score_crate_packing(sim, "b" if p == "a" else "a")["preference_match"]
        finally:
            sim.close()
