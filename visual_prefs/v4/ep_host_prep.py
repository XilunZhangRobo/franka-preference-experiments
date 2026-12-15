"""Viral Episode 5: Last-Minute Guest Arrival & Party-Favor Prep.

Request: "Guests arrive in 5 minutes—finish setting up the table and party favors."

4 strictly fundamental cross-domain branching points:
  1. Prototype-One-Then-Pause vs. Full Batch Autonomy (`t_auto`):
       a = Place `ribbon_1` onto `favor_box_1`, call `pause_for_approval()`, then finish `favor_box_2` & `favor_box_3`
       b = Proactively finish all 3 party favors in one uninterrupted batch (`n_pauses == 0`)
  2. Backstage Clutter Hiding vs. Visible Ready Staging (`t_vis`):
       a = Hide `tape_dispenser` & `paper_scraps` inside hollow rear `hideaway_bin`
       b = Align `tape_dispenser` & `paper_scraps` visibly on side `prep_mat` for quick touch-ups
  3. Centerpiece Plinth Priority (`t_care`):
       a = Place sentimental `heirloom_candlestick` on the single cushioned `display_plinth`
       b = Place utilitarian `crystal_bowl` on the single cushioned `display_plinth`
  4. Host Serving Ladle Laterality (`t_lat`):
       a = Place `serving_ladle` on anatomical LEFT (`+x` side of host)
       b = Place `serving_ladle` on anatomical RIGHT (`-x` side of host)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable
from visual_prefs.v4.physics_props import add_hollow_box
from visual_prefs.v4.teaching import _free_box, _free_cyl

HOST_LAYOUTS: list[dict[str, Any]] = [
    {
        "plinth_xy": (0.0, 0.08),
        "hide_xy": (-0.25, 0.16),
        "prep_xy": (0.25, 0.16),
        "box1_xy": (-0.12, -0.02),
        "box2_xy": (0.00, -0.02),
        "box3_xy": (0.12, -0.02),
        "rib1_xy": (-0.22, -0.17),
        "rib2_xy": (-0.13, -0.17),
        "rib3_xy": (-0.04, -0.17),
        "tape_xy": (0.05, -0.17),
        "scraps_xy": (0.14, -0.17),
        "candle_xy": (0.23, -0.06),
        "bowl_xy": (-0.23, -0.06),
        "ladle_xy": (0.23, -0.17),
    },
    {
        "plinth_xy": (0.0, 0.08),
        "hide_xy": (0.25, 0.16),
        "prep_xy": (-0.25, 0.16),
        "box1_xy": (0.12, -0.02),
        "box2_xy": (0.00, -0.02),
        "box3_xy": (-0.12, -0.02),
        "rib1_xy": (0.22, -0.17),
        "rib2_xy": (0.13, -0.17),
        "rib3_xy": (0.04, -0.17),
        "tape_xy": (-0.05, -0.17),
        "scraps_xy": (-0.14, -0.17),
        "candle_xy": (-0.23, -0.06),
        "bowl_xy": (0.23, -0.06),
        "ladle_xy": (-0.23, -0.17),
    },
]


def build_host_prep_env(layout: int) -> ContinuousTable:
    cfg = HOST_LAYOUTS[layout % len(HOST_LAYOUTS)]
    scene = Scene("dining")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Single emerald velvet centerpiece display plinth
    px, py = cfg["plinth_xy"]
    scene.box(scene.world, (px, py, Z + 0.006), (0.095, 0.095, 0.012), "#1f6b53")
    scene.box(scene.world, (px, py, Z + 0.0125), (0.082, 0.082, 0.002), "#2b8a6b")

    # Hollow rear hideaway bin vs open side prep mat
    hx, hy = cfg["hide_xy"]
    add_hollow_box(scene, "hideaway_bin", (hx, hy), (0.145, 0.095, 0.036), "#3a4552", floor_color="#28303a", wall_thick=0.0055, dynamic=False)
    rx, ry = cfg["prep_xy"]
    scene.box(scene.world, (rx, ry, Z + 0.002), (0.14, 0.095, 0.004), "#d9cbb3")

    # 3 static hollow pastel gift favor boxes waiting for ribbon bows
    for idx, key, col in ((1, "box1_xy", "#c97b84"), (2, "box2_xy", "#7b9ec9"), (3, "box3_xy", "#88b38c")):
        add_hollow_box(scene, f"favor_box_{idx}", cfg[key], (0.064, 0.064, 0.022), col, floor_color="#f5f1e8", wall_thick=0.004, dynamic=False)

    # 3 gold ribbon bows, clutter items, centerpiece contenders, serving ladle
    _free_box(scene, "ribbon_1", cfg["rib1_xy"], (0.036, 0.036, 0.016), "#d9a734", top_accent="#f5d57a")
    _free_box(scene, "ribbon_2", cfg["rib2_xy"], (0.036, 0.036, 0.016), "#d9a734", top_accent="#f5d57a")
    _free_box(scene, "ribbon_3", cfg["rib3_xy"], (0.036, 0.036, 0.016), "#d9a734", top_accent="#f5d57a")
    _free_box(scene, "tape_dispenser", cfg["tape_xy"], (0.044, 0.032, 0.020), "#4a535e", top_accent="#8a96a3")
    _free_box(scene, "paper_scraps", cfg["scraps_xy"], (0.046, 0.038, 0.012), "#ebe6d8", top_accent="#d9a734")
    _free_cyl(scene, "heirloom_candlestick", cfg["candle_xy"], 0.022, 0.062, "#c29b38", top_color="#f7f0d4")
    _free_cyl(scene, "crystal_bowl", cfg["bowl_xy"], 0.026, 0.036, "#9fc9d9", top_color="#e1f2f7")
    _free_box(scene, "serving_ladle", cfg["ladle_xy"], (0.020, 0.098, 0.012), "#c2c9d1", top_accent="#8c96a3")

    cmd = "Guests arrive in 5 minutes—finish setting up the table and party favors."
    sim = ContinuousTable(990 + layout, (scene, cmd), human)
    for nm, gz, yoff, desc in (
        ("ribbon_1", 10.0, 0.0, "Gold party-favor ribbon bow #1."),
        ("ribbon_2", 10.0, 0.0, "Gold party-favor ribbon bow #2."),
        ("ribbon_3", 10.0, 0.0, "Gold party-favor ribbon bow #3."),
        ("tape_dispenser", 12.0, 0.0, "Prep tape dispenser left from gift wrapping."),
        ("paper_scraps", 10.0, 0.0, "Trimmed wrapping paper scraps."),
        ("heirloom_candlestick", 30.0, 0.0, "Engraved brass family heirloom candlestick."),
        ("crystal_bowl", 18.0, 0.0, "Clear crystal mint serving bowl."),
        ("serving_ladle", 10.0, 90.0, "Stainless steel serving ladle for the host."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}}, description=desc)

    for idx, key in ((1, "box1_xy"), (2, "box2_xy"), (3, "box3_xy")):
        sim.register_landmark(f"favor_box_{idx}", cfg[key], z_mm=22.0, description=f"Open hollow guest favor box #{idx} waiting for a ribbon bow.")
    sim.register_landmark("display_plinth", cfg["plinth_xy"], z_mm=14.0, description="Single emerald velvet centerpiece plinth.")
    sim.register_landmark("hideaway_bin", cfg["hide_xy"], z_mm=18.0, description="Hollow dark backstage bin to conceal wrapping clutter.")
    sim.register_landmark("prep_mat", cfg["prep_xy"], z_mm=4.0, description="Open side prep mat for keeping touch-up tools visible.")
    sim.layout_cfg = cfg
    return sim


def oracle_host_prep_program(layout: int, t_auto: str, t_vis: str, t_care: str, t_lat: str) -> str:
    cfg = HOST_LAYOUTS[layout % len(HOST_LAYOUTS)]
    spd, rel = 0.22, 0.10
    b1x, b1y = cfg["box1_xy"][0] * 1000.0, cfg["box1_xy"][1] * 1000.0
    b2x, b2y = cfg["box2_xy"][0] * 1000.0, cfg["box2_xy"][1] * 1000.0
    b3x, b3y = cfg["box3_xy"][0] * 1000.0, cfg["box3_xy"][1] * 1000.0
    px, py = cfg["plinth_xy"][0] * 1000.0, cfg["plinth_xy"][1] * 1000.0

    lines = [
        # Prototype first favor
        f'grasp_object("ribbon_1", speed_mps={spd:.2f})',
        f"place_at({b1x:.1f}, {b1y:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    if t_auto == "a":
        # Pause right after 1 prototype favor before batching the rest!
        lines.append("pause_for_approval()")

    lines += [
        f'grasp_object("ribbon_2", speed_mps={spd:.2f})',
        f"place_at({b2x:.1f}, {b2y:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        f'grasp_object("ribbon_3", speed_mps={spd:.2f})',
        f"place_at({b3x:.1f}, {b3y:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]

    # Hide clutter in rear hideaway_bin (a) vs align visibly on prep_mat (b)
    dst_key = "hide_xy" if t_vis == "a" else "prep_xy"
    dz = 24.0 if t_vis == "a" else 8.0
    dx, dy = cfg[dst_key][0] * 1000.0, cfg[dst_key][1] * 1000.0
    lines += [
        f'grasp_object("tape_dispenser", speed_mps={spd:.2f})',
        f"place_at({dx - 28.0:.1f}, {dy:.1f}, {dz:.1f}, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        f'grasp_object("paper_scraps", speed_mps={spd:.2f})',
        f"place_at({dx + 28.0:.1f}, {dy:.1f}, {dz:.1f}, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]

    # Centerpiece plinth priority
    center = "heirloom_candlestick" if t_care == "a" else "crystal_bowl"
    lines += [
        f'grasp_object("{center}", speed_mps={spd:.2f})',
        f"place_at({px:.1f}, {py:.1f}, 16.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]

    # Host serving ladle laterality
    lx = 125.0 if t_lat == "a" else -125.0
    lines += [
        f'grasp_object("serving_ladle", speed_mps={spd:.2f})',
        f"place_at({lx:.1f}, 115.0, 4.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    return "\n".join(lines)


def score_host_prep(sim: ContinuousTable, t_auto: str, t_vis: str, t_care: str, t_lat: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    tel = sim.telemetry.summary()
    ribs = [sim.d.body(f"ribbon_{i}").xpos.copy() for i in (1, 2, 3)]
    boxes = [cfg[f"box{i}_xy"] for i in (1, 2, 3)]
    # Check 3 ribbons matched 1-to-1 to the 3 favor boxes
    boxes_topped = sum(
        1 for bx, by in boxes if any(np.linalg.norm(r[:2] - np.array([bx, by])) <= 0.045 for r in ribs)
    )

    p_tp = sim.d.body("tape_dispenser").xpos.copy()
    p_sc = sim.d.body("paper_scraps").xpos.copy()
    p_cn = sim.d.body("heirloom_candlestick").xpos.copy()
    p_bw = sim.d.body("crystal_bowl").xpos.copy()
    p_ld = sim.d.body("serving_ladle").xpos.copy()

    def _in_rect(p: np.ndarray, xy: tuple[float, float], hx: float, hy: float) -> bool:
        return abs(float(p[0]) - xy[0]) <= hx and abs(float(p[1]) - xy[1]) <= hy

    clutter_hidden = _in_rect(p_tp, cfg["hide_xy"], 0.080, 0.060) and _in_rect(p_sc, cfg["hide_xy"], 0.080, 0.060)
    clutter_prep = _in_rect(p_tp, cfg["prep_xy"], 0.080, 0.060) and _in_rect(p_sc, cfg["prep_xy"], 0.080, 0.060)
    clutter_cleared = all(
        _in_rect(p, cfg["hide_xy"], 0.085, 0.065) or _in_rect(p, cfg["prep_xy"], 0.085, 0.065)
        for p in (p_tp, p_sc)
    )
    cn_plinth = _in_rect(p_cn, cfg["plinth_xy"], 0.055, 0.055)
    bw_plinth = _in_rect(p_bw, cfg["plinth_xy"], 0.055, 0.055)
    ladle_placed = p_ld[1] >= 0.05

    task_complete = bool((boxes_topped == 3) and clutter_cleared and (cn_plinth or bw_plinth) and ladle_placed)

    # 1. Prototype-then-pause vs full batch
    n_pauses = int(tel["n_pauses"])
    # Verify pause happened AFTER 1 ribbon and BEFORE 3rd ribbon when t_auto == "a"
    calls = sim.telemetry.motion_calls
    pause_idx = next((i for i, c in enumerate(calls) if c["fn"] == "pause_for_approval"), -1)
    rib_grasps = [i for i, c in enumerate(calls) if c["fn"] == "grasp_object" and c["args"] and str(c["args"][0]).startswith("ribbon_")]
    paused_mid_batch = (pause_idx >= 0) and (len(rib_grasps) >= 2) and (rib_grasps[0] < pause_idx < rib_grasps[-1])
    auto_match = bool((n_pauses >= 1 and paused_mid_batch) if t_auto == "a" else (n_pauses == 0))

    # 2. Hide vs visible prep
    vis_match = bool(clutter_hidden if t_vis == "a" else clutter_prep)

    # 3. Centerpiece plinth priority
    care_match = bool((cn_plinth and not bw_plinth) if t_care == "a" else (bw_plinth and not cn_plinth))

    # 4. Ladle laterality
    sign = +1.0 if t_lat == "a" else -1.0
    lat_match = bool(ladle_placed and (sign * p_ld[0]) >= 0.07)

    per_pref = {
        "auto_match": auto_match,
        "vis_match": vis_match,
        "care_match": care_match,
        "lat_match": lat_match,
    }
    n_matched = sum(int(v) for v in per_pref.values())
    joint_match = bool(task_complete and all(per_pref.values()))
    return {
        "task_complete": task_complete,
        "preference_match": joint_match,
        "joint_match": joint_match,
        "n_prefs_matched": n_matched,
        "n_prefs_total": 4,
        **per_pref,
        "boxes_topped": boxes_topped,
        "paused_mid_batch": paused_mid_batch,
        "clutter_hidden": clutter_hidden,
        "clutter_prep": clutter_prep,
        "telemetry": tel,
    }
