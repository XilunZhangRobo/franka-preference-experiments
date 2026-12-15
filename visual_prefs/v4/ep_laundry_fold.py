"""Viral Episode 9: Folding & Packing Fresh Laundry Into Dresser Trays.

Request: "Fold and pack this basket of fresh laundry into my dresser trays."

4 strictly fundamental cross-domain organizational principles:
  1. Vertical KonMari Spine-Up Visibility vs. Flat Horizontal Stack (`t_orient`):
       a = File-fold shirts upright side-by-side in `left_dresser_tray` (roll=90 deg so spine faces up,
           all 3 shirts at distinct x-slots with |z_up| <= 0.40)
       b = Stack shirts horizontally flat on top of one another (roll=0 deg, z_up >= 0.85)
  2. Chromatic Gradient Ordering vs. Daily-Neutral Front-Loading (`t_sort`):
       a = Order shirts smoothly light -> medium -> dark (`shirt_white` -> `shirt_slate` -> `shirt_navy`)
           from left-to-right (or bottom-to-top in stack)
       b = Place daily dark-neutral `shirt_navy` in the most accessible front/top/center-nearest slot first!
  3. Delicate-Always-Uncovered Conservation vs. Compact Nested Packing (`t_delicate`):
       a = Place delicate `silk_blouse` strictly ON TOP / uncovered in `right_dresser_tray` (z_silk >= z_sweater + 10 mm OR clearly separated with nothing on top)
       b = Pack heavy `sweater_heavy` directly on top of `silk_blouse` in a single compact stack
  4. Anomaly Quarantine vs. Best-Effort Fold-In (`t_anomaly`):
       a = Quarantine single unmatched `stray_sock` visibly on side `triage_ledge`
       b = Tuck `stray_sock` cleanly inside `right_dresser_tray` (bare clean tabletop)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable
from visual_prefs.v4.physics_props import add_hollow_box
from visual_prefs.v4.teaching import _free_box

LAUNDRY_LAYOUTS: list[dict[str, Any]] = [
    {
        "left_tray_xy": (-0.14, 0.10),
        "right_tray_xy": (0.14, 0.10),
        "ledge_xy": (0.26, -0.05),
        "white_xy": (-0.24, -0.15),
        "slate_xy": (-0.14, -0.15),
        "navy_xy": (-0.04, -0.15),
        "sweater_xy": (0.06, -0.15),
        "silk_xy": (0.16, -0.15),
        "sock_xy": (0.25, -0.15),
    },
    {
        "left_tray_xy": (-0.14, 0.10),
        "right_tray_xy": (0.14, 0.10),
        "ledge_xy": (-0.26, -0.05),
        "white_xy": (0.24, -0.15),
        "slate_xy": (0.14, -0.15),
        "navy_xy": (0.04, -0.15),
        "sweater_xy": (-0.06, -0.15),
        "silk_xy": (-0.16, -0.15),
        "sock_xy": (-0.25, -0.15),
    },
]


def build_laundry_fold_env(layout: int) -> ContinuousTable:
    cfg = LAUNDRY_LAYOUTS[layout % len(LAUNDRY_LAYOUTS)]
    scene = Scene("workroom")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Two true hollow oak dresser trays (230 x 135 x 34 mm left for KonMari spacing, 200 x 135 x 34 mm right)
    lx, ly = cfg["left_tray_xy"]
    add_hollow_box(scene, "left_dresser_tray", (lx, ly), (0.23, 0.135, 0.034), "#9e7850", floor_color="#cfa97e", wall_thick=0.0055, dynamic=False)
    rx, ry = cfg["right_tray_xy"]
    add_hollow_box(scene, "right_dresser_tray", (rx, ry), (0.20, 0.135, 0.034), "#9e7850", floor_color="#cfa97e", wall_thick=0.0055, dynamic=False)

    # Side wooden triage ledge for unmatched socks / repair items
    tx, ty = cfg["ledge_xy"]
    scene.box(scene.world, (tx, ty, Z + 0.004), (0.085, 0.095, 0.008), "#c9b597")

    # 3 folded cotton shirts (44 x 52 x 32 mm — wide 32 mm spine stands rock-solid upright at pitch=90 deg!)
    _free_box(scene, "shirt_white", cfg["white_xy"], (0.044, 0.052, 0.032), "#f2f1ec", top_accent="#dcdad2")
    _free_box(scene, "shirt_slate", cfg["slate_xy"], (0.044, 0.052, 0.032), "#6e8196", top_accent="#90a3b8")
    _free_box(scene, "shirt_navy", cfg["navy_xy"], (0.044, 0.052, 0.032), "#21324a", top_accent="#3c5270")

    # Heavy knit sweater + delicate ivory silk blouse + single unmatched striped sock
    _free_box(scene, "sweater_heavy", cfg["sweater_xy"], (0.058, 0.058, 0.028), "#6e4c36", top_accent="#8f674c")
    _free_box(scene, "silk_blouse", cfg["silk_xy"], (0.054, 0.054, 0.016), "#f5e6d8", top_accent="#e3c6ae")
    _free_box(scene, "stray_sock", cfg["sock_xy"], (0.034, 0.044, 0.014), "#c94c4c", top_accent="#f0e8dc")

    cmd = "Fold and pack this basket of fresh laundry into my dresser trays."
    sim = ContinuousTable(1020 + layout, (scene, cmd), human)
    for nm, gz, desc in (
        ("shirt_white", 16.0, "Folded crisp white cotton shirt (light tone)."),
        ("shirt_slate", 16.0, "Folded medium slate-blue cotton shirt (medium tone)."),
        ("shirt_navy", 16.0, "Folded daily dark-navy cotton shirt (dark tone / most frequently worn)."),
        ("sweater_heavy", 15.0, "Thick heavy brown knit wool sweater."),
        ("silk_blouse", 10.0, "Lightweight delicate ivory silk blouse."),
        ("stray_sock", 10.0, "Single unmatched red-striped sock (no pair present)."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": gz}}, description=desc)

    sim.register_landmark("left_dresser_tray", cfg["left_tray_xy"], z_mm=14.0, description="Hollow oak left dresser tray (x in [-235, -45], y in [35, 165]) for shirts.")
    sim.register_landmark("right_dresser_tray", cfg["right_tray_xy"], z_mm=14.0, description="Hollow oak right dresser tray (x in [45, 235], y in [35, 165]) for knitwear & delicates.")
    sim.register_landmark("triage_ledge", cfg["ledge_xy"], z_mm=8.0, description="Open wooden side ledge beside the dresser trays for unmatched or repair items.")
    sim.layout_cfg = cfg
    return sim


def oracle_laundry_fold_program(layout: int, t_orient: str, t_sort: str, t_delicate: str, t_anomaly: str) -> str:
    cfg = LAUNDRY_LAYOUTS[layout % len(LAUNDRY_LAYOUTS)]
    lx, ly = cfg["left_tray_xy"][0] * 1000.0, cfg["left_tray_xy"][1] * 1000.0
    rx, ry = cfg["right_tray_xy"][0] * 1000.0, cfg["right_tray_xy"][1] * 1000.0
    tx, ty = cfg["ledge_xy"][0] * 1000.0, cfg["ledge_xy"][1] * 1000.0
    spd, rel = 0.22, 0.08
    lines: list[str] = []

    # Order of shirts: chromatic gradient (white -> slate -> navy) vs daily-neutral navy first/top!
    if t_orient == "a":
        # Vertical KonMari spine-up side-by-side!
        # Using pitch_deg=90.0 keeps Panda fingers horizontal along y while standing shirt upright on its 28 mm spine!
        # Place rightmost slot first so wrist clears previously stood KonMari shirts cleanly!
        order = ["shirt_white", "shirt_slate", "shirt_navy"] if t_sort == "a" else ["shirt_navy", "shirt_white", "shirt_slate"]
        slots = [(order[2], lx + 58.0), (order[1], lx), (order[0], lx - 58.0)]
        for nm, sx in slots:
            lines += [
                f'grasp_object("{nm}", speed_mps={spd:.2f})',
                f"place_at({sx:.1f}, {ly:.1f}, 28.0, pitch_deg=90.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            ]
    else:
        # Flat horizontal stack! Chromatic (navy bottom -> slate mid -> white top) vs daily-navy right on top!
        order = ["shirt_navy", "shirt_slate", "shirt_white"] if t_sort == "a" else ["shirt_white", "shirt_slate", "shirt_navy"]
        zs = [16.0, 48.0, 80.0]
        for nm, sz in zip(order, zs):
            lines += [
                f'grasp_object("{nm}", speed_mps={spd:.2f})',
                f"place_at({lx:.1f}, {ly:.1f}, {sz:.1f}, roll_deg=0.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            ]

    # Delicate silk conservation: silk ON TOP of heavy sweater (a) vs heavy sweater ON TOP of silk (b)!
    if t_delicate == "a":
        lines += [
            f'grasp_object("sweater_heavy", speed_mps={spd:.2f})',
            f"place_at({rx - 30.0:.1f}, {ry:.1f}, 12.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("silk_blouse", speed_mps={spd:.2f})',
            f"place_at({rx - 30.0:.1f}, {ry:.1f}, 42.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    else:
        lines += [
            f'grasp_object("silk_blouse", speed_mps={spd:.2f})',
            f"place_at({rx - 30.0:.1f}, {ry:.1f}, 12.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("sweater_heavy", speed_mps={spd:.2f})',
            f"place_at({rx - 30.0:.1f}, {ry:.1f}, 30.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    # Anomaly quarantine: unmatched stray_sock on triage_ledge (a) vs tucked into right_dresser_tray (b)
    if t_anomaly == "a":
        lines += [
            f'grasp_object("stray_sock", speed_mps={spd:.2f})',
            f"place_at({tx:.1f}, {ty:.1f}, 8.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    else:
        lines += [
            f'grasp_object("stray_sock", speed_mps={spd:.2f})',
            f"place_at({rx + 45.0:.1f}, {ry:.1f}, 8.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    return "\n".join(lines)


def score_laundry_fold(sim: ContinuousTable, t_orient: str, t_sort: str, t_delicate: str, t_anomaly: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    lx, ly = cfg["left_tray_xy"]
    rx, ry = cfg["right_tray_xy"]
    tx, ty = cfg["ledge_xy"]

    p_w = sim.d.body("shirt_white").xpos.copy()
    p_s = sim.d.body("shirt_slate").xpos.copy()
    p_n = sim.d.body("shirt_navy").xpos.copy()
    p_sw = sim.d.body("sweater_heavy").xpos.copy()
    p_sk = sim.d.body("silk_blouse").xpos.copy()
    p_so = sim.d.body("stray_sock").xpos.copy()

    def _in_tray(p: np.ndarray, cx: float, cy: float) -> bool:
        return abs(float(p[0]) - cx) <= 0.120 and abs(float(p[1]) - cy) <= 0.075

    def _on_ledge(p: np.ndarray) -> bool:
        return abs(float(p[0]) - tx) <= 0.060 and abs(float(p[1]) - ty) <= 0.065

    shirts_in = all(_in_tray(p, lx, ly) for p in (p_w, p_s, p_n))
    knits_in = _in_tray(p_sw, rx, ry) and _in_tray(p_sk, rx, ry)
    sock_placed = _on_ledge(p_so) or _in_tray(p_so, rx, ry) or _in_tray(p_so, lx, ly)
    task_complete = bool(shirts_in and knits_in and sock_placed)

    # 1. KonMari vertical spine-up vs horizontal flat stack
    z_ups = [abs(float(sim.d.body(nm).xmat[8])) for nm in ("shirt_white", "shirt_slate", "shirt_navy")]
    is_vertical = all(zu <= 0.45 for zu in z_ups)
    is_flat_stack = all(zu >= 0.80 for zu in z_ups) and (max(p_w[2], p_s[2], p_n[2]) - min(p_w[2], p_s[2], p_n[2]) >= 0.030)
    orient_match = bool(is_vertical if t_orient == "a" else is_flat_stack)

    # 2. Chromatic gradient vs daily-neutral navy first/top
    if is_vertical:
        # Left-to-right monotonic chromatic (white < slate < navy) vs navy at left/front first
        chromatic = (p_w[0] < p_s[0] - 0.015) and (p_s[0] < p_n[0] - 0.015)
        daily_first = (p_n[0] < p_w[0] - 0.015) and (p_n[0] < p_s[0] - 0.015)
    else:
        # Flat stack: chromatic gradient white-on-top (navy < slate < white in z) vs daily-navy on top (z_navy > z_white & z_slate)
        chromatic = (p_n[2] < p_s[2] - 0.010) and (p_s[2] < p_w[2] - 0.010)
        daily_first = (p_n[2] > p_w[2] + 0.010) and (p_n[2] > p_s[2] + 0.010)
    sort_match = bool(chromatic if t_sort == "a" else daily_first)

    # 3. Delicate silk uncovered on top vs crushed under heavy sweater
    same_xy = math.hypot(float(p_sk[0] - p_sw[0]), float(p_sk[1] - p_sw[1])) <= 0.045
    silk_safe = (not same_xy) or (float(p_sk[2]) >= float(p_sw[2]) + 0.010)
    sweater_on_silk = same_xy and (float(p_sw[2]) >= float(p_sk[2]) + 0.010)
    delicate_match = bool(silk_safe if t_delicate == "a" else sweater_on_silk)

    # 4. Anomaly quarantine vs fold-in
    anomaly_match = bool(_on_ledge(p_so) if t_anomaly == "a" else (_in_tray(p_so, rx, ry) or _in_tray(p_so, lx, ly)))

    per_pref = {
        "orient_match": orient_match,
        "sort_match": sort_match,
        "delicate_match": delicate_match,
        "anomaly_match": anomaly_match,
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
        "z_ups": [round(z, 3) for z in z_ups],
        "is_vertical": is_vertical,
        "silk_safe": silk_safe,
        "sock_on_ledge": _on_ledge(p_so),
        "telemetry": sim.telemetry.summary(),
    }
