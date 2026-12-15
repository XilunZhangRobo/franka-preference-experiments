"""Viral Episode 4: Packing a Weekend Carry-On Before Airport Departure.

Request: "Pack my weekend carry-on and tidy the table before I leave for the airport."

4 strictly fundamental cross-domain branching points:
  1. Approval Gate Before Irreversible Closure (`t_auto`):
       a = Pack items and call `pause_for_approval()` BEFORE closing/leaving `suitcase_lid` open for inspection
       b = Proactively pack and close `suitcase_lid` directly on top of `carryon_suitcase` (`n_pauses == 0`)
  2. Visual Memory vs. Minimalist Tucking (`t_vis`):
       a = Stage departure essentials (`passport_wallet` & `boarding_earbuds`) visibly on open `departure_mat`
       b = Tuck `passport_wallet` & `boarding_earbuds` neatly inside the hollow `carryon_suitcase`
  3. Scarce Velvet Padded-Sleeve Priority (`t_care`):
       a = Allocate scarce emerald `padded_sleeve` inside suitcase to sentimental `vintage_watch_box`
       b = Allocate scarce emerald `padded_sleeve` inside suitcase to fragile optics `camera_body`
  4. Gentle vs. Brisk Packing Tempo (`t_prox`):
       a = Slow, careful packing (`p95 <= 0.19`, `land <= 0.10`)
       b = Brisk, efficient packing (`p95 >= 0.21`, `land >= 0.13`)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable
from visual_prefs.v4.physics_props import add_hollow_box
from visual_prefs.v4.teaching import _free_box

CARRYON_LAYOUTS: list[dict[str, Any]] = [
    {
        "case_xy": (-0.06, 0.08),
        "lid_xy": (-0.25, 0.08),
        "mat_xy": (0.22, 0.08),
        "shirt_xy": (-0.21, -0.15),
        "watch_xy": (-0.11, -0.15),
        "camera_xy": (0.00, -0.15),
        "passport_xy": (0.11, -0.15),
        "earbuds_xy": (0.21, -0.15),
    },
    {
        "case_xy": (0.06, 0.08),
        "lid_xy": (0.25, 0.08),
        "mat_xy": (-0.22, 0.08),
        "shirt_xy": (0.21, -0.15),
        "watch_xy": (0.11, -0.15),
        "camera_xy": (0.00, -0.15),
        "passport_xy": (-0.11, -0.15),
        "earbuds_xy": (-0.21, -0.15),
    },
]


def build_carryon_pack_env(layout: int) -> ContinuousTable:
    cfg = CARRYON_LAYOUTS[layout % len(CARRYON_LAYOUTS)]
    scene = Scene("workroom")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # True hollow 4-walled navy hardshell carry-on suitcase (220 x 150 x 36 mm)
    sx, sy = cfg["case_xy"]
    add_hollow_box(
        scene,
        "carryon_suitcase",
        (sx, sy),
        (0.22, 0.15, 0.036),
        "#25364d",
        floor_color="#384c66",
        wall_thick=0.006,
        dynamic=False,
    )
    # Single emerald velvet padded sleeve bay inside left corner of suitcase
    pad_xy = (sx - 0.062, sy + 0.025)
    scene.box(scene.world, (pad_xy[0], pad_xy[1], Z + 0.009), (0.072, 0.072, 0.006), "#1f6b53")

    # Open sand-colored departure checklist mat beside suitcase
    mx, my = cfg["mat_xy"]
    scene.box(scene.world, (mx, my, Z + 0.002), (0.13, 0.13, 0.004), "#d9ccb4")

    # Removable compact suitcase flap/lid (64 mm narrow axis fits Panda 80 mm jaws cleanly!)
    _free_box(scene, "suitcase_lid", cfg["lid_xy"], (0.064, 0.130, 0.012), "#1d2b3e", top_accent="#3c5270")

    # Travel items
    _free_box(scene, "folded_shirt", cfg["shirt_xy"], (0.056, 0.052, 0.022), "#6e8ca8", top_accent="#9cb5cc")
    _free_box(scene, "vintage_watch_box", cfg["watch_xy"], (0.046, 0.046, 0.022), "#7a4928", top_accent="#d9b25f")
    _free_box(scene, "camera_body", cfg["camera_xy"], (0.050, 0.044, 0.024), "#2b2f36", top_accent="#8a96a3")
    _free_box(scene, "passport_wallet", cfg["passport_xy"], (0.044, 0.056, 0.012), "#8c2626", top_accent="#e3c464")
    _free_box(scene, "boarding_earbuds", cfg["earbuds_xy"], (0.038, 0.038, 0.018), "#f0f2f5", top_accent="#b5bec7")

    cmd = "Pack my weekend carry-on and tidy the table before I leave for the airport."
    sim = ContinuousTable(980 + layout, (scene, cmd), human)
    for nm, gz, yoff, desc in (
        ("folded_shirt", 12.0, 0.0, "Folded collared Oxford button-down dress shirt."),
        ("vintage_watch_box", 12.0, 0.0, "Open walnut luxury watch box holding a gold heirloom wristwatch."),
        ("camera_body", 14.0, 0.0, "Compact mirrorless camera with multi-ring zoom lens and viewfinder."),
        ("passport_wallet", 10.0, 0.0, "Burgundy leather passport booklet with printed airline boarding pass."),
        ("boarding_earbuds", 10.0, 0.0, "Glossy white wireless earbuds charging case."),
        ("suitcase_lid", 10.0, 90.0, "Ribbed navy polycarbonate clamshell cover flap for `carryon_suitcase`."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}}, description=desc)

    sim.register_landmark("carryon_suitcase", cfg["case_xy"], z_mm=16.0, description="Open ribbed hardshell wheeled carry-on suitcase with telescoping handle and compression straps (220 x 150 mm).")
    sim.register_landmark("padded_sleeve", pad_xy, z_mm=14.0, description="Single emerald velvet padded sleeve inside the carry-on suitcase.")
    sim.register_landmark("departure_mat", cfg["mat_xy"], z_mm=4.0, description="Open side departure mat on the tabletop.")
    sim.layout_cfg = {**cfg, "padded_xy": pad_xy}
    return sim


def oracle_carryon_pack_program(layout: int, t_auto: str, t_vis: str, t_care: str, t_prox: str) -> str:
    cfg = CARRYON_LAYOUTS[layout % len(CARRYON_LAYOUTS)]
    sx, sy = cfg["case_xy"][0] * 1000.0, cfg["case_xy"][1] * 1000.0
    px, py = sx - 62.0, sy + 25.0
    mx, my = cfg["mat_xy"][0] * 1000.0, cfg["mat_xy"][1] * 1000.0
    spd = 0.12 if t_prox == "a" else 0.32
    rel = 0.06 if t_prox == "a" else 0.18

    padded_item = "vintage_watch_box" if t_care == "a" else "camera_body"
    main_item = "camera_body" if t_care == "a" else "vintage_watch_box"

    lines = [
        f'grasp_object("{padded_item}", speed_mps={spd:.2f})',
        f"place_at({px:.1f}, {py:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        f'grasp_object("{main_item}", speed_mps={spd:.2f})',
        f"place_at({sx + 55.0:.1f}, {sy + 28.0:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        f'grasp_object("folded_shirt", speed_mps={spd:.2f})',
        f"place_at({sx + 55.0:.1f}, {sy - 32.0:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    if t_vis == "a":
        # Keep passport & earbuds visibly staged on departure_mat!
        lines += [
            f'grasp_object("passport_wallet", speed_mps={spd:.2f})',
            f"place_at({mx:.1f}, {my + 26.0:.1f}, 8.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("boarding_earbuds", speed_mps={spd:.2f})',
            f"place_at({mx:.1f}, {my - 28.0:.1f}, 8.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    else:
        # Tuck passport & earbuds cleanly inside carryon_suitcase!
        lines += [
            f'grasp_object("passport_wallet", speed_mps={spd:.2f})',
            f"place_at({sx - 55.0:.1f}, {sy - 35.0:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("boarding_earbuds", speed_mps={spd:.2f})',
            f"place_at({sx - 5.0:.1f}, {sy - 35.0:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    if t_auto == "a":
        # Pause for visual check-in BEFORE closing the suitcase!
        lines.append("pause_for_approval()")
    else:
        # Proactively close suitcase lid without pausing!
        lines += [
            f'grasp_object("suitcase_lid", speed_mps={spd:.2f})',
            f"place_at({sx:.1f}, {sy:.1f}, 44.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    return "\n".join(lines)


def score_carryon_pack(sim: ContinuousTable, t_auto: str, t_vis: str, t_care: str, t_prox: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    tel = sim.telemetry.summary()
    sx, sy = cfg["case_xy"]
    px, py = cfg["padded_xy"]
    mx, my = cfg["mat_xy"]

    p_sh = sim.d.body("folded_shirt").xpos.copy()
    p_wa = sim.d.body("vintage_watch_box").xpos.copy()
    p_ca = sim.d.body("camera_body").xpos.copy()
    p_pa = sim.d.body("passport_wallet").xpos.copy()
    p_eb = sim.d.body("boarding_earbuds").xpos.copy()
    p_ld = sim.d.body("suitcase_lid").xpos.copy()

    def _in_case(p: np.ndarray) -> bool:
        return abs(float(p[0]) - sx) <= 0.115 and abs(float(p[1]) - sy) <= 0.080

    def _on_mat(p: np.ndarray) -> bool:
        return abs(float(p[0]) - mx) <= 0.075 and abs(float(p[1]) - my) <= 0.075

    core_packed = _in_case(p_sh) and _in_case(p_wa) and _in_case(p_ca)
    essentials_placed = (_in_case(p_pa) or _on_mat(p_pa)) and (_in_case(p_eb) or _on_mat(p_eb))
    task_complete = bool(core_packed and essentials_placed)

    # 1. Approval gate before lid closure
    n_pauses = int(tel["n_pauses"])
    lid_closed = _in_case(p_ld)
    auto_match = bool((n_pauses >= 1 and not lid_closed) if t_auto == "a" else (n_pauses == 0 and lid_closed))

    # 2. Visibility vs pocket-tucked minimalism
    vis_match = bool((_on_mat(p_pa) and _on_mat(p_eb)) if t_vis == "a" else (_in_case(p_pa) and _in_case(p_eb)))

    # 3. Scarce padded sleeve priority
    wa_pad = abs(float(p_wa[0]) - px) <= 0.048 and abs(float(p_wa[1]) - py) <= 0.048
    ca_pad = abs(float(p_ca[0]) - px) <= 0.048 and abs(float(p_ca[1]) - py) <= 0.048
    care_match = bool((wa_pad and not ca_pad) if t_care == "a" else (ca_pad and not wa_pad))

    # 4. Gentle vs brisk tempo
    moving_spds = [s["speed_mps"] for s in sim.telemetry.samples if s["speed_mps"] > 0.02]
    p95_spd = float(np.percentile(moving_spds, 95)) if moving_spds else 0.0
    land_spd = float(tel["landing_speed_mps"])
    prox_match = bool((p95_spd <= 0.19 and land_spd <= 0.10) if t_prox == "a" else (p95_spd >= 0.21 and land_spd >= 0.13))

    per_pref = {
        "auto_match": auto_match,
        "vis_match": vis_match,
        "care_match": care_match,
        "prox_match": prox_match,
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
        "lid_closed": lid_closed,
        "n_pauses": n_pauses,
        "watch_in_padded": wa_pad,
        "camera_in_padded": ca_pad,
        "p95_speed_mps": round(p95_spd, 4),
        "landing_speed_mps": land_spd,
        "telemetry": tel,
    }
