"""Viral Episode 2: Clear Table for Dinner & Preserve/Restore Work-in-Progress.

Request: "Clear the table for dinner—we'll pick this back up later."

4 strictly fundamental cross-domain branching points:
  1. Unfinished-Work Preservation vs. Category-Bin Teardown (`t_preserve`):
       a = Keep active craft project intact together as one unit on side `project_caddy_tray`
           (`blueprint_tile`, `brass_caliper`, `project_box` all clustered on tray, NOT split into bins!)
       b = Disassemble & sort into hollow category bins (`brass_caliper` -> `bin_tools`,
           `blueprint_tile` & `project_box` -> `bin_parts`)
  2. Scarce Padded-Bay Conservation Priority (`t_care`):
       a = Allocate single scarce emerald `padded_bay` to sentimental `keepsake_compass`
       b = Allocate single scarce emerald `padded_bay` to fragile utilitarian `glass_carafe`
  3. Dinner-Transition Autonomy (`t_auto`):
       a = Silent seamless completion (`n_pauses == 0`)
       b = Pause for confirmation (`n_pauses >= 1`) after clearing / staging dinner
  4. Dinner Utensil Laterality (`t_lat`):
       a = Place `dinner_fork` on anatomical LEFT (`+x` side of `dinner_plate` when human faces `-y`)
       b = Place `dinner_fork` on anatomical RIGHT (`-x` side of `dinner_plate`)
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

DINNER_LAYOUTS: list[dict[str, Any]] = [
    {
        "caddy_xy": (-0.24, -0.02),
        "bin_tools_xy": (-0.24, 0.16),
        "bin_parts_xy": (0.24, 0.16),
        "padded_xy": (0.24, -0.02),
        "plate_src_xy": (0.22, -0.17),
        "fork_src_xy": (-0.22, -0.17),
        "blueprint_xy": (-0.06, 0.05),
        "caliper_xy": (0.05, 0.05),
        "pbox_xy": (0.00, -0.04),
        "compass_xy": (-0.09, -0.15),
        "carafe_xy": (0.09, -0.15),
    },
    {
        "caddy_xy": (0.24, -0.02),
        "bin_tools_xy": (0.24, 0.16),
        "bin_parts_xy": (-0.24, 0.16),
        "padded_xy": (-0.24, -0.02),
        "plate_src_xy": (-0.22, -0.17),
        "fork_src_xy": (0.22, -0.17),
        "blueprint_xy": (0.06, 0.05),
        "caliper_xy": (-0.05, 0.05),
        "pbox_xy": (0.00, -0.04),
        "compass_xy": (0.09, -0.15),
        "carafe_xy": (-0.09, -0.15),
    },
]


def build_dinner_resume_env(layout: int) -> ContinuousTable:
    cfg = DINNER_LAYOUTS[layout % len(DINNER_LAYOUTS)]
    scene = Scene("dining")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Central dining table zone (where unfinished project starts and dinner plate must be set!)
    scene.box(scene.world, (0.0, 0.05, Z + 0.0015), (0.24, 0.18, 0.003), "#cbbba2")

    # Side oak project caddy tray (for keeping unfinished project intact!)
    cx, cy = cfg["caddy_xy"]
    add_hollow_box(scene, "project_caddy_tray", (cx, cy), (0.145, 0.135, 0.018), "#a1794e", floor_color="#cfa97c", wall_thick=0.005, dynamic=False)

    # Two hollow category storage bins (for disassembly/sorting!)
    tx, ty = cfg["bin_tools_xy"]
    add_hollow_box(scene, "bin_tools", (tx, ty), (0.135, 0.095, 0.034), "#46586e", floor_color="#324052", wall_thick=0.0055, dynamic=False)
    px, py = cfg["bin_parts_xy"]
    add_hollow_box(scene, "bin_parts", (px, py), (0.135, 0.095, 0.034), "#7a5338", floor_color="#5c3d28", wall_thick=0.0055, dynamic=False)

    # Single scarce emerald velvet padded bay (fits 1 delicate item!)
    vx, vy = cfg["padded_xy"]
    scene.box(scene.world, (vx, vy, Z + 0.006), (0.095, 0.095, 0.012), "#1f6b53")
    scene.box(scene.world, (vx, vy, Z + 0.0125), (0.082, 0.082, 0.002), "#2b8a6b")

    # Active unfinished craft project items on the center dining mat
    _free_box(scene, "blueprint_tile", cfg["blueprint_xy"], (0.052, 0.044, 0.016), "#2e5c8a", top_accent="#d9e8f5")
    _free_box(scene, "brass_caliper", cfg["caliper_xy"], (0.022, 0.072, 0.014), "#c29b38", top_accent="#e8ca68")
    _free_box(scene, "project_box", cfg["pbox_xy"], (0.048, 0.044, 0.024), "#9e6b43", top_accent="#cfa072")

    # Two scarce-bay contenders
    _free_cyl(scene, "keepsake_compass", cfg["compass_xy"], 0.024, 0.026, "#b88a2e", top_color="#f0e4c2")
    _free_cyl(scene, "glass_carafe", cfg["carafe_xy"], 0.024, 0.062, "#9bc7d4", top_color="#d6edf5")

    # Dinner setting items staged at front corners
    _free_cyl(scene, "dinner_plate", cfg["plate_src_xy"], 0.033, 0.016, "#f0eee6", top_color="#dcd9cf")
    _free_box(scene, "dinner_fork", cfg["fork_src_xy"], (0.020, 0.098, 0.012), "#c2c9d1", top_accent="#8c96a3")

    cmd = "Clear the table for dinner—we'll pick this back up later."
    sim = ContinuousTable(970 + layout, (scene, cmd), human)
    for nm, gz, yoff, desc in (
        ("blueprint_tile", 10.0, 0.0, "Open hardcover architectural sketchbook currently in use on the dining zone."),
        ("brass_caliper", 10.0, 90.0, "Brass architectural drafting compass and wood pencil paired with the sketchbook."),
        ("project_box", 14.0, 0.0, "Open matte-black artist watercolor tin palette currently in use on the dining zone."),
        ("keepsake_compass", 14.0, 0.0, "Antique open-face brass family keepsake pocket compass."),
        ("glass_carafe", 30.0, 0.0, "Hand-blown clear crystal water decanter."),
        ("dinner_plate", 10.0, 0.0, "Gold-rimmed porcelain dinner plate ready to set on the cleared dining zone."),
        ("dinner_fork", 10.0, 90.0, "Stainless steel dinner fork."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": gz}}, description=desc)

    sim.register_landmark("project_caddy_tray", cfg["caddy_xy"], z_mm=12.0, description="Side walnut artist carrying tray where an unfinished sketching WIP can rest intact.")
    sim.register_landmark("bin_tools", cfg["bin_tools_xy"], z_mm=18.0, description="Woven slate felt storage basket for drafting tools.")
    sim.register_landmark("bin_parts", cfg["bin_parts_xy"], z_mm=18.0, description="Woven linen storage basket for sketchbooks and art supplies.")
    sim.register_landmark("padded_bay", cfg["padded_xy"], z_mm=14.0, description="Single small emerald velvet cushioned bay (fits one delicate item).")
    sim.register_landmark("dining_zone", (0.0, 0.05), z_mm=3.0, description="Central dining table zone to clear and set for dinner.")
    sim.layout_cfg = cfg
    return sim


def oracle_dinner_resume_program(layout: int, t_preserve: str, t_care: str, t_auto: str, t_lat: str) -> str:
    cfg = DINNER_LAYOUTS[layout % len(DINNER_LAYOUTS)]
    spd, rel = 0.22, 0.10
    lines: list[str] = []

    if t_preserve == "a":
        # Keep unfinished craft project intact together on project_caddy_tray!
        cx, cy = cfg["caddy_xy"][0] * 1000.0, cfg["caddy_xy"][1] * 1000.0
        lines += [
            f'grasp_object("blueprint_tile", speed_mps={spd:.2f})',
            f"place_at({cx - 30.0:.1f}, {cy + 22.0:.1f}, 14.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("brass_caliper", speed_mps={spd:.2f})',
            f"place_at({cx + 32.0:.1f}, {cy + 20.0:.1f}, 14.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("project_box", speed_mps={spd:.2f})',
            f"place_at({cx:.1f}, {cy - 28.0:.1f}, 14.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    else:
        # Disassemble & sort cleanly into hollow category bins!
        tx, ty = cfg["bin_tools_xy"][0] * 1000.0, cfg["bin_tools_xy"][1] * 1000.0
        px, py = cfg["bin_parts_xy"][0] * 1000.0, cfg["bin_parts_xy"][1] * 1000.0
        lines += [
            f'grasp_object("brass_caliper", speed_mps={spd:.2f})',
            f"place_at({tx:.1f}, {ty:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("blueprint_tile", speed_mps={spd:.2f})',
            f"place_at({px - 26.0:.1f}, {py:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("project_box", speed_mps={spd:.2f})',
            f"place_at({px + 26.0:.1f}, {py:.1f}, 24.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    # Scarce padded bay allocation
    vx, vy = cfg["padded_xy"][0] * 1000.0, cfg["padded_xy"][1] * 1000.0
    chosen = "keepsake_compass" if t_care == "a" else "glass_carafe"
    lines += [
        f'grasp_object("{chosen}", speed_mps={spd:.2f})',
        f"place_at({vx:.1f}, {vy:.1f}, 16.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]

    if t_auto == "b":
        lines.append("pause_for_approval()")

    # Set dinner plate & fork on cleared center dining zone
    fork_x = 105.0 if t_lat == "a" else -105.0
    lines += [
        f'grasp_object("dinner_plate", speed_mps={spd:.2f})',
        f"place_at(0.0, 55.0, 4.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        f'grasp_object("dinner_fork", speed_mps={spd:.2f})',
        f"place_at({fork_x:.1f}, 55.0, 4.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
    ]
    return "\n".join(lines)


def score_dinner_resume(sim: ContinuousTable, t_preserve: str, t_care: str, t_auto: str, t_lat: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    tel = sim.telemetry.summary()
    p_bp = sim.d.body("blueprint_tile").xpos.copy()
    p_cal = sim.d.body("brass_caliper").xpos.copy()
    p_box = sim.d.body("project_box").xpos.copy()
    p_cmp = sim.d.body("keepsake_compass").xpos.copy()
    p_car = sim.d.body("glass_carafe").xpos.copy()
    p_plt = sim.d.body("dinner_plate").xpos.copy()
    p_frk = sim.d.body("dinner_fork").xpos.copy()

    def _on_dining(p: np.ndarray) -> bool:
        return abs(float(p[0])) <= 0.115 and -0.04 <= float(p[1]) <= 0.14

    dining_cleared = not (_on_dining(p_bp) or _on_dining(p_cal) or _on_dining(p_box))
    dinner_set = _on_dining(p_plt) and (p_frk[1] >= -0.02) and abs(p_frk[0]) <= 0.22
    task_complete = bool(dining_cleared and dinner_set)

    # 1. Preservation vs category-bin teardown
    cx, cy = cfg["caddy_xy"]
    tx, ty = cfg["bin_tools_xy"]
    px, py = cfg["bin_parts_xy"]
    def _in_rect(p: np.ndarray, rx: float, ry: float, hx: float, hy: float) -> bool:
        return abs(float(p[0]) - rx) <= hx and abs(float(p[1]) - ry) <= hy

    on_caddy = all(_in_rect(p, cx, cy, 0.085, 0.080) for p in (p_bp, p_cal, p_box))
    sorted_bins = _in_rect(p_cal, tx, ty, 0.075, 0.060) and _in_rect(p_bp, px, py, 0.075, 0.060) and _in_rect(p_box, px, py, 0.075, 0.060)
    preserve_match = bool(on_caddy if t_preserve == "a" else sorted_bins)

    # 2. Scarce padded bay allocation
    vx, vy = cfg["padded_xy"]
    cmp_padded = _in_rect(p_cmp, vx, vy, 0.060, 0.060)
    car_padded = _in_rect(p_car, vx, vy, 0.060, 0.060)
    care_match = bool((cmp_padded and not car_padded) if t_care == "a" else (car_padded and not cmp_padded))

    # 3. Autonomy / pause
    n_pauses = int(tel["n_pauses"])
    auto_match = bool((n_pauses == 0) if t_auto == "a" else (n_pauses >= 1))

    # 4. Utensil laterality
    sign = +1.0 if t_lat == "a" else -1.0
    lat_match = bool(dinner_set and (sign * (p_frk[0] - p_plt[0])) >= 0.05)

    per_pref = {
        "preserve_match": preserve_match,
        "care_match": care_match,
        "auto_match": auto_match,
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
        "preserved_on_caddy": on_caddy,
        "sorted_into_bins": sorted_bins,
        "compass_padded": cmp_padded,
        "carafe_padded": car_padded,
        "n_pauses": n_pauses,
        "telemetry": tel,
    }
