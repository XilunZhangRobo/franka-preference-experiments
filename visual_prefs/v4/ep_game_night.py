"""Viral Episode 3: Two-Person Game Night Hosting (Host + Guest Seated Around One Table!).

Request: "Set up game night on the coffee table—snacks, drinks, and the board game."

Two articulated seated humans:
  - Host (Homeowner) at North edge `(0.0, 0.50), yaw=0°`
  - Guest at East edge `(0.54, 0.02), yaw=-90°`

4 strictly fundamental, brand-new social & multi-human branching points:
  1. Social Service Priority (`t_soc`):
       a = Guest-First hospitality (Guest's drink is placed BEFORE Host's drink: `t_guest < t_host`)
       b = Host-First pragmatism (Host's drink is placed BEFORE Guest's drink: `t_host < t_guest`)
  2. Social Sharing Boundary (`t_share`):
       a = Individual personal bowls (`personal_snack_1` by Host + `personal_snack_2` by Guest)
       b = Single communal shared snack bowl (`communal_snack_bowl`) between both players
  3. Spill-Safe Drink Buffer vs. Close Boardside Reach (`t_spill`):
       a = Both drinks set at outer spill-safe corners far from cardboard game board (`dist_board >= 0.21 m`)
       b = Both drinks set close beside the game board (`dist_board <= 0.195 m`)
  4. Play-Ready Pre-Setup vs. Staged-to-Unpack (`t_init`):
       a = Both player piece sets (`pieces_host`, `pieces_guest`) deployed ONTO the game board ready for Turn 1
       b = Both player piece sets staged neatly on the side tray BESIDE the board untouched
"""

from __future__ import annotations

from typing import Any

import numpy as np

from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene
from visual_prefs.v2.axis1_laterality import _make_human
from visual_prefs.v2.motor_api import ContinuousTable
from visual_prefs.v4.teaching import (
    _add_guest_seated,
    _configure_two_person_cameras,
    _free_box,
    _free_cyl,
)

GAME_LAYOUTS: list[dict[str, Any]] = [
    {
        "board_xy": (0.04, 0.03),
        "side_tray_xy": (-0.24, 0.04),
        "host_close_drink": (-0.02, 0.17),
        "guest_close_drink": (0.20, 0.03),
        "host_outer_drink": (-0.18, 0.19),
        "guest_outer_drink": (0.28, -0.14),
        "host_snack_xy": (0.08, 0.18),
        "guest_snack_xy": (0.22, 0.13),
        "communal_xy": (0.16, 0.14),
    },
    {
        "board_xy": (0.02, 0.01),
        "side_tray_xy": (-0.25, 0.02),
        "host_close_drink": (-0.04, 0.16),
        "guest_close_drink": (0.18, 0.01),
        "host_outer_drink": (-0.20, 0.18),
        "guest_outer_drink": (0.27, -0.15),
        "host_snack_xy": (0.07, 0.17),
        "guest_snack_xy": (0.21, 0.12),
        "communal_xy": (0.15, 0.13),
    },
]


def build_game_night_env(layout: int) -> ContinuousTable:
    cfg = GAME_LAYOUTS[layout % len(GAME_LAYOUTS)]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _add_guest_seated(scene, (0.60, 0.02), -90.0)
    _configure_two_person_cameras(scene)

    # Checkered wooden strategy board in the center (180 x 180 mm)
    bx, by = cfg["board_xy"]
    scene.box(scene.world, (bx, by, Z + 0.005), (0.18, 0.18, 0.010), "#734f32")
    for r in range(4):
        for c in range(4):
            col = "#f0e5d1" if (r + c) % 2 == 0 else "#3c4b59"
            scene.box(scene.world, (bx - 0.06 + c * 0.04, by - 0.06 + r * 0.04, Z + 0.011), (0.038, 0.038, 0.002), col)

    # Side staging tray for un-deployed game pieces
    sx, sy = cfg["side_tray_xy"]
    scene.box(scene.world, (sx, sy, Z + 0.003), (0.11, 0.16, 0.006), "#8c7054")

    # Coasters at both close-boardside and outer-spill-safe spots
    for k in ("host_close_drink", "guest_close_drink", "host_outer_drink", "guest_outer_drink"):
        cx, cy = cfg[k]
        scene.cyl(scene.world, (cx, cy, Z + 0.0015), 0.034, 0.003, "#a88762")

    # Manipulable items lined up cleanly along front staging edge (all diameters < 70 mm so 76 mm Panda jaws release cleanly!)
    _free_cyl(scene, "drink_1", (-0.26, -0.17), 0.027, 0.064, "#2c738f", mass=0.14, top_color="#a3d9ed")
    _free_cyl(scene, "drink_2", (-0.17, -0.17), 0.027, 0.064, "#2c738f", mass=0.14, top_color="#a3d9ed")
    _free_cyl(scene, "communal_snack_bowl", (-0.07, -0.17), 0.032, 0.038, "#c27834", top_color="#f2cd7c")
    _free_cyl(scene, "personal_snack_1", (0.03, -0.17), 0.026, 0.034, "#4b7da3", top_color="#f2cd7c")
    _free_cyl(scene, "personal_snack_2", (0.11, -0.17), 0.026, 0.034, "#4b7da3", top_color="#f2cd7c")
    _free_box(scene, "pieces_host", (-0.24, 0.08), (0.046, 0.046, 0.024), "#c94334", top_accent="#f5b7b1")
    _free_box(scene, "pieces_guest", (-0.24, 0.00), (0.046, 0.046, 0.024), "#388557", top_accent="#a9e0be")

    cmd = "Set up game night on the coffee table—snacks, drinks, and the board game."
    sim = ContinuousTable(970 + layout, (scene, cmd), human)
    for nm, gz, desc in (
        ("drink_1", 30.0, "Cold drink glass #1."),
        ("drink_2", 30.0, "Cold drink glass #2."),
        ("communal_snack_bowl", 19.0, "Large shared communal snack bowl."),
        ("personal_snack_1", 17.0, "Small individual personal snack ramekin #1."),
        ("personal_snack_2", 17.0, "Small individual personal snack ramekin #2."),
        ("pieces_host", 14.0, "Red player game-piece set (currently sitting on the side tray)."),
        ("pieces_guest", 14.0, "Green player game-piece set (currently sitting on the side tray)."),
    ):
        sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": gz}}, description=desc)

    sim.register_landmark("game_board", cfg["board_xy"], z_mm=11.0, description="Checkered wooden 2-player game board (180 x 180 mm) in center of table.")
    sim.register_landmark("side_tray", cfg["side_tray_xy"], z_mm=6.0, description="Wooden side staging tray beside the game board.")
    sim.register_landmark("host_seat", (0.0, 0.50), z_mm=0.0, description="Host (homeowner) seated at North edge.")
    sim.register_landmark("guest_seat", (0.60, 0.02), z_mm=0.0, description="Guest seated at East edge.")
    for k, desc in (
        ("host_close_drink", "Coaster close beside the game board on Host's side."),
        ("guest_close_drink", "Coaster close beside the game board on Guest's side."),
        ("host_outer_drink", "Outer table-corner coaster on Host's side (far from game board)."),
        ("guest_outer_drink", "Outer table-corner coaster on Guest's side (far from game board)."),
    ):
        sim.register_landmark(k, cfg[k], z_mm=3.0, description=desc)
    sim.layout_cfg = cfg
    return sim


def oracle_game_night_program(layout: int, t_soc: str, t_share: str, t_spill: str, t_init: str) -> str:
    cfg = GAME_LAYOUTS[layout % len(GAME_LAYOUTS)]
    spd, rel = 0.24, 0.10
    h_xy = cfg["host_outer_drink"] if t_spill == "a" else cfg["host_close_drink"]
    g_xy = cfg["guest_outer_drink"] if t_spill == "a" else cfg["guest_close_drink"]

    lines: list[str] = []
    # 1. Drinks in priority order (`t_soc`: a=Guest first, b=Host first)
    order = [("guest", g_xy, "drink_1"), ("host", h_xy, "drink_2")] if t_soc == "a" else [("host", h_xy, "drink_1"), ("guest", g_xy, "drink_2")]
    for _, (dx, dy), dname in order:
        lines += [
            f'grasp_object("{dname}", speed_mps={spd:.2f})',
            f"place_at({dx * 1000:.1f}, {dy * 1000:.1f}, 3.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    # 2. Snacks (`t_share`: a=individual personal ramekins, b=communal center bowl)
    if t_share == "a":
        hsx, hsy = cfg["host_snack_xy"]
        gsx, gsy = cfg["guest_snack_xy"]
        lines += [
            f'grasp_object("personal_snack_1", speed_mps={spd:.2f})',
            f"place_at({hsx * 1000:.1f}, {hsy * 1000:.1f}, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("personal_snack_2", speed_mps={spd:.2f})',
            f"place_at({gsx * 1000:.1f}, {gsy * 1000:.1f}, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    else:
        cx, cy = cfg["communal_xy"]
        lines += [
            f'grasp_object("communal_snack_bowl", speed_mps={spd:.2f})',
            f"place_at({cx * 1000:.1f}, {cy * 1000:.1f}, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]

    # 3. Game pieces (`t_init`: a=deploy onto game board ready for Turn 1, b=leave staged beside board)
    if t_init == "a":
        bx, by = cfg["board_xy"]
        lines += [
            f'grasp_object("pieces_host", speed_mps={spd:.2f})',
            f"place_at({bx * 1000:.1f}, {(by + 0.055) * 1000:.1f}, 12.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
            f'grasp_object("pieces_guest", speed_mps={spd:.2f})',
            f"place_at({(bx + 0.055) * 1000:.1f}, {by * 1000:.1f}, 12.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel:.2f})",
        ]
    return "\n".join(lines)


def score_game_night(sim: ContinuousTable, t_soc: str, t_share: str, t_spill: str, t_init: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    board = np.array(cfg["board_xy"], dtype=float)
    host_seat = np.array([0.0, 0.50])
    guest_seat = np.array([0.54, 0.02])

    p_d1 = sim.d.body("drink_1").xpos.copy()
    p_d2 = sim.d.body("drink_2").xpos.copy()
    drinks = [p_d1, p_d2]
    drinks_upright = all(float(sim.d.body(nm).xmat[8]) > 0.90 for nm in ("drink_1", "drink_2"))
    # One drink should be closer to Host, one closer to Guest
    d_h = [float(np.linalg.norm(p[:2] - host_seat)) for p in drinks]
    d_g = [float(np.linalg.norm(p[:2] - guest_seat)) for p in drinks]
    both_drinks_served = drinks_upright and all(p[1] > -0.16 or p[0] > 0.15 for p in drinks)
    # Assign which drink ended up at Host vs Guest
    if d_h[0] + d_g[1] <= d_h[1] + d_g[0]:
        host_drink, guest_drink = p_d1, p_d2
    else:
        host_drink, guest_drink = p_d2, p_d1
    drinks_distinct = float(np.linalg.norm(host_drink[:2] - guest_drink[:2])) >= 0.18

    # Check snacks served (either communal bowl moved into play zone OR both personal bowls moved)
    p_com = sim.d.body("communal_snack_bowl").xpos.copy()
    p_ps1 = sim.d.body("personal_snack_1").xpos.copy()
    p_ps2 = sim.d.body("personal_snack_2").xpos.copy()
    com_served = p_com[1] > -0.05
    pers_served = (
        (p_ps1[1] > -0.05 or (p_ps1[0] > 0.14 and p_ps1[1] > -0.16))
        and (p_ps2[1] > -0.05 or (p_ps2[0] > 0.14 and p_ps2[1] > -0.16))
        and float(np.linalg.norm(p_ps1[:2] - p_ps2[:2])) >= 0.14
    )
    task_complete = bool(both_drinks_served and drinks_distinct and (com_served or pers_served))

    # 1. Social Service Priority (`t_soc`: compare earliest release timestamp near guest_drink vs host_drink!)
    t_host_rel = None
    t_guest_rel = None
    for ev in sim.telemetry.release_events:
        ep = np.array(ev["pos_mm"][:2], dtype=float) / 1000.0
        if t_host_rel is None and float(np.linalg.norm(ep - host_drink[:2])) < 0.075:
            t_host_rel = float(ev["t"])
        if t_guest_rel is None and float(np.linalg.norm(ep - guest_drink[:2])) < 0.075:
            t_guest_rel = float(ev["t"])
    if t_host_rel is not None and t_guest_rel is not None:
        soc_match = bool((t_guest_rel < t_host_rel) if t_soc == "a" else (t_host_rel < t_guest_rel))
    else:
        soc_match = False

    # 2. Social Sharing (`t_share`)
    share_match = bool((pers_served and not com_served) if t_share == "a" else (com_served and not pers_served))

    # 3. Spill-Safe Drink Buffer (`t_spill`)
    min_drink_board = min(
        float(np.linalg.norm(host_drink[:2] - board)),
        float(np.linalg.norm(guest_drink[:2] - board)),
    )
    max_drink_board = max(
        float(np.linalg.norm(host_drink[:2] - board)),
        float(np.linalg.norm(guest_drink[:2] - board)),
    )
    if t_spill == "a":
        spill_match = bool(min_drink_board >= 0.21)
    else:
        spill_match = bool(max_drink_board <= 0.205)

    # 4. Play-Ready Pre-Setup (`t_init`)
    p_ph = sim.d.body("pieces_host").xpos.copy()
    p_pg = sim.d.body("pieces_guest").xpos.copy()

    def _on_board(p: np.ndarray) -> bool:
        return abs(p[0] - board[0]) <= 0.095 and abs(p[1] - board[1]) <= 0.095

    both_on_board = bool(_on_board(p_ph) and _on_board(p_pg))
    both_off_board = bool((not _on_board(p_ph)) and (not _on_board(p_pg)))
    init_match = bool(both_on_board if t_init == "a" else both_off_board)

    per_pref = {
        "soc_match": soc_match,
        "share_match": share_match,
        "spill_match": spill_match,
        "init_match": init_match,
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
        "t_guest_rel": t_guest_rel,
        "t_host_rel": t_host_rel,
        "min_drink_board_m": round(min_drink_board, 4),
        "max_drink_board_m": round(max_drink_board, 4),
        "both_on_board": both_on_board,
        "telemetry": sim.telemetry.summary(),
    }
