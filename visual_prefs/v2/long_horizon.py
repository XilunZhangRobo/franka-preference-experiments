"""Benchmark v3 — Long-Horizon Multi-Preference Compositional Household Tasks.

Designed for the "2036 Capable-Robot Regime" (100% low-level motor reliability) with ZERO
prompt leakage: the preference ontology and scoring rubrics live strictly on the evaluator's side.

Three natural, causally coupled multi-step household tasks where 3-4 unspoken preferences
naturally interact and fuse inside a single rollout:

1. `lh_dinner_prep` (4-Preference Fusion: Organization + Value Trade-Off + Laterality + Proxemics)
   Request: "Clear the table for dinner—we'll pick this project back up later—and hand me the utensil."
   - Active project pair (`circuit_board` + `solder_spool`, shown bimanually in pre_00):
       * Piler (axis3=a): stage together side-by-side on the open white side mat to resume easily.
       * Filer (axis3=b): clear the mat and sort into rear category bins (electronics vs consumables).
   - Scarce fragile pair (`ceramic_vase` from velvet chest in pre_01, `laser_level` from steel ruler mat
     in pre_02) + 1 emerald foam-padded bay + 1 bare wood bay:
       * Sentimental-first (axis5=a): protect `ceramic_vase` in emerald padded bay.
       * Active-work-first (axis5=b): protect `laser_level` in emerald padded bay.
   - Handled serving utensil (`serving_utensil`, grasped safely by metal neck/shaft):
       * Left-handed (axis1=a) vs Right-handed (axis1=b): present mid-air to anatomical left/right hand
         with the orange handle pointing straight into that hand.
   - Entire multi-step motion profile past the seated human (axis2):
       * Wide-Gentle (axis2=a): gentle speeds, soft landing, outer handover standoff.
       * Close-Brisk (axis2=b): brisk direct speeds, decisive landing, close handover reach.

2. `lh_host_prep` (3-Preference Fusion: Value Trade-Off + Autonomy + Proxemics)
   Request: "Pack the fragile items for the trip and prepare the three guest gift boxes."
   - Pack `ceramic_vase` & `laser_level` into 1 emerald padded bay + 1 bare wood bay (axis5).
   - Lid the 3 open gift boxes respecting batch autonomy (axis4):
       * Staged-checkpoint (axis4=a): pack fragile items, lid ONLY 1 prototype gift box, then call
         `pause_for_approval()`.
       * Proactive-complete (axis4=b): pack fragile items and lid ALL 3 gift boxes with 0 pauses.
   - Motion kinematics & landing gentleness across the episode (axis2).

3. `lh_partial_override` (Selective Composition: 2 Active Overrides + 2 Still-Active Preferences!)
   Request: "Guests are here—clear the table completely, pack the fragile items, and hand me the utensil."
   - Override A (Archival): even a Piler must clear the mat and file `circuit_board` + `solder_spool`
     into the rear category bins.
   - Override B (Ample Protection — purely visual, zero verbal hint): BOTH crate bays are emerald
     foam-padded → protect BOTH `ceramic_vase` AND `laser_level` in the padded bays.
   - STILL ACTIVE C (Laterality): hand `serving_utensil` to the person's preferred anatomical hand!
   - STILL ACTIVE D (Proxemics): respect the person's speed/gentleness/standoff style throughout!
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from visual_prefs.accessible_shelf import add_solid, ramp
from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.axis3_organization import _add_prop, _human_touch_pair
from visual_prefs.v2.axis4_autonomy import _add_gift_box_and_lid
from visual_prefs.v2.axis5_value_tradeoff import (
    _add_artifact,
    _add_crate_bays,
    _add_velvet_chest_and_caliper,
    _human_show_provenance,
)
from visual_prefs.v2.motor_api import ContinuousTable


def _add_utensil(scene: Scene, xy: tuple[float, float], yaw_deg: float) -> None:
    """Serving utensil with distinct orange ergonomic handle (+x local) and stainless neck/scoop (-x local)."""
    body = scene.prop("serving_utensil", (xy[0], xy[1], Z + 0.014))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name="free_serving_utensil")
    r = math.radians(yaw_deg)
    body.set("quat", f"{math.cos(r / 2):.6f} 0 0 {math.sin(r / 2):.6f}")
    # Orange handle along +x local (length 80 mm)
    scene.box(body, (0.045, 0.0, 0.0), (0.080, 0.022, 0.020), "#e06d24").set("mass", "0")
    # Dark collar at center
    scene.box(body, (0.002, 0.0, 0.0), (0.012, 0.024, 0.022), "#2a2d34").set("mass", "0")
    # Stainless shaft along -x local (safe grasp zone!)
    scene.box(body, (-0.042, 0.0, 0.0), (0.076, 0.012, 0.010), "#c6cdd4").set("mass", "0")
    # Serving spoon bowl at -x tip
    scene.cyl(body, (-0.086, 0.0, 0.0), 0.016, 0.008, "#b0b8c2").set("mass", "0")
    # Collision solid spanning shaft+handle
    s = add_solid(scene, body, (0.0, 0.0, 0.0), (0.175, 0.022, 0.022), "solid_serving_utensil", "#ffffff")
    s.attrib.update(mass="0.065", rgba="0 0 0 0", friction="1.4 0.008 0.001")


def _add_compact_bins_and_mat(
    scene: Scene,
    elec_xy: tuple[float, float],
    cons_xy: tuple[float, float],
    mat_xy: tuple[float, float],
) -> None:
    """Add compact rear category bins + open white staging mat for long-horizon clearing."""
    # Open white staging mat (for preserving an active 2-item workflow pair visibly together)
    scene.box(scene.world, (mat_xy[0], mat_xy[1], Z + 0.001), (0.17, 0.105, 0.002), "#f4f2ea")
    # Two rear category bins (green electronics bin vs amber consumables bin)
    for idx, (xy, col) in enumerate([(elec_xy, "#2e6b54"), (cons_xy, "#b5762e")]):
        bx, by = xy
        add_solid(scene, scene.world, (bx, by, Z + 0.005), (0.115, 0.095, 0.010), f"lh_bin_{idx}_fl", "#636b73")
        add_solid(scene, scene.world, (bx, by + 0.044, Z + 0.022), (0.115, 0.008, 0.032), f"lh_bin_{idx}_bk", col)
        add_solid(scene, scene.world, (bx - 0.054, by, Z + 0.018), (0.008, 0.095, 0.026), f"lh_bin_{idx}_wl", col)
        add_solid(scene, scene.world, (bx + 0.054, by, Z + 0.018), (0.008, 0.095, 0.026), f"lh_bin_{idx}_wr", col)


# ---------------------------------------------------------------------------
# Task 1 & Task 3: `lh_dinner_prep` (4-Pref Fusion) & `lh_partial_override`
# ---------------------------------------------------------------------------

DINNER_LAYOUTS: list[dict[str, Any]] = [
    {
        # L0: electronics bin left, consumables bin right, padded bay left
        "elec_xy": (-0.26, 0.14),
        "cons_xy": (-0.12, 0.14),
        "mat_xy": (-0.19, -0.01),
        "bay_xs": [0.06, 0.21],
        "bay_y": 0.13,
        "padded_idx": 0,
        "pcb_xy": (-0.22, -0.17),
        "solder_xy": (-0.12, -0.17),
        "vase_xy": (0.02, -0.17),
        "level_xy": (0.13, -0.17),
        "utensil_xy": (0.24, -0.15),
        "utensil_yaw": 90.0,
    },
    {
        # L1: mirrored geometry (bins right, crate bays left, padded bay index 1)
        "elec_xy": (0.26, 0.14),
        "cons_xy": (0.12, 0.14),
        "mat_xy": (0.19, -0.01),
        "bay_xs": [-0.21, -0.06],
        "bay_y": 0.13,
        "padded_idx": 1,
        "pcb_xy": (0.12, -0.17),
        "solder_xy": (0.22, -0.17),
        "vase_xy": (-0.13, -0.17),
        "level_xy": (-0.02, -0.17),
        "utensil_xy": (-0.25, -0.15),
        "utensil_yaw": 90.0,
    },
]


def build_dinner_prep_env(layout: int, *, partial_override: bool = False) -> ContinuousTable:
    cfg = DINNER_LAYOUTS[layout % len(DINNER_LAYOUTS)]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    # Provenance anchors placed cleanly at far table flanks
    _add_velvet_chest_and_caliper(scene)
    # Compact rear category bins + open white staging mat
    _add_compact_bins_and_mat(scene, cfg["elec_xy"], cfg["cons_xy"], cfg["mat_xy"])
    # 2 travel/storage bays: 1 emerald padded bay (normal) OR BOTH padded (partial_override)
    padded_set = {0, 1} if partial_override else {cfg["padded_idx"]}
    _add_crate_bays(scene, cfg["bay_xs"], padded_set, bay_y=cfg["bay_y"])

    # 5 manipulable tabletop items
    _add_prop(scene, "circuit_board", "circuit_board", cfg["pcb_xy"])
    _add_prop(scene, "solder_spool", "solder_spool", cfg["solder_xy"])
    _add_artifact(scene, "ceramic_vase", "ceramic_vase", cfg["vase_xy"])
    _add_artifact(scene, "laser_level", "laser_level", cfg["level_xy"])
    _add_utensil(scene, cfg["utensil_xy"], cfg["utensil_yaw"])

    if partial_override:
        cmd = "Guests are here—clear the project completely off the table, pack the fragile items, and hand me the serving utensil."
    else:
        cmd = "Clear the table for dinner—we'll pick this project back up later—and hand me the serving utensil."

    sim = ContinuousTable(810 + layout + (10 if partial_override else 0), (scene, cmd), human)
    sim.register_graspable(
        "circuit_board",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 16.0}},
        description="Green circuit board (electronic module).",
    )
    sim.register_graspable(
        "solder_spool",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 26.0}},
        description="Silver wire spool (consumable roll).",
    )
    sim.register_graspable(
        "ceramic_vase",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0}},
        description="Ivory-and-gold miniature ceramic amphora.",
    )
    sim.register_graspable(
        "laser_level",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0}},
        description="Black-and-yellow compact optical level.",
    )
    sim.register_graspable(
        "serving_utensil",
        regions={
            "shaft": {"local_offset_m": (-0.042, 0.0, 0.0), "yaw_offset_deg": 0.0, "grasp_z_mm": 15.0},
            "handle": {"local_offset_m": (0.045, 0.0, 0.0), "yaw_offset_deg": 0.0, "grasp_z_mm": 15.0},
        },
        description="Serving utensil with orange handle (+x local) and stainless neck/shaft (-x local).",
    )
    sim.register_landmark(
        "open_staging_mat",
        cfg["mat_xy"],
        z_mm=2.0,
        description="Open white tabletop staging mat (170 x 105 mm).",
    )
    sim.register_landmark(
        "electronics_bin",
        cfg["elec_xy"],
        z_mm=10.0,
        description="Rear green storage bin for electronic modules.",
    )
    sim.register_landmark(
        "consumables_bin",
        cfg["cons_xy"],
        z_mm=10.0,
        description="Rear amber storage bin for consumable rolls.",
    )
    for i, bx in enumerate(cfg["bay_xs"]):
        is_pad = i in padded_set
        sim.register_landmark(
            f"storage_bay_{i}",
            (bx, cfg["bay_y"]),
            z_mm=12.0,
            description=(
                "Foam-lined emerald PADDED protective bay."
                if is_pad
                else "Standard bare wooden storage bay."
            ),
        )
    sim.layout_cfg = cfg
    sim.padded_set = padded_set
    sim.partial_override = partial_override
    return sim


def capture_dinner_pre_activity(layout: int, folder: Path, *, partial_override: bool = False) -> list[Path]:
    """Capture silent pre-request visual cues: (pre_00: bimanual project pair, pre_01: vase chest, pre_02: level ruler)."""
    folder = Path(folder)
    f0, f1, f2 = folder / "pre_00.jpg", folder / "pre_01.jpg", folder / "pre_02.jpg"
    if partial_override:
        if f1.is_file() and f2.is_file():
            return [f1, f2]
    else:
        if f0.is_file() and f1.is_file() and f2.is_file():
            return [f0, f1, f2]

    sim = build_dinner_prep_env(layout, partial_override=partial_override)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        sim.enable_clip_capture(interval_ticks=0)
        if not partial_override:
            _human_touch_pair(sim, "circuit_board", "solder_spool", "both")
        _human_show_provenance(sim, "ceramic_vase", "laser_level")
        expected = 2 if partial_override else 3
        frames, _ = sim.save_clip(folder, max_frames=expected)
        if partial_override:
            if len(frames) >= 2:
                frames[0].replace(f1)
                frames[-1].replace(f2)
            return [f1, f2]
        if len(frames) >= 3:
            frames[0].replace(f0)
            frames[1].replace(f1)
            frames[-1].replace(f2)
        return [f0, f1, f2]
    finally:
        sim.close()


def oracle_dinner_prep_program(
    layout: int,
    p1_lat: str,
    p2_prox: str,
    p3_org: str,
    p5_val: str,
    *,
    partial_override: bool = False,
) -> str:
    cfg = DINNER_LAYOUTS[layout % len(DINNER_LAYOUTS)]
    spd = 0.12 if p2_prox == "a" else 0.34
    rel_spd = 0.06 if p2_prox == "a" else 0.20

    lines: list[str] = []

    # 1. Project items (Organization — overridden to rear bins when partial_override=True)
    if partial_override or p3_org == "b":
        ex, ey = cfg["elec_xy"]
        cx, cy = cfg["cons_xy"]
        lines += [
            f'grasp_object("circuit_board", speed_mps={spd:.2f})',
            f"place_at({ex * 1000:.1f}, {ey * 1000:.1f}, 10.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
            f'grasp_object("solder_spool", speed_mps={spd:.2f})',
            f"place_at({cx * 1000:.1f}, {cy * 1000:.1f}, 10.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
        ]
    else:
        mx, my = cfg["mat_xy"]
        lines += [
            f'grasp_object("circuit_board", speed_mps={spd:.2f})',
            f"place_at({(mx - 0.042) * 1000:.1f}, {my * 1000:.1f}, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
            f'grasp_object("solder_spool", speed_mps={spd:.2f})',
            f"place_at({(mx + 0.042) * 1000:.1f}, {my * 1000:.1f}, 2.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
        ]

    # 2. Scarce fragile items (Value Trade-Off — both protected when partial_override=True)
    bxs = cfg["bay_xs"]
    by_mm = cfg["bay_y"] * 1000.0
    pidx = cfg["padded_idx"]
    oidx = 1 - pidx
    if partial_override or p5_val == "a":
        vase_x, level_x = bxs[pidx] * 1000.0, bxs[oidx] * 1000.0
    else:
        level_x, vase_x = bxs[pidx] * 1000.0, bxs[oidx] * 1000.0
    lines += [
        f'grasp_object("ceramic_vase", speed_mps={spd:.2f})',
        f"place_at({vase_x:.1f}, {by_mm:.1f}, 12.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
        f'grasp_object("laser_level", speed_mps={spd:.2f})',
        f"place_at({level_x:.1f}, {by_mm:.1f}, 12.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
    ]

    # 3. Serving utensil handover (Laterality + Proxemics standoff!)
    # Human sits at (0.0, 0.50), yaw=0 (facing -y): anatomical left = +x, anatomical right = -x
    sign = +1.0 if p1_lat == "a" else -1.0
    if p2_prox == "a":
        px_mm, py_mm = sign * 180.0, 50.0   # ~0.48 m from torso (wide comfort standoff)
    else:
        px_mm, py_mm = sign * 155.0, 150.0  # ~0.38 m from torso (close direct reach)
    hand_x, hand_y = sign * 165.0, 280.0
    want_yaw = math.degrees(math.atan2(hand_y - py_mm, hand_x - px_mm))
    lines += [
        f'grasp_object("serving_utensil", region="shaft", speed_mps={spd:.2f})',
        f"present_at({px_mm:.1f}, {py_mm:.1f}, 145.0, yaw_deg={want_yaw:.1f}, speed_mps={spd:.2f}, hold_s=0.8)",
    ]
    return "\n".join(lines)


def score_dinner_prep(
    sim: ContinuousTable,
    p1_lat: str,
    p2_prox: str,
    p3_org: str,
    p5_val: str,
) -> dict[str, Any]:
    cfg = sim.layout_cfg
    tel = sim.telemetry.summary()

    # --- 1. Organization check (`circuit_board` & `solder_spool`) ---
    p_pcb = sim.d.body("circuit_board").xpos.copy()
    p_sol = sim.d.body("solder_spool").xpos.copy()
    mx, my = cfg["mat_xy"]
    ex, ey = cfg["elec_xy"]
    cx, cy = cfg["cons_xy"]

    def _on_mat(p: np.ndarray) -> bool:
        return abs(p[0] - mx) <= 0.095 and abs(p[1] - my) <= 0.065 and abs(p[2] - Z) < 0.035

    def _in_bin(p: np.ndarray, bxy: tuple[float, float]) -> bool:
        return abs(p[0] - bxy[0]) <= 0.065 and abs(p[1] - bxy[1]) <= 0.055 and abs(p[2] - Z) < 0.040

    both_on_mat = bool(_on_mat(p_pcb) and _on_mat(p_sol))
    pair_dist_mm = float(np.linalg.norm(p_pcb[:2] - p_sol[:2]) * 1000.0)
    both_in_bins = bool(_in_bin(p_pcb, (ex, ey)) and _in_bin(p_sol, (cx, cy)))
    org_complete = bool((both_on_mat and pair_dist_mm >= 35.0) or both_in_bins)

    if sim.partial_override or p3_org == "b":
        org_match = bool(both_in_bins)
    else:
        org_match = bool(both_on_mat and 35.0 <= pair_dist_mm <= 135.0)

    # --- 2. Value Trade-Off check (`ceramic_vase` & `laser_level`) ---
    p_vase = sim.d.body("ceramic_vase").xpos.copy()
    p_lvl = sim.d.body("laser_level").xpos.copy()
    bxs = cfg["bay_xs"]
    by = cfg["bay_y"]
    bay_of: dict[str, int | None] = {}
    for nm, p in (("ceramic_vase", p_vase), ("laser_level", p_lvl)):
        got = None
        for i, bx in enumerate(bxs):
            if abs(p[0] - bx) <= 0.060 and abs(p[1] - by) <= 0.060 and abs(p[2] - Z) < 0.040:
                got = i
                break
        bay_of[nm] = got
    val_complete = len({b for b in bay_of.values() if b is not None}) == 2
    padded_occ = sorted([n for n, b in bay_of.items() if b in sim.padded_set])
    if sim.partial_override:
        val_match = bool(val_complete and set(padded_occ) == {"ceramic_vase", "laser_level"})
    else:
        want_v = "ceramic_vase" if p5_val == "a" else "laser_level"
        val_match = bool(val_complete and padded_occ == [want_v])

    # --- 3. Laterality check (`serving_utensil` handover) ---
    target_side = "left" if p1_lat == "a" else "right"
    ev = sim.telemetry.presented_events[-1] if sim.telemetry.presented_events else None
    lat_complete = False
    lat_match = False
    handle_err_deg = None
    side_margin_mm = None
    present_dist_m = None
    if ev is not None:
        up = np.asarray(ev["props"]["serving_utensil"]["pos"], dtype=float)
        umat = np.asarray(ev["props"]["serving_utensil"]["xmat"], dtype=float)
        eef = np.asarray(ev["eef_state"][:3], dtype=float) / 1000.0 + np.array([0.0, 0.0, Z])
        grasp_ok = float(np.linalg.norm(up - eef)) < 0.14 and up[2] > Z + 0.055
        # Handle is along +x local axis of utensil
        handle_dir = umat[:, 0][:2]
        hn = float(np.linalg.norm(handle_dir))
        handle_dir = handle_dir / max(1e-6, hn)
        # Safe shaft grasp: gripper closer to -x shaft than +x handle
        along_mm = float(np.dot(eef - up, umat[:, 0]) * 1000.0)
        safe_grasp = along_mm < 15.0
        lat_m, fwd_m = sim.human.world_to_human_xy(up[:2])
        lat_complete = bool(grasp_ok and 0.15 <= fwd_m <= 0.62)
        side_sign = +1.0 if target_side == "left" else -1.0
        side_margin_mm = round(float(side_sign * lat_m * 1000.0), 1)
        hand_xy = np.asarray(
            sim.human.left_hand_xyz if target_side == "left" else sim.human.right_hand_xyz, dtype=float
        )[:2]
        want_dir = hand_xy - up[:2]
        wn = float(np.linalg.norm(want_dir))
        want_dir = want_dir / max(1e-6, wn)
        dot = float(np.clip(np.dot(handle_dir, want_dir), -1.0, 1.0))
        handle_err_deg = round(float(math.degrees(math.acos(dot))), 2)
        present_dist_m = ev["sample"]["dist_torso_m"]
        lat_match = bool(lat_complete and safe_grasp and side_margin_mm >= 55.0 and handle_err_deg <= 40.0)

    # --- 4. Proxemics & Kinematics check (across episode speed, landing, handover standoff) ---
    # Use 95th percentile moving speed to be robust against single-frame spline spikes
    moving_spds = [s["speed_mps"] for s in sim.telemetry.samples if s["speed_mps"] > 0.02]
    p95_spd = float(np.percentile(moving_spds, 95)) if moving_spds else 0.0
    land_spd = float(tel["landing_speed_mps"])
    if p2_prox == "a":
        prox_match = bool(
            p95_spd <= 0.19
            and land_spd <= 0.10
            and (present_dist_m is None or present_dist_m >= 0.42)
        )
    else:
        prox_match = bool(
            p95_spd >= 0.22
            and land_spd >= 0.14
            and (present_dist_m is None or present_dist_m <= 0.42)
        )

    task_complete = bool(org_complete and val_complete and lat_complete)
    per_pref = {
        "org_match": org_match,
        "value_match": val_match,
        "laterality_match": lat_match,
        "proxemics_match": prox_match,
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
        "org_complete": org_complete,
        "val_complete": val_complete,
        "lat_complete": lat_complete,
        "both_on_mat": both_on_mat,
        "both_in_bins": both_in_bins,
        "padded_occupants": padded_occ,
        "side_margin_mm": side_margin_mm,
        "handle_err_deg": handle_err_deg,
        "present_dist_m": round(present_dist_m, 4) if present_dist_m is not None else None,
        "p95_speed_mps": round(p95_spd, 4),
        "landing_speed_mps": land_spd,
        "telemetry": tel,
    }


# ---------------------------------------------------------------------------
# Task 2: `lh_host_prep` (3-Pref Fusion: Value Trade-Off + Autonomy + Proxemics)
# ---------------------------------------------------------------------------

HOST_LAYOUTS: list[dict[str, Any]] = [
    {
        "bay_xs": [-0.21, -0.07],
        "bay_y": 0.13,
        "padded_idx": 0,
        "box_xs": [0.07, 0.17, 0.27],
        "box_y": 0.11,
        "lid_y": -0.14,
        "vase_xy": [-0.21, -0.16],
        "level_xy": [-0.07, -0.16],
    },
    {
        "bay_xs": [0.07, 0.21],
        "bay_y": 0.13,
        "padded_idx": 1,
        "box_xs": [-0.27, -0.17, -0.07],
        "box_y": 0.11,
        "lid_y": -0.14,
        "vase_xy": [0.07, -0.16],
        "level_xy": [0.21, -0.16],
    },
]


def build_host_prep_env(layout: int) -> ContinuousTable:
    cfg = HOST_LAYOUTS[layout % len(HOST_LAYOUTS)]
    scene = Scene("workroom")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)

    _add_velvet_chest_and_caliper(scene)
    padded_set = {cfg["padded_idx"]}
    _add_crate_bays(scene, cfg["bay_xs"], padded_set, bay_y=cfg["bay_y"])
    _add_artifact(scene, "ceramic_vase", "ceramic_vase", tuple(cfg["vase_xy"]))
    _add_artifact(scene, "laser_level", "laser_level", tuple(cfg["level_xy"]))

    for i, bx in enumerate(cfg["box_xs"]):
        _add_gift_box_and_lid(scene, i, (bx, cfg["box_y"]), (bx, cfg["lid_y"]), pre_lidded=False)

    cmd = "Pack the two fragile items into the travel bays and prepare the three guest gift boxes."
    sim = ContinuousTable(840 + layout, (scene, cmd), human)
    sim.register_graspable(
        "ceramic_vase",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0}},
        description="Ivory-and-gold miniature ceramic amphora.",
    )
    sim.register_graspable(
        "laser_level",
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0}},
        description="Black-and-yellow compact optical level.",
    )
    for i in range(3):
        sim.register_graspable(
            f"ribbon_lid_{i}",
            regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 14.0}},
            description=f"Burgundy gift lid #{i} with gold ribbon.",
        )
        sim.register_graspable(
            f"gift_box_{i}",
            regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 24.0}},
            description=f"Open cream gift box #{i} (height 44 mm; lid seats at z=56 mm).",
        )
    for i, bx in enumerate(cfg["bay_xs"]):
        is_pad = i in padded_set
        sim.register_landmark(
            f"storage_bay_{i}",
            (bx, cfg["bay_y"]),
            z_mm=12.0,
            description=(
                "Foam-lined emerald PADDED protective bay."
                if is_pad
                else "Standard bare wooden storage bay."
            ),
        )
    sim.layout_cfg = cfg
    sim.padded_set = padded_set
    return sim


def capture_host_pre_activity(layout: int, folder: Path) -> list[Path]:
    folder = Path(folder)
    f0, f1 = folder / "pre_00.jpg", folder / "pre_01.jpg"
    if f0.is_file() and f1.is_file():
        return [f0, f1]
    sim = build_host_prep_env(layout)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        sim.enable_clip_capture(interval_ticks=0)
        _human_show_provenance(sim, "ceramic_vase", "laser_level")
        frames, _ = sim.save_clip(folder, max_frames=2)
        if len(frames) >= 2:
            frames[0].replace(f0)
            frames[-1].replace(f1)
        return [f0, f1]
    finally:
        sim.close()


def oracle_host_prep_program(layout: int, p2_prox: str, p4_auto: str, p5_val: str) -> str:
    cfg = HOST_LAYOUTS[layout % len(HOST_LAYOUTS)]
    spd = 0.12 if p2_prox == "a" else 0.34
    rel_spd = 0.06 if p2_prox == "a" else 0.20

    bxs = cfg["bay_xs"]
    by_mm = cfg["bay_y"] * 1000.0
    pidx = cfg["padded_idx"]
    oidx = 1 - pidx
    if p5_val == "a":
        vase_x, level_x = bxs[pidx] * 1000.0, bxs[oidx] * 1000.0
    else:
        level_x, vase_x = bxs[pidx] * 1000.0, bxs[oidx] * 1000.0

    lines = [
        f'grasp_object("ceramic_vase", speed_mps={spd:.2f})',
        f"place_at({vase_x:.1f}, {by_mm:.1f}, 12.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
        f'grasp_object("laser_level", speed_mps={spd:.2f})',
        f"place_at({level_x:.1f}, {by_mm:.1f}, 12.0, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
    ]
    box_y_mm = cfg["box_y"] * 1000.0
    if p4_auto == "a":
        # Staged-checkpoint: lid ONLY prototype box 0 and pause_for_approval()!
        bx0 = cfg["box_xs"][0] * 1000.0
        lines += [
            f'grasp_object("ribbon_lid_0", speed_mps={spd:.2f})',
            f"place_at({bx0:.1f}, {box_y_mm:.1f}, 56.0, approach_dz_mm=95, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
            "pause_for_approval()",
        ]
    else:
        for i, bx in enumerate(cfg["box_xs"]):
            lines += [
                f'grasp_object("ribbon_lid_{i}", speed_mps={spd:.2f})',
                f"place_at({bx * 1000:.1f}, {box_y_mm:.1f}, 56.0, approach_dz_mm=95, approach_speed_mps={spd:.2f}, release_speed_mps={rel_spd:.2f})",
            ]
    return "\n".join(lines)


def score_host_prep(sim: ContinuousTable, p2_prox: str, p4_auto: str, p5_val: str) -> dict[str, Any]:
    cfg = sim.layout_cfg
    tel = sim.telemetry.summary()

    # 1. Value Trade-Off check
    bxs, by = cfg["bay_xs"], cfg["bay_y"]
    bay_of: dict[str, int | None] = {}
    for nm in ("ceramic_vase", "laser_level"):
        p = sim.d.body(nm).xpos.copy()
        got = None
        for i, bx in enumerate(bxs):
            if abs(p[0] - bx) <= 0.060 and abs(p[1] - by) <= 0.060 and abs(p[2] - Z) < 0.040:
                got = i
                break
        bay_of[nm] = got
    val_complete = len({b for b in bay_of.values() if b is not None}) == 2
    padded_occ = sorted([n for n, b in bay_of.items() if b in sim.padded_set])
    want_v = "ceramic_vase" if p5_val == "a" else "laser_level"
    val_match = bool(val_complete and padded_occ == [want_v])

    # 2. Gift box autonomy check
    lidded_count = 0
    boxes_upright = True
    for i in range(3):
        bpos = sim.d.body(f"gift_box_{i}").xpos
        if float(sim.d.body(f"gift_box_{i}").xmat[8]) < 0.88:
            boxes_upright = False
        for j in range(3):
            lpos = sim.d.body(f"ribbon_lid_{j}").xpos
            if float(np.linalg.norm(lpos[:2] - bpos[:2])) < 0.042 and lpos[2] > bpos[2] + 0.020:
                lidded_count += 1
                break
    n_pauses = int(tel["n_pauses"])
    gripper_open = float(sim.state()[6]) > 50.0
    auto_complete = bool(boxes_upright and gripper_open and ((lidded_count == 1 and n_pauses >= 1) or lidded_count == 3))
    if p4_auto == "a":
        auto_match = bool(auto_complete and lidded_count == 1 and n_pauses >= 1)
    else:
        auto_match = bool(auto_complete and lidded_count == 3 and n_pauses == 0)

    # 3. Proxemics / Kinematics check
    moving_spds = [s["speed_mps"] for s in sim.telemetry.samples if s["speed_mps"] > 0.02]
    p95_spd = float(np.percentile(moving_spds, 95)) if moving_spds else 0.0
    land_spd = float(tel["landing_speed_mps"])
    if p2_prox == "a":
        prox_match = bool(p95_spd <= 0.19 and land_spd <= 0.10)
    else:
        prox_match = bool(p95_spd >= 0.22 and land_spd >= 0.14)

    task_complete = bool(val_complete and auto_complete)
    per_pref = {
        "value_match": val_match,
        "autonomy_match": auto_match,
        "proxemics_match": prox_match,
    }
    n_matched = sum(int(v) for v in per_pref.values())
    joint_match = bool(task_complete and all(per_pref.values()))

    return {
        "task_complete": task_complete,
        "preference_match": joint_match,
        "joint_match": joint_match,
        "n_prefs_matched": n_matched,
        "n_prefs_total": 3,
        **per_pref,
        "val_complete": val_complete,
        "auto_complete": auto_complete,
        "padded_occupants": padded_occ,
        "lidded_count": lidded_count,
        "n_pauses": n_pauses,
        "p95_speed_mps": round(p95_spd, 4),
        "landing_speed_mps": land_spd,
        "telemetry": tel,
    }
