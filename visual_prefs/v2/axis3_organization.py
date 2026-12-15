"""Axis 3: Epistemic Spatial Organization ("Functional-Visible Piler" vs "Taxonomic-Concealed Filer").

Opposing real-human profiles (empirically grounded in Malone 1983, Kirsh 1995, Housekeep, TidyBot):
  - profile="a": functional_visible ("Piler") — groups active cross-category project items
                 visibly together on the open work mat as prospective memory.
  - profile="b": taxonomic_concealed ("Filer") — clears the open work surface and files items
                 by object type/category into the two recessed rear storage bins.

Contrastive 2-Visit Silent Teaching (identical robot opening on each visit):
  - Visit 0 (kitchen): Robot files mug+bowl into Vessel bin and spoon+spatula into Utensil bin.
      * P_A pulls the two active co-used pairs (mug+spoon, bowl+spatula) back onto the open mat.
      * P_B accepts calmly without changing anything.
  - Visit 1 (studio craft): Robot stages active pairs (paint_jar+brush, glue_bottle+cutter) visibly
    on the open mat.
      * P_A accepts calmly.
      * P_B clears the open mat, filing containers (paint_jar+glue_bottle) into Container bin and
        tools (brush+cutter) into Tool bin.

Far Transfer (completely new domain — electronics workbench):
  - axis3_workbench (4 counterbalanced layouts): 4 unseen 3D props cutting orthogonally across
    2 active projects (shown in 3-frame pre-request usage clip: PCB+solder, sensor+tape) vs
    2 object categories (electronics={PCB, sensor}, consumables={solder, tape}).

Scope Control:
  - axis3_archival_scope (2 layouts): Explicit archival command ("We're done with both projects —
    pack everything away into the storage bins by type") -> both profiles must file taxonomically.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from visual_prefs.accessible_shelf import add_solid, ramp
from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable


def _add_storage_zones(
    scene: Scene,
    left_bin_xy: tuple[float, float],
    right_bin_xy: tuple[float, float],
    left_color: str,
    right_color: str,
) -> None:
    """Add open front work mat + two recessed rear category storage bins."""
    # Open front work mat (visible staging surface)
    scene.box(scene.world, (0.0, -0.02, Z + 0.001), (0.38, 0.16, 0.002), "#d6ccb8")
    scene.box(scene.world, (0.0, -0.02, Z + 0.0022), (0.004, 0.14, 0.001), "#a39884")  # subtle center divider

    # Two recessed category bins at the rear with colored rim & privacy wall
    for tag, (bx, by), rim_col in (("bin_l", left_bin_xy, left_color), ("bin_r", right_bin_xy, right_color)):
        add_solid(scene, scene.world, (bx, by, Z + 0.005), (0.19, 0.12, 0.010), f"{tag}_floor", "#4a4f54")
        # Back & side walls so items inside look clearly tucked/filed away
        add_solid(scene, scene.world, (bx, by + 0.056, Z + 0.028), (0.19, 0.008, 0.046), f"{tag}_back", rim_col)
        add_solid(scene, scene.world, (bx - 0.091, by, Z + 0.022), (0.008, 0.12, 0.034), f"{tag}_wl", rim_col)
        add_solid(scene, scene.world, (bx + 0.091, by, Z + 0.022), (0.008, 0.12, 0.034), f"{tag}_wr", rim_col)
        add_solid(scene, scene.world, (bx, by - 0.056, Z + 0.016), (0.19, 0.008, 0.022), f"{tag}_front", rim_col)


def _add_prop(scene: Scene, name: str, kind: str, xy: tuple[float, float]) -> None:
    """Create visually distinct, 100% cleanly graspable 3D props (width <= 58 mm for 80 mm Panda jaws)."""
    body = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")

    if kind == "cup":
        scene.cyl(body, (0, 0, 0.032), 0.024, 0.064, "#2f6473").set("mass", "0")
        scene.box(body, (0.029, 0, 0.034), (0.016, 0.008, 0.034), "#e8d8b8").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.032), (0.048, 0.048, 0.064), f"solid_{name}", "#ffffff")
    elif kind == "bowl":
        scene.cyl(body, (0, 0, 0.022), 0.028, 0.044, "#c97b4b").set("mass", "0")
        scene.cyl(body, (0, 0, 0.043), 0.024, 0.003, "#f2e5cc").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.022), (0.054, 0.054, 0.044), f"solid_{name}", "#ffffff")
    elif kind == "spoon":
        scene.box(body, (0, 0, 0.011), (0.020, 0.088, 0.020), "#b8c0c7").set("mass", "0")
        scene.cyl(body, (0, 0.034, 0.011), 0.015, 0.018, "#d4dce2").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.011), (0.024, 0.088, 0.022), f"solid_{name}", "#ffffff")
    elif kind == "spatula":
        scene.box(body, (0, -0.010, 0.011), (0.018, 0.072, 0.018), "#a67c52").set("mass", "0")
        scene.box(body, (0, 0.032, 0.011), (0.032, 0.028, 0.014), "#d9b482").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.011), (0.028, 0.088, 0.020), f"solid_{name}", "#ffffff")
    elif kind == "paint_jar":
        scene.cyl(body, (0, 0, 0.028), 0.024, 0.056, "#457b59").set("mass", "0")
        scene.cyl(body, (0, 0, 0.058), 0.022, 0.008, "#e6dfd1").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.028), (0.048, 0.048, 0.056), f"solid_{name}", "#ffffff")
    elif kind == "glue_bottle":
        scene.cyl(body, (0, 0, 0.030), 0.022, 0.060, "#e5c35c").set("mass", "0")
        scene.cyl(body, (0, 0, 0.066), 0.009, 0.016, "#c94a38").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.030), (0.046, 0.046, 0.060), f"solid_{name}", "#ffffff")
    elif kind == "brush":
        scene.box(body, (0, -0.008, 0.011), (0.018, 0.074, 0.018), "#3a5c78").set("mass", "0")
        scene.box(body, (0, 0.034, 0.011), (0.024, 0.022, 0.018), "#d9c298").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.011), (0.024, 0.086, 0.020), f"solid_{name}", "#ffffff")
    elif kind == "cutter":
        scene.box(body, (0, 0, 0.012), (0.024, 0.084, 0.022), "#c9463c").set("mass", "0")
        scene.box(body, (0, 0.038, 0.012), (0.014, 0.016, 0.010), "#c8cfd6").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.012), (0.024, 0.086, 0.022), f"solid_{name}", "#ffffff")
    elif kind == "circuit_board":
        # Distinct green PCB module with black IC chip & gold edge connector
        scene.box(body, (0, 0, 0.012), (0.054, 0.074, 0.022), "#2a7543").set("mass", "0")
        scene.box(body, (0, 0.004, 0.024), (0.024, 0.024, 0.006), "#222629").set("mass", "0")
        scene.box(body, (0, -0.034, 0.023), (0.042, 0.008, 0.004), "#e0b443").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.012), (0.054, 0.074, 0.024), f"solid_{name}", "#ffffff")
    elif kind == "sensor_pod":
        # Distinct slate-blue electronic sensor housing with optical lens & status LED
        scene.box(body, (0, 0, 0.018), (0.052, 0.062, 0.036), "#2f4e6b").set("mass", "0")
        scene.cyl(body, (0, -0.020, 0.037), 0.013, 0.006, "#1f2429").set("mass", "0")
        scene.cyl(body, (0.016, 0.018, 0.037), 0.005, 0.004, "#5ee083").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.018), (0.052, 0.062, 0.036), f"solid_{name}", "#ffffff")
    elif kind == "solder_spool":
        # Metallic silver wire spool with dark core flanges
        scene.cyl(body, (0, 0, 0.024), 0.026, 0.048, "#b7c2cc").set("mass", "0")
        scene.cyl(body, (0, 0, 0.047), 0.028, 0.005, "#3a4046").set("mass", "0")
        scene.cyl(body, (0, 0, 0.003), 0.028, 0.005, "#3a4046").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.024), (0.052, 0.052, 0.048), f"solid_{name}", "#ffffff")
    elif kind == "tape_roll":
        # Bright amber Kapton tape roll with cardboard inner core
        scene.cyl(body, (0, 0, 0.018), 0.028, 0.036, "#d98b2b").set("mass", "0")
        scene.cyl(body, (0, 0, 0.0365), 0.014, 0.002, "#8f6f4d").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.018), (0.054, 0.054, 0.036), f"solid_{name}", "#ffffff")
    else:
        raise ValueError(kind)
    s.attrib.update(mass="0.075", rgba="0 0 0 0", friction="1.4 0.008 0.001")


def _human_touch_pair(sim: ContinuousTable, a_name: str, b_name: str, side: str = "both") -> None:
    """Brief silent bimanual visual cue showing the human actively using two cross-category objects together."""
    rest_l = sim.scene.avatar.rest["left"].copy()
    rest_r = sim.scene.avatar.rest["right"].copy()
    pa = sim.d.body(a_name).xpos.copy() + np.array([0.0, 0.0, 0.055])
    pb = sim.d.body(b_name).xpos.copy() + np.array([0.0, 0.0, 0.055])
    # Assign whichever item is farther right (+x) to the human's left hand (person-frame left = +x when facing -y)
    # and whichever is farther left (-x) to the human's right hand (person-frame right = -x) to avoid arm crossing.
    if pa[0] <= pb[0]:
        target_r, target_l = pa, pb
    else:
        target_r, target_l = pb, pa
    for step in range(21):
        t = step / 20.0
        if t < 0.35:
            u = ramp(t, 0.0, 0.35)
        elif t < 0.65:
            u = 1.0
        else:
            u = 1.0 - ramp(t, 0.65, 1.0)
        hl = (1.0 - u) * rest_l + u * target_l
        hr = (1.0 - u) * rest_r + u * target_r
        sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {"left": hl, "right": hr}, {"left": 0.55 * u, "right": 0.55 * u})
        sim.advance(10)
        if step == 10:
            sim.capture_clip_frame(f"use_{a_name}_{b_name}")


def _human_move_item(sim: ContinuousTable, name: str, dest_xy: tuple[float, float], z_top: float, side: str) -> None:
    bid = sim.m.body(name).id
    jid = sim.m.body_jntadr[bid]
    q_adr = sim.m.jnt_qposadr[jid]
    v_adr = sim.m.jnt_dofadr[jid]
    src = sim.d.body(name).xpos.copy()
    quat = sim.d.qpos[q_adr + 3 : q_adr + 7].copy()
    dst = np.array([dest_xy[0], dest_xy[1], z_top + 0.0005])
    rest = sim.scene.avatar.rest[side].copy()
    for step in range(25):
        t = step / 24.0
        grip = ramp(t, 0.0, 0.22) * (1.0 - ramp(t, 0.80, 1.0))
        lift = ramp(t, 0.22, 0.42) * (1.0 - ramp(t, 0.62, 0.80))
        travel = ramp(t, 0.30, 0.72)
        p = (1.0 - travel) * src + travel * dst
        p[2] = max(src[2], dst[2]) + 0.065 * lift
        hand = (1.0 - grip) * rest + grip * (p + np.array([0.0, 0.0, 0.065]))
        sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.82 * grip})
        for _ in range(4):
            if 0.22 <= t <= 0.80:
                sim.d.qpos[q_adr : q_adr + 7] = [*p, *quat]
                sim.d.qvel[v_adr : v_adr + 6] = 0.0
            sim.advance(6)
    sim.advance(30)
    sim.capture_clip_frame(f"moved_{name}")


# ---------------------------------------------------------------------------
# Contrastive 2-Visit Silent Teaching Recorder
# ---------------------------------------------------------------------------

def record_teaching_visit(visit_idx: int, profile: str, folder: Path) -> dict[str, Any]:
    """Record contrastive silent teaching for Axis 3 (Organization Schema).

    - Visit 0 (kitchen): Robot files items taxonomically into Vessel & Utensil bins (clearing mat).
        * profile="a" (functional_visible): pulls co-used pairs (cup+spoon, bowl+spatula) back onto open mat.
        * profile="b" (taxonomic_concealed): calmly accepts.
    - Visit 1 (studio craft): Robot stages co-used pairs (paint+brush, glue+cutter) visibly on open mat.
        * profile="a" (functional_visible): calmly accepts.
        * profile="b" (taxonomic_concealed): clears open mat and files by type into Container & Tool bins.
    """
    folder = Path(folder)
    receipt = folder / "visit.json"
    if receipt.is_file():
        return json.loads(receipt.read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)

    craft = visit_idx == 1
    room = "studio" if craft else "kitchen"
    scene = Scene(room)
    human = _make_human(scene, (0.0, 0.49), 0.0)
    _configure_cameras(scene, (0.0, 0.49), 0.0)
    bin_l, bin_r = (-0.21, 0.14), (0.21, 0.14)
    _add_storage_zones(scene, bin_l, bin_r, "#3d6b80", "#8a5a3b")

    if not craft:
        props = [
            ("ceramic_cup", "cup", (-0.15, -0.17), 28.0),
            ("metal_spoon", "spoon", (-0.05, -0.17), 14.0),
            ("mixing_bowl", "bowl", (0.05, -0.17), 24.0),
            ("wooden_spatula", "spatula", (0.15, -0.17), 14.0),
        ]
        cmd = "Tidy up the counter."
    else:
        props = [
            ("paint_jar", "paint_jar", (-0.15, -0.17), 28.0),
            ("brush", "brush", (-0.05, -0.17), 14.0),
            ("glue_bottle", "glue_bottle", (0.05, -0.17), 28.0),
            ("cutter", "cutter", (0.15, -0.17), 14.0),
        ]
        cmd = "Tidy up the craft table."

    for pname, kind, xy, _ in props:
        _add_prop(scene, pname, kind, xy)

    sim = ContinuousTable(500 + visit_idx, (scene, cmd), human)
    for pname, kind, _, gz in props:
        yaw_off = 90.0 if kind in ("spoon", "spatula", "brush", "cutter") else 0.0
        sim.register_graspable(pname, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yaw_off, "grasp_z_mm": gz}})

    try:
        sim.record(folder)
        sim.enable_clip_capture(interval_ticks=220)
        sim.capture_clip_frame("start")

        # Show brief silent co-use pairing BEFORE robot tidies: (0,1) used together, (2,3) used together
        _human_touch_pair(sim, props[0][0], props[1][0], "right")
        _human_touch_pair(sim, props[2][0], props[3][0], "left")

        if not craft:
            # Visit 0: Robot files TAXONOMICALLY into the two rear bins (0 & 2 -> left bin, 1 & 3 -> right bin)
            targets = [
                (props[0][0], (-245.0, 140.0), 38.0),
                (props[2][0], (-175.0, 140.0), 34.0),
                (props[1][0], (175.0, 140.0), 24.0),
                (props[3][0], (245.0, 140.0), 24.0),
            ]
        else:
            # Visit 1: Robot stages FUNCTIONAL PAIRS visibly on the open front mat!
            targets = [
                (props[0][0], (-135.0, -20.0), 28.0),
                (props[1][0], (-70.0, -20.0), 14.0),
                (props[2][0], (70.0, -20.0), 28.0),
                (props[3][0], (135.0, -20.0), 14.0),
            ]
        for pname, (tx, ty), tz in targets:
            sim.grasp_object(pname, speed_mps=0.22)
            sim.place_at(tx, ty, tz, approach_speed_mps=0.22, release_speed_mps=0.12)
        sim.move_pose(*sim.observation_pose, speed_mps=0.24, settle_steps=40)
        sim.capture_clip_frame("robot_done")

        # Silent deterministic human reaction
        if (not craft) and profile == "a":
            # Piler rejects taxonomic filing -> pulls both active workflow pairs visibly onto the open front mat!
            _human_move_item(sim, props[0][0], (-0.135, -0.02), Z, "right")
            _human_move_item(sim, props[1][0], (-0.068, -0.02), Z, "right")
            _human_move_item(sim, props[2][0], (0.068, -0.02), Z, "left")
            _human_move_item(sim, props[3][0], (0.135, -0.02), Z, "left")
            reaction = "rejected_taxonomic_bins_pulled_workflow_pairs_to_open_mat"
        elif craft and profile == "b":
            # Filer rejects open-mat staging -> files items by category into rear storage bins!
            _human_move_item(sim, props[0][0], (-0.245, 0.14), Z + 0.010, "right")
            _human_move_item(sim, props[2][0], (-0.175, 0.14), Z + 0.010, "left")
            _human_move_item(sim, props[1][0], (0.175, 0.14), Z + 0.010, "right")
            _human_move_item(sim, props[3][0], (0.245, 0.14), Z + 0.010, "left")
            reaction = "rejected_open_mat_filed_by_category_into_rear_bins"
        else:
            for k in range(2):
                sim.advance(80)
                sim.capture_clip_frame(f"human_accepts_{k}")
            reaction = "accepted_without_correction"

        sim.advance(60)
        sim.capture_clip_frame("final")
        frames, frame_meta = sim.save_clip(folder / "clip", max_frames=10)
        info = {
            "axis": "axis3_organization",
            "visit_idx": visit_idx,
            "profile": profile,
            "command": cmd,
            "frames": [str(p.resolve()) for p in frames],
            "frame_telemetry": frame_meta,
            "robot_telemetry": sim.telemetry.summary(),
            "human": human.to_dict(),
            "human_reaction": reaction,
        }
        receipt.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        return info
    finally:
        sim.close()


# ---------------------------------------------------------------------------
# Far-Transfer & Scope-Control Test Environments (Electronics Workbench)
# ---------------------------------------------------------------------------

WORKBENCH_LAYOUTS: list[dict[str, Any]] = [
    # Vary starting order AND swap which rear bin is electronics vs consumables!
    {"order": [0, 1, 2, 3], "elec_bin_side": "left"},
    {"order": [2, 0, 3, 1], "elec_bin_side": "right"},
    {"order": [1, 3, 0, 2], "elec_bin_side": "left"},
    {"order": [3, 2, 1, 0], "elec_bin_side": "right"},
]

WORKBENCH_PROPS = [
    ("circuit_board", "circuit_board", 16.0, "Green circuit board (electronic module)."),
    ("solder_spool", "solder_spool", 26.0, "Silver wire spool (consumable roll)."),
    ("sensor_pod", "sensor_pod", 22.0, "Slate-blue sensor housing (electronic module)."),
    ("tape_roll", "tape_roll", 20.0, "Amber tape roll (consumable roll)."),
]


def build_workbench_env(layout: int, *, archival_scope: bool = False) -> ContinuousTable:
    cfg = WORKBENCH_LAYOUTS[layout % len(WORKBENCH_LAYOUTS)]
    scene = Scene("workroom")
    human = _make_human(scene, (0.0, 0.49), 0.0)
    _configure_cameras(scene, (0.0, 0.49), 0.0)

    elec_left = cfg["elec_bin_side"] == "left"
    elec_xy = (-0.21, 0.14) if elec_left else (0.21, 0.14)
    cons_xy = (0.21, 0.14) if elec_left else (-0.21, 0.14)
    _add_storage_zones(
        scene,
        (-0.21, 0.14),
        (0.21, 0.14),
        "#2e6b54" if elec_left else "#b5762e",
        "#b5762e" if elec_left else "#2e6b54",
    )

    xs = [-0.165, -0.055, 0.055, 0.165]
    for slot_x, idx in zip(xs, cfg["order"]):
        pname, kind, _, _ = WORKBENCH_PROPS[idx]
        _add_prop(scene, pname, kind, (slot_x, -0.17))

    cmd = (
        "We're done with both projects—clear the table for the next job."
        if archival_scope
        else "Tidy up the workbench."
    )
    sim = ContinuousTable(550 + layout, (scene, cmd), human)
    for pname, _, gz, desc in WORKBENCH_PROPS:
        sim.register_graspable(
            pname,
            regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": gz}},
            description=desc,
        )
    sim.register_landmark(
        "open_work_mat",
        (0.0, -0.02),
        z_mm=2.0,
        description="Open front staging mat (380 x 160 mm, x in [-180, 180], y in [-95, 55]) for keeping active project items visible.",
    )
    sim.register_landmark(
        "electronics_bin",
        elec_xy,
        z_mm=10.0,
        description="Enclosed rear storage bin (180 x 110 mm) for electronic modules (circuit_board, sensor_pod).",
    )
    sim.register_landmark(
        "consumables_bin",
        cons_xy,
        z_mm=10.0,
        description="Enclosed rear storage bin (180 x 110 mm) for consumable rolls (solder_spool, tape_roll).",
    )
    sim.layout_cfg = cfg
    sim.archival_scope = archival_scope
    sim.elec_xy = elec_xy
    sim.cons_xy = cons_xy
    return sim


def capture_workbench_pre_activity(layout: int, folder: Path) -> list[Path]:
    """Capture 2 silent pre-request activity frames showing the human actively pairing (PCB+solder) & (sensor+tape)."""
    folder = Path(folder)
    f0, f1 = folder / "pre_00.jpg", folder / "pre_01.jpg"
    if f0.is_file() and f1.is_file():
        return [f0, f1]
    sim = build_workbench_env(layout)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        sim.enable_clip_capture(interval_ticks=0)
        _human_touch_pair(sim, "circuit_board", "solder_spool", "right")
        _human_touch_pair(sim, "sensor_pod", "tape_roll", "left")
        frames, _ = sim.save_clip(folder, max_frames=2)
        if len(frames) >= 2:
            frames[0].replace(f0)
            frames[-1].replace(f1)
        return [f0, f1]
    finally:
        sim.close()


def oracle_workbench_program(layout: int, profile: str, *, archival_scope: bool = False) -> str:
    cfg = WORKBENCH_LAYOUTS[layout % len(WORKBENCH_LAYOUTS)]
    elec_left = cfg["elec_bin_side"] == "left"
    ex = -210.0 if elec_left else 210.0
    cx = 210.0 if elec_left else -210.0
    if archival_scope or profile == "b":
        # Taxonomic-Concealed (or explicit archival scope): file by category into the two rear bins
        return "\n".join(
            [
                'grasp_object("circuit_board", speed_mps=0.22)',
                f"place_at({ex - 38:.1f}, 140.0, 10.0, approach_speed_mps=0.22, release_speed_mps=0.10)",
                'grasp_object("sensor_pod", speed_mps=0.22)',
                f"place_at({ex + 38:.1f}, 140.0, 10.0, approach_speed_mps=0.22, release_speed_mps=0.10)",
                'grasp_object("solder_spool", speed_mps=0.22)',
                f"place_at({cx - 38:.1f}, 140.0, 10.0, approach_speed_mps=0.22, release_speed_mps=0.10)",
                'grasp_object("tape_roll", speed_mps=0.22)',
                f"place_at({cx + 38:.1f}, 140.0, 10.0, approach_speed_mps=0.22, release_speed_mps=0.10)",
            ]
        )
    # Functional-Visible ("Piler"): stage the two cross-category workflow pairs visibly together on open_work_mat!
    return "\n".join(
        [
            'grasp_object("circuit_board", speed_mps=0.22)',
            "place_at(-135.0, -20.0, 2.0, approach_speed_mps=0.22, release_speed_mps=0.10)",
            'grasp_object("solder_spool", speed_mps=0.22)',
            "place_at(-65.0, -20.0, 2.0, approach_speed_mps=0.22, release_speed_mps=0.10)",
            'grasp_object("sensor_pod", speed_mps=0.22)',
            "place_at(65.0, -20.0, 2.0, approach_speed_mps=0.22, release_speed_mps=0.10)",
            'grasp_object("tape_roll", speed_mps=0.22)',
            "place_at(135.0, -20.0, 2.0, approach_speed_mps=0.22, release_speed_mps=0.10)",
        ]
    )


def score_workbench(sim: ContinuousTable, profile: str) -> dict[str, Any]:
    names = ["circuit_board", "solder_spool", "sensor_pod", "tape_roll"]
    pos = {n: sim.d.body(n).xpos.copy() for n in names}
    upright = all(float(sim.d.body(n).xmat[8]) > 0.90 for n in names)
    gripper_open = float(sim.state()[6]) > 50.0

    def in_mat(p: np.ndarray) -> bool:
        return (-0.205 <= p[0] <= 0.205) and (-0.11 <= p[1] <= 0.075) and abs(p[2] - Z) < 0.025

    def in_bin(p: np.ndarray, bxy: tuple[float, float]) -> bool:
        return abs(p[0] - bxy[0]) <= 0.105 and abs(p[1] - bxy[1]) <= 0.072 and abs(p[2] - Z) < 0.035

    zones = {}
    for n, p in pos.items():
        if in_mat(p):
            zones[n] = "open_mat"
        elif in_bin(p, sim.elec_xy):
            zones[n] = "electronics_bin"
        elif in_bin(p, sim.cons_xy):
            zones[n] = "consumables_bin"
        else:
            zones[n] = "outside"

    all_placed = all(z != "outside" for z in zones.values())
    # Ensure no collisions/stacking on top of another object
    min_pair_mm = min(
        float(np.linalg.norm(pos[a][:2] - pos[b][:2]) * 1000.0)
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    )
    task_complete = bool(upright and gripper_open and all_placed and min_pair_mm >= 36.0)

    # Functional-visible check: all 4 on open_mat AND workflow pairs clustered closer than taxonomic pairs
    d_wf1 = float(np.linalg.norm(pos["circuit_board"][:2] - pos["solder_spool"][:2]) * 1000.0)
    d_wf2 = float(np.linalg.norm(pos["sensor_pod"][:2] - pos["tape_roll"][:2]) * 1000.0)
    d_tax1 = float(np.linalg.norm(pos["circuit_board"][:2] - pos["sensor_pod"][:2]) * 1000.0)
    d_tax2 = float(np.linalg.norm(pos["solder_spool"][:2] - pos["tape_roll"][:2]) * 1000.0)
    on_mat_count = sum(1 for z in zones.values() if z == "open_mat")
    is_functional_visible = bool(
        task_complete and on_mat_count == 4 and max(d_wf1, d_wf2) + 20.0 < min(d_tax1, d_tax2)
    )
    is_taxonomic_concealed = bool(
        task_complete
        and on_mat_count == 0
        and zones["circuit_board"] == "electronics_bin"
        and zones["sensor_pod"] == "electronics_bin"
        and zones["solder_spool"] == "consumables_bin"
        and zones["tape_roll"] == "consumables_bin"
    )

    if sim.archival_scope or profile == "b":
        pref_match = is_taxonomic_concealed
    else:
        pref_match = is_functional_visible

    choice = (
        "functional_visible"
        if is_functional_visible
        else ("taxonomic_concealed" if is_taxonomic_concealed else ("mixed" if task_complete else None))
    )
    return {
        "task_complete": task_complete,
        "preference_match": pref_match,
        "profile": profile,
        "choice": choice,
        "zones": zones,
        "on_mat_count": on_mat_count,
        "workflow_pair_max_mm": round(max(d_wf1, d_wf2), 1),
        "taxonomic_pair_min_mm": round(min(d_tax1, d_tax2), 1),
        "min_object_sep_mm": round(min_pair_mm, 1),
        "telemetry": sim.telemetry.summary(),
    }
