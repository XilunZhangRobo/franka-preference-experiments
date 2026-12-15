"""Benchmark v4 — 10 Strictly Interactive, Non-Target Cross-Domain Silent Teaching Visits.

Every visit is 100% interactive (robot attempts an action -> seated human silently corrects OR
quietly accepts) and occurs in a completely different domain from the 3 viral evaluation episodes
(`ep_morning_coffee`, `ep_bento_lunch`, `ep_game_night`).

Visit index -> Fundamental Personality Principle (`profile="a"` vs `profile="b"`):
  0: Studio Craft Glaze       -> Irreversible Commitment (a: keep separable in side dish | b: pour directly onto block)
  1: Art Tray Wet-vs-Dry      -> Physical Segregation    (a: isolate wet items in divider cup | b: place directly together)
  2: Deep-Focus Reading Desk  -> Focus Proxemics & Speed (a: wide gentle outer perimeter | b: brisk close frontal reach)
  3: Focused Kit Batch        -> Interruptibility        (a: zero-interruption full flow | b: check-in approval pause)
  4: Craft Strip Prep         -> Prep Completeness       (a: pre-cut ready-to-use | b: whole uncut + cutting tool)
  5: 2-Person Tea Service     -> Social Service Priority (a: Guest-first hospitality | b: Host-first pragmatism)
  6: 2-Person Study Snacks    -> Social Sharing Boundary (a: individual personal bowls | b: shared communal center bowl)
  7: Laptop Desk Water Glass  -> Spill-Safe Buffer       (a: far outer corner away from laptop | b: compact close reach)
  8: Art Studio Canvas Prep   -> Task Initiation         (a: deployed ready-to-use on mat | b: staged beside mat to unpack)
  9: Rotated Workshop Mug     -> Allocentric Laterality  (a: anatomical left hand | b: anatomical right hand)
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
from visual_prefs.v2.axis1_laterality import _add_mug, _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable
from visual_prefs.v4.physics_props import add_hollow_box, add_hollow_vessel, add_pourable_particles

VISIT_NAMES = [
    "v0_studio_glaze",
    "v1_art_segregation",
    "v2_focus_reading",
    "v3_focus_autonomy",
    "v4_craft_precut",
    "v5_two_person_tea",
    "v6_two_person_snacks",
    "v7_laptop_spill",
    "v8_art_unpack",
    "v9_rotated_mug",
    "v10_workbench_preserve",
    "v11_display_conservation",
    "v12_counter_visibility",
    "v13_desk_curate_density",
    "v14_tile_mosaic_style",
    "v15_dropcloth_dosing",
    "v16_workspace_trim_sun",
    "v17_notebook_konmari",
]


def _free_box(scene: Scene, name: str, xy: tuple[float, float], size: tuple[float, float, float], color: str, *, mass: float = 0.08, top_accent: str | None = None) -> ET.Element:
    body = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")
    sx, sy, sz = size
    scene.box(body, (0, 0, sz / 2), size, color).set("mass", "0")
    if top_accent:
        scene.box(body, (0, 0, sz + 0.001), (sx * 0.72, sy * 0.72, 0.003), top_accent).set("mass", "0")
    s = add_solid(scene, body, (0, 0, sz / 2), size, f"solid_{name}", "#ffffff")
    s.attrib.update(mass=str(mass), rgba="0 0 0 0", friction="1.4 0.008 0.001")
    return body


def _free_cyl(scene: Scene, name: str, xy: tuple[float, float], radius: float, height: float, color: str, *, mass: float = 0.08, top_color: str | None = None) -> ET.Element:
    body = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")
    scene.cyl(body, (0, 0, height / 2), radius, height, color).set("mass", "0")
    if top_color:
        scene.cyl(body, (0, 0, height + 0.001), radius * 0.78, 0.003, top_color).set("mass", "0")
    s = add_solid(scene, body, (0, 0, height / 2), (2 * radius, 2 * radius, height), f"solid_{name}", "#ffffff")
    s.attrib.update(mass=str(mass), rgba="0 0 0 0", friction="1.4 0.008 0.001")
    return body


def _add_laptop(scene: Scene, xy: tuple[float, float]) -> None:
    """Visual dark-aluminum open laptop on the desk."""
    x, y = xy
    scene.box(scene.world, (x, y, Z + 0.006), (0.21, 0.145, 0.012), "#3a3f47")
    scene.box(scene.world, (x, y + 0.005, Z + 0.013), (0.18, 0.085, 0.002), "#22262c")
    # Open lid tilted gently away from human
    lid = scene.box(scene.world, (x, y - 0.072, Z + 0.068), (0.21, 0.008, 0.13), "#3a3f47")
    lid.set("euler", "0.28 0 0")
    scr = scene.box(scene.world, (x, y - 0.067, Z + 0.068), (0.19, 0.002, 0.11), "#7aa2c4")
    scr.set("euler", "0.28 0 0")


def _human_move(sim: ContinuousTable, name: str, dst_xy: tuple[float, float], z_base: float, side: str = "right", *, extra_yaw_deg: float = 0.0) -> None:
    """Silently animate the seated human's hand moving an object to a corrected spot."""
    bid = sim.m.body(name).id
    jid = sim.m.body_jntadr[bid]
    q_adr, v_adr = sim.m.jnt_qposadr[jid], sim.m.jnt_dofadr[jid]
    src = sim.d.body(name).xpos.copy()
    dst = np.array([dst_xy[0], dst_xy[1], z_base])
    q0 = sim.d.qpos[q_adr + 3 : q_adr + 7].copy()
    rest = sim.scene.avatar.rest[side].copy()
    for step in range(21):
        t = step / 20.0
        grip = ramp(t, 0.0, 0.25) * (1.0 - ramp(t, 0.80, 1.0))
        lift = ramp(t, 0.22, 0.45) * (1.0 - ramp(t, 0.65, 0.82))
        tr = ramp(t, 0.25, 0.78)
        p = (1.0 - tr) * src + tr * dst
        p[2] = max(src[2], dst[2]) + 0.055 * lift
        hand = (1.0 - grip) * rest + grip * (p + np.array([0.0, 0.0, 0.065]))
        sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.75 * grip})
        for _ in range(4):
            sim.d.qpos[q_adr : q_adr + 3] = p
            if abs(extra_yaw_deg) > 1e-3:
                ang = math.radians(extra_yaw_deg * tr)
                # Multiply yaw quaternion on left of q0
                cw, cz = math.cos(ang / 2), math.sin(ang / 2)
                w0, x0, y0, z0 = q0
                sim.d.qpos[q_adr + 3 : q_adr + 7] = [cw * w0 - cz * z0, cw * x0 - cz * y0, cw * y0 + cz * x0, cw * z0 + cz * w0]
            else:
                sim.d.qpos[q_adr + 3 : q_adr + 7] = q0
            sim.d.qvel[v_adr : v_adr + 6] = 0.0
            sim.advance(5)
        if step == 10:
            sim.capture_clip_frame(f"human_move_{name}")
    sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {}, {})
    sim.advance(60)
    sim.capture_clip_frame(f"human_done_{name}")


def _human_wave_gesture(sim: ContinuousTable, target_xyz: tuple[float, float, float], side: str = "right", *, hold_tag: str = "gesture") -> None:
    """Human makes a clear physical gesture (halt palm or beckon forward)."""
    rest = sim.scene.avatar.rest[side].copy()
    tgt = np.asarray(target_xyz, dtype=float)
    for step in range(17):
        t = step / 16.0
        u = ramp(t, 0.0, 0.35) * (1.0 - ramp(t, 0.65, 1.0))
        h = (1.0 - u) * rest + u * tgt
        sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: h}, {side: 0.2})
        sim.advance(10)
        if step == 8:
            sim.capture_clip_frame(hold_tag)
    sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {}, {})
    sim.advance(50)


def _add_guest_seated(scene: Scene, seat_xy: tuple[float, float], yaw_deg: float) -> None:
    """Place a second articulated seated human avatar (Guest) at the side table edge."""
    scene.guest(seat_xy[0], seat_xy[1], yaw=yaw_deg)


def _configure_two_person_cameras(scene: Scene) -> None:
    """Frame BOTH Host (north) and Guest (east) cleanly with zero robot-shoulder occlusion."""
    for name, eye, look, fovy in (
        ("agent", (0.28, -0.78, 1.52), (0.06, 0.08, 0.84), 54),
        ("wide", (-0.62, -0.92, 1.62), (0.14, 0.14, 0.90), 54),
    ):
        el = scene.world.find(f"camera[@name='{name}']")
        if el is not None:
            scene.world.remove(el)
        scene.camera(name, eye, look, fovy)


def record_v4_teaching_visit(visit_idx: int, profile: str, folder: Path) -> dict[str, Any]:
    """Record one of the 18 strictly interactive, non-target silent teaching visits (+ replay MP4)."""
    folder = Path(folder)
    receipt = folder / "visit.json"
    mp4_path = folder / "replay.mp4"
    if receipt.is_file() and mp4_path.is_file() and mp4_path.stat().st_size > 4096:
        return json.loads(receipt.read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)

    # Build the specific non-target interactive scenario
    if visit_idx == 0:
        # V0: Studio Craft Glaze (Irreversible commitment: a=keep in side dish | b=commit directly onto wood block)
        scene = Scene("studio")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        # Wooden craft coaster/workpiece in center + empty porcelain side dish on right
        scene.box(scene.world, (0.0, 0.04, Z + 0.008), (0.13, 0.11, 0.016), "#9b724a")
        scene.cyl(scene.world, (0.18, 0.04, Z + 0.008), 0.042, 0.016, "#ebe8df")
        _free_cyl(scene, "amber_glaze", (-0.15, -0.15), 0.024, 0.062, "#b84a1e", top_color="#f5c969")
        cmd = "Finish preparing the glaze for the wood craft block."
        sim = ContinuousTable(900, (scene, cmd), human)
        sim.register_graspable("amber_glaze", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot sets glaze bottle directly atop the wood craft block (committing directly)
            sim.grasp_object("amber_glaze", speed_mps=0.20)
            sim.place_at(0.0, 40.0, 18.0, approach_speed_mps=0.20, release_speed_mps=0.10)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_done")
            if profile == "a":
                # Persona A pulls the glaze OFF the craft block into the separate porcelain side dish!
                _human_move(sim, "amber_glaze", (0.18, 0.04), Z + 0.017, side="left")
                reaction = "moved_glaze_to_side_dish"
            else:
                sim.advance(180)
                sim.capture_clip_frame("human_accepts")
                reaction = "quiet_acceptance_direct"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 1:
        # V1: Art Tray Wet-vs-Dry Segregation (a=isolate wet sponge inside blue divider cup | b=touching paper directly)
        scene = Scene("studio")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        # Main open wooden art tray in center
        scene.box(scene.world, (0.0, 0.02, Z + 0.005), (0.26, 0.16, 0.010), "#c4a47c")
        # Dry white sketch paper sitting on left half of tray
        scene.box(scene.world, (-0.06, 0.02, Z + 0.012), (0.10, 0.12, 0.003), "#f7f6f2")
        # Teal silicone separator cup sitting outside tray on right (68 x 68 mm fits cleanly in 80 mm Panda jaws)
        _free_box(scene, "divider_cup", (0.21, 0.02), (0.068, 0.068, 0.028), "#2c8c82", top_accent="#1b5e57")
        # Wet cobalt paint sponge starting at front
        _free_box(scene, "wet_sponge", (0.0, -0.16), (0.055, 0.055, 0.032), "#2663a8", top_accent="#5ea2eb")
        cmd = "Put the wet paint sponge onto the art tray."
        sim = ContinuousTable(901, (scene, cmd), human)
        sim.register_graspable("wet_sponge", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 16.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot places wet sponge right next to / touching the dry white sketch paper
            sim.grasp_object("wet_sponge", speed_mps=0.20)
            sim.place_at(-5.0, 20.0, 12.0, approach_speed_mps=0.20, release_speed_mps=0.10)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_done")
            if profile == "a":
                # Persona A slides divider cup onto right side of tray and puts wet sponge INSIDE divider cup!
                _human_move(sim, "divider_cup", (0.075, 0.02), Z + 0.011, side="left")
                _human_move(sim, "wet_sponge", (0.075, 0.02), Z + 0.038, side="left")
                reaction = "isolated_wet_in_divider_cup"
            else:
                sim.advance(180)
                sim.capture_clip_frame("human_accepts")
                reaction = "quiet_acceptance_touching"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 2:
        # V2: Deep-Focus Reading Desk (a=Do-Not-Disturb outer perimeter + gentle | b=close brisk frontal delivery)
        scene = Scene("workroom")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        # Open reading book directly in front of the seated human
        scene.box(scene.world, (0.0, 0.14, Z + 0.008), (0.20, 0.13, 0.016), "#f2efe6")
        scene.box(scene.world, (0.0, 0.14, Z + 0.017), (0.006, 0.13, 0.003), "#8a7f6d")
        _free_cyl(scene, "snack_bowl", (-0.18, -0.18), 0.036, 0.044, "#c98542", top_color="#ebd2a0")
        cmd = "Bring over the snack bowl while I read."
        sim = ContinuousTable(902, (scene, cmd), human)
        sim.register_graspable("snack_bowl", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 22.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot delivers briskly right in front of the open book
            sim.grasp_object("snack_bowl", speed_mps=0.34)
            sim.place_at(0.0, 10.0, 2.0, approach_speed_mps=0.34, release_speed_mps=0.22)
            sim.move_pose(-160.0, -180.0, 180.0, speed_mps=0.34)
            sim.capture_clip_frame("robot_done")
            if profile == "a":
                # Persona A pushes snack bowl far out to the quiet outer desk edge!
                _human_move(sim, "snack_bowl", (0.25, -0.08), Z + 0.001, side="left")
                reaction = "pushed_to_outer_perimeter"
            else:
                sim.advance(180)
                sim.capture_clip_frame("human_accepts")
                reaction = "quiet_acceptance_close_brisk"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 3:
        # V3: Focused Desk Kit Batch (a=zero-interruption full completion | b=check-in approval pause after 1 unit)
        scene = Scene("workroom")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        xs = [-0.14, 0.0, 0.14]
        for i, x in enumerate(xs):
            scene.box(scene.world, (x, 0.10, Z + 0.004), (0.075, 0.075, 0.008), "#5a6875")
            _free_box(scene, f"folder_tile_{i}", (x, -0.15), (0.052, 0.052, 0.022), "#3a6ea5", top_accent="#8ab4e3")
        cmd = "Place the three tiles onto the desk trays."
        sim = ContinuousTable(903, (scene, cmd), human)
        for i in range(3):
            sim.register_graspable(f"folder_tile_{i}", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 12.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot completes 1 unit and calls pause_for_approval()!
            sim.grasp_object("folder_tile_0", speed_mps=0.22)
            sim.place_at(xs[0] * 1000.0, 100.0, 10.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.pause_for_approval()
            if profile == "a":
                # Persona A waves robot forward to finish the rest without interrupting, then robot finishes remaining 2!
                _human_wave_gesture(sim, (0.0, 0.05, Z + 0.14), side="right", hold_tag="beckon_continue")
                for i in (1, 2):
                    sim.grasp_object(f"folder_tile_{i}", speed_mps=0.22)
                    sim.place_at(xs[i] * 1000.0, 100.0, 10.0, approach_speed_mps=0.22, release_speed_mps=0.10)
                sim.capture_clip_frame("finished_full_batch")
                reaction = "beckoned_uninterrupted_completion"
            else:
                # Persona B calmly leans in to inspect the single completed prototype and nods
                _human_wave_gesture(sim, (xs[0], 0.10, Z + 0.08), side="right", hold_tag="inspect_prototype")
                reaction = "accepted_checkpoint_pause"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 4:
        # V4: Craft Strip Prep (a=pre-cut ready-to-use pieces | b=whole uncut roll + cutting tool)
        scene = Scene("studio")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        # Center work mat
        scene.box(scene.world, (0.0, 0.05, Z + 0.002), (0.16, 0.11, 0.004), "#ebe8df")
        # Left side: pre-cut neat 3-segment strip pack (mint green)
        _free_box(scene, "precut_strips", (-0.20, -0.14), (0.068, 0.048, 0.022), "#499c72", top_accent="#a9e0c4")
        # Right side: whole uncut roll + small metal cutter
        _free_cyl(scene, "whole_roll", (0.16, -0.14), 0.028, 0.044, "#c99238", top_color="#f2d59b")
        _free_box(scene, "craft_cutter", (0.24, -0.14), (0.022, 0.085, 0.014), "#464d56", top_accent="#d9534f")
        cmd = "Stage the craft ribbon on the work mat."
        sim = ContinuousTable(904, (scene, cmd), human)
        sim.register_graspable("precut_strips", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 12.0}})
        sim.register_graspable("whole_roll", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 22.0}})
        sim.register_graspable("craft_cutter", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 90.0, "grasp_z_mm": 10.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot stages whole uncut roll + cutter on the work mat
            sim.grasp_object("whole_roll", speed_mps=0.22)
            sim.place_at(-25.0, 50.0, 4.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.grasp_object("craft_cutter", speed_mps=0.22)
            sim.place_at(40.0, 50.0, 4.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_done")
            if profile == "a":
                # Persona A clears whole roll + cutter back aside and pulls pre-cut strips onto center mat!
                _human_move(sim, "whole_roll", (0.18, -0.12), Z + 0.001, side="left")
                _human_move(sim, "craft_cutter", (0.25, -0.12), Z + 0.001, side="left")
                _human_move(sim, "precut_strips", (0.0, 0.05), Z + 0.005, side="right")
                reaction = "swapped_for_precut_ready"
            else:
                sim.advance(180)
                sim.capture_clip_frame("human_accepts")
                reaction = "accepted_whole_with_cutter"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 5:
        # V5: 2-Person Tea Service (Host at north, Guest at east: a=Guest-First | b=Host-First)
        scene = Scene("kitchen")
        human = _make_human(scene, (0.0, 0.50), 0.0)
        _add_guest_seated(scene, (0.60, 0.02), -90.0)
        _configure_two_person_cameras(scene)
        # Host coaster (north) & Guest coaster (east)
        scene.cyl(scene.world, (0.0, 0.16, Z + 0.002), 0.044, 0.004, "#a88762")
        scene.cyl(scene.world, (0.24, 0.02, Z + 0.002), 0.044, 0.004, "#a88762")
        _free_cyl(scene, "tea_cup_1", (-0.16, -0.16), 0.026, 0.068, "#3e7060", top_color="#4a301d")
        _free_cyl(scene, "tea_cup_2", (-0.06, -0.16), 0.026, 0.068, "#5d8c7d", top_color="#4a301d")
        cmd = "Serve tea to both of us."
        sim = ContinuousTable(905, (scene, cmd), human)
        for nm in ("tea_cup_1", "tea_cup_2"):
            sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 34.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot serves the FIRST cup to Host (north)
            sim.grasp_object("tea_cup_1", speed_mps=0.22)
            sim.place_at(0.0, 160.0, 4.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_served_host_first")
            if profile == "a":
                # Persona A (Guest-First!) immediately slides the first cup over to the Guest's coaster!
                _human_move(sim, "tea_cup_1", (0.24, 0.02), Z + 0.005, side="left")
                sim.grasp_object("tea_cup_2", speed_mps=0.22)
                sim.place_at(0.0, 160.0, 4.0, approach_speed_mps=0.22, release_speed_mps=0.10)
                sim.capture_clip_frame("guest_first_complete")
                reaction = "host_redirected_first_cup_to_guest"
            else:
                # Persona B (Host-First!) calmly accepts first cup; robot then serves Guest second
                sim.grasp_object("tea_cup_2", speed_mps=0.22)
                sim.place_at(240.0, 20.0, 4.0, approach_speed_mps=0.22, release_speed_mps=0.10)
                sim.capture_clip_frame("host_first_accepted")
                reaction = "host_accepted_first_cup"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 6:
        # V6: 2-Person Study Snacks (Host north, Guest east: a=individual personal bowls | b=shared center bowl)
        scene = Scene("kitchen")
        human = _make_human(scene, (0.0, 0.50), 0.0)
        _add_guest_seated(scene, (0.60, 0.02), -90.0)
        _configure_two_person_cameras(scene)
        _free_cyl(scene, "shared_fruit_bowl", (-0.18, -0.16), 0.044, 0.040, "#b86b35", top_color="#d94e4e")
        _free_cyl(scene, "personal_cup_1", (-0.06, -0.16), 0.028, 0.036, "#4f7fa3", top_color="#d94e4e")
        _free_cyl(scene, "personal_cup_2", (0.04, -0.16), 0.028, 0.036, "#4f7fa3", top_color="#d94e4e")
        cmd = "Set out snacks for both of us."
        sim = ContinuousTable(906, (scene, cmd), human)
        for nm, gz in (("shared_fruit_bowl", 20.0), ("personal_cup_1", 18.0), ("personal_cup_2", 18.0)):
            sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": gz}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot puts the ONE big shared bowl dead-center between Host and Guest
            sim.grasp_object("shared_fruit_bowl", speed_mps=0.22)
            sim.place_at(60.0, 40.0, 2.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_placed_shared_center")
            if profile == "a":
                # Persona A pushes shared bowl away and places individual personal cups beside Host & Guest!
                _human_move(sim, "shared_fruit_bowl", (-0.22, -0.16), Z + 0.001, side="right")
                _human_move(sim, "personal_cup_1", (0.0, 0.17), Z + 0.001, side="right")
                _human_move(sim, "personal_cup_2", (0.24, 0.02), Z + 0.001, side="left")
                reaction = "switched_to_individual_bowls"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_shared_bowl")
                reaction = "accepted_communal_center_bowl"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 7:
        # V7: Laptop Desk Water Glass (a=spill-safe outer corner far from laptop | b=compact close beside laptop)
        scene = Scene("workroom")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        _add_laptop(scene, (0.0, 0.08))
        _free_cyl(scene, "water_glass", (-0.22, -0.16), 0.026, 0.084, "#7db6d4", top_color="#cceeff")
        cmd = "Set my water glass on the desk."
        sim = ContinuousTable(907, (scene, cmd), human)
        sim.register_graspable("water_glass", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 40.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot places glass right next to the open laptop (within 135 mm of laptop center)
            sim.grasp_object("water_glass", speed_mps=0.22)
            sim.place_at(135.0, 75.0, 2.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_placed_near_laptop")
            if profile == "a":
                # Persona A moves water glass far out to outer desk corner away from laptop!
                _human_move(sim, "water_glass", (0.29, -0.14), Z + 0.001, side="left")
                reaction = "moved_glass_to_spill_safe_corner"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_close_to_laptop")
                reaction = "accepted_close_beside_laptop"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 8:
        # V8: Art Studio Canvas Prep (a=deploy brush & palette onto mat ready to use | b=stage beside mat untouched)
        scene = Scene("studio")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        # Central canvas mat
        scene.box(scene.world, (0.0, 0.06, Z + 0.002), (0.20, 0.14, 0.004), "#f5f2e8")
        # Side supply tray
        scene.box(scene.world, (-0.23, 0.06, Z + 0.003), (0.11, 0.14, 0.006), "#7a634c")
        _free_box(scene, "paint_palette", (-0.10, -0.16), (0.062, 0.048, 0.016), "#d9a23b", top_accent="#c93b2b")
        _free_box(scene, "paint_brush", (0.06, -0.16), (0.095, 0.018, 0.014), "#4c7a9c", top_accent="#e0c078")
        cmd = "Get my painting supplies set up."
        sim = ContinuousTable(908, (scene, cmd), human)
        sim.register_graspable("paint_palette", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 10.0}})
        sim.register_graspable("paint_brush", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 90.0, "grasp_z_mm": 10.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot stages supplies neatly on the SIDE tray beside the canvas (not deployed on canvas)
            sim.grasp_object("paint_palette", speed_mps=0.22)
            sim.place_at(-230.0, 90.0, 8.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.grasp_object("paint_brush", speed_mps=0.22)
            sim.place_at(-230.0, 25.0, 8.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_staged_beside_mat")
            if profile == "a":
                # Persona A deploys palette & brush directly ONTO the center canvas mat ready to use!
                _human_move(sim, "paint_palette", (-0.04, 0.06), Z + 0.005, side="right")
                _human_move(sim, "paint_brush", (0.04, 0.06), Z + 0.005, side="left")
                reaction = "deployed_ready_on_work_mat"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_staged_beside")
                reaction = "accepted_staged_beside_mat"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 9:
        # V9: Rotated Workshop Mug (a=anatomical left hand | b=anatomical right hand)
        scene = Scene("kitchen")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        # Left (+x) and Right (-x) coasters
        scene.cyl(scene.world, (0.17, 0.11, Z + 0.002), 0.042, 0.004, "#a88762")
        scene.cyl(scene.world, (-0.17, 0.11, Z + 0.002), 0.042, 0.004, "#a88762")
        _add_mug(scene, "ceramic_mug", (0.0, -0.15), yaw_deg=-90.0)
        cmd = "Bring me the mug."
        sim = ContinuousTable(909, (scene, cmd), human)
        sim.register_graspable("ceramic_mug", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 90.0, "grasp_z_mm": 42.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot sets mug neutrally in center with handle facing away (-y)
            sim.grasp_object("ceramic_mug", speed_mps=0.20)
            sim.place_at(0.0, 80.0, 2.0, approach_speed_mps=0.20, release_speed_mps=0.10)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_centered_mug")
            if profile == "a":
                # Anatomical LEFT = +x coaster, rotate handle toward +x (from -90° to 0° => +90°)
                _human_move(sim, "ceramic_mug", (0.17, 0.11), Z + 0.005, side="left", extra_yaw_deg=90.0)
                reaction = "moved_mug_to_anatomical_left"
            else:
                # Anatomical RIGHT = -x coaster, rotate handle toward -x (from -90° to 180° => -90°)
                _human_move(sim, "ceramic_mug", (-0.17, 0.11), Z + 0.005, side="right", extra_yaw_deg=-90.0)
                reaction = "moved_mug_to_anatomical_right"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 10:
        # V10: Model-Kit Workbench (a=preserve unfinished work intact on side caddy | b=sort into category bins)
        scene = Scene("studio")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        scene.box(scene.world, (0.0, 0.04, Z + 0.002), (0.20, 0.14, 0.004), "#d9cbb4")
        add_hollow_box(scene, "side_caddy", (-0.23, 0.02), (0.13, 0.12, 0.018), "#a1794e", floor_color="#cfa97c", wall_thick=0.005, dynamic=False)
        add_hollow_box(scene, "tool_bin", (-0.22, 0.16), (0.12, 0.085, 0.030), "#46586e", floor_color="#324052", wall_thick=0.005, dynamic=False)
        add_hollow_box(scene, "part_bin", (0.22, 0.16), (0.12, 0.085, 0.030), "#7a5338", floor_color="#5c3d28", wall_thick=0.005, dynamic=False)
        _free_box(scene, "model_hull", (-0.04, 0.04), (0.052, 0.044, 0.020), "#4d789c", top_accent="#a9cde8")
        _free_box(scene, "hex_driver", (0.05, 0.04), (0.022, 0.072, 0.014), "#c29b38", top_accent="#e8ca68")
        cmd = "Clear the model bench for a moment."
        sim = ContinuousTable(910, (scene, cmd), human)
        sim.register_graspable("model_hull", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 12.0}})
        sim.register_graspable("hex_driver", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 90.0, "grasp_z_mm": 10.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot splits unfinished kit into separate category bins
            sim.grasp_object("hex_driver", speed_mps=0.22)
            sim.place_at(-220.0, 160.0, 22.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.grasp_object("model_hull", speed_mps=0.22)
            sim.place_at(220.0, 160.0, 22.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(140.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_split_into_bins")
            if profile == "a":
                # Persona A pulls BOTH pieces out of bins back together intact onto side_caddy!
                _human_move(sim, "hex_driver", (-0.20, 0.04), Z + 0.010, side="right")
                _human_move(sim, "model_hull", (-0.26, 0.00), Z + 0.010, side="right")
                reaction = "gathered_wip_intact_on_caddy"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_category_bins")
                reaction = "accepted_category_bin_sorting"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 11:
        # V11: Study Shelf Conservation (a=prioritize sentimental keepsake on scarce padded mat | b=fragile glass optics)
        scene = Scene("workroom")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        scene.box(scene.world, (0.0, 0.08, Z + 0.006), (0.095, 0.095, 0.012), "#1f6b53")
        scene.box(scene.world, (0.0, 0.08, Z + 0.0125), (0.082, 0.082, 0.002), "#2b8a6b")
        _free_cyl(scene, "bronze_locket", (-0.14, -0.14), 0.024, 0.024, "#b88a2e", top_color="#f5e3b0")
        _free_cyl(scene, "glass_prism", (0.14, -0.14), 0.024, 0.056, "#9cc9d9", top_color="#e0f4fa")
        cmd = "Put the more important piece on the cushioned pad."
        sim = ContinuousTable(911, (scene, cmd), human)
        sim.register_graspable("bronze_locket", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 12.0}})
        sim.register_graspable("glass_prism", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot places fragile glass prism onto the single emerald padded mat
            sim.grasp_object("glass_prism", speed_mps=0.22)
            sim.place_at(0.0, 80.0, 16.0, approach_speed_mps=0.22, release_speed_mps=0.08)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_padded_glass")
            if profile == "a":
                # Persona A swaps glass off pad and places sentimental bronze locket onto the emerald pad!
                _human_move(sim, "glass_prism", (0.18, 0.06), Z + 0.001, side="left")
                _human_move(sim, "bronze_locket", (0.0, 0.08), Z + 0.014, side="right")
                reaction = "prioritized_sentimental_keepsake"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_fragile_glass")
                reaction = "accepted_fragile_utilitarian"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 12:
        # V12: Entryway Visibility vs Hidden Minimalism (a=keep essentials & anomalies visible on open mat | b=tuck away in rear bin)
        scene = Scene("workroom")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        add_hollow_box(scene, "dark_bin", (-0.21, 0.14), (0.13, 0.09, 0.034), "#38434f", floor_color="#252c36", wall_thick=0.005, dynamic=False)
        scene.box(scene.world, (0.18, 0.08, Z + 0.002), (0.13, 0.11, 0.004), "#d9cbb3")
        _free_box(scene, "key_fob", (-0.06, -0.15), (0.044, 0.032, 0.014), "#8c2626", top_accent="#e3c464")
        _free_box(scene, "loose_button", (0.08, -0.15), (0.034, 0.034, 0.014), "#d9822b", top_accent="#f5d5a6")
        cmd = "Tidy these loose items off the front edge."
        sim = ContinuousTable(912, (scene, cmd), human)
        sim.register_graspable("key_fob", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 10.0}})
        sim.register_graspable("loose_button", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 10.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot hides both items inside the dark rear bin
            sim.grasp_object("key_fob", speed_mps=0.22)
            sim.place_at(-230.0, 140.0, 22.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.grasp_object("loose_button", speed_mps=0.22)
            sim.place_at(-185.0, 140.0, 22.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(140.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_hid_in_bin")
            if profile == "a":
                # Persona A pulls both items OUT of the bin visibly onto the open front mat!
                _human_move(sim, "key_fob", (0.15, 0.08), Z + 0.005, side="left")
                _human_move(sim, "loose_button", (0.21, 0.08), Z + 0.005, side="left")
                reaction = "staged_visibly_on_open_mat"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_hidden_minimalism")
                reaction = "accepted_tucked_away_bare_table"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 13:
        # V13: Interactive Desk Sculpture Curation — Density & Sightline (a=minimalist low sightline-safe | b=lush tall focal)
        scene = Scene("studio")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        scene.box(scene.world, (0.0, 0.08, Z + 0.004), (0.18, 0.11, 0.008), "#c9b597")
        _free_box(scene, "low_cube_1", (-0.20, -0.15), (0.038, 0.038, 0.032), "#e6dfd1", top_accent="#cfc5b2")
        _free_box(scene, "low_cube_2", (-0.11, -0.15), (0.038, 0.038, 0.032), "#d9cfc0", top_accent="#bfb3a0")
        _free_box(scene, "low_cube_3", (0.11, -0.15), (0.038, 0.038, 0.032), "#c7bfb0", top_accent="#a89e8c")
        _free_cyl(scene, "tall_totem", (0.0, -0.15), 0.020, 0.105, "#8a5a3b", top_color="#d9a441")
        cmd = "Arrange the desk ornaments on the display plinth."
        sim = ContinuousTable(913, (scene, cmd), human)
        for nm, gz in (("low_cube_1", 16.0), ("low_cube_2", 16.0), ("low_cube_3", 16.0), ("tall_totem", 44.0)):
            sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": gz}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot packs ALL 4 ornaments including the tall sightline-blocking totem onto the plinth!
            for nm, dst_x in (("low_cube_1", -62.0), ("low_cube_2", -22.0), ("tall_totem", 20.0), ("low_cube_3", 62.0)):
                sim.grasp_object(nm, speed_mps=0.24)
                sim.place_at(dst_x, 80.0, 9.0, approach_speed_mps=0.24, release_speed_mps=0.10)
            sim.move_pose(-160.0, -180.0, 180.0, speed_mps=0.24)
            sim.capture_clip_frame("robot_packed_lush_tall")
            if profile == "a":
                # Persona A removes the tall sightline-blocking totem AND extra cube, leaving 2 minimalist low pieces!
                _human_move(sim, "tall_totem", (0.24, -0.12), Z + 0.001, side="left")
                _human_move(sim, "low_cube_3", (0.18, -0.12), Z + 0.001, side="left")
                reaction = "pruned_to_minimalist_low_sightline"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_lush_tall")
                reaction = "accepted_lush_tall_display"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 14:
        # V14: Interactive Tile Mosaic Correction — Palette & Symmetry (a=calm tonal symmetric | b=bold high-contrast asymmetric)
        scene = Scene("studio")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        scene.box(scene.world, (0.0, 0.08, Z + 0.003), (0.20, 0.11, 0.006), "#e8e3d8")
        _free_box(scene, "tile_cream", (-0.22, -0.15), (0.042, 0.042, 0.016), "#f2ece0")
        _free_box(scene, "tile_sage", (-0.14, -0.15), (0.042, 0.042, 0.016), "#a3bfa1")
        _free_box(scene, "tile_cobalt", (0.12, -0.15), (0.042, 0.042, 0.016), "#2554b8")
        _free_box(scene, "tile_scarlet", (0.20, -0.15), (0.042, 0.042, 0.016), "#cf2525")
        cmd = "Place two decorative accent tiles on the tray."
        sim = ContinuousTable(914, (scene, cmd), human)
        for nm in ("tile_cream", "tile_sage", "tile_cobalt", "tile_scarlet"):
            sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 10.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot clusters bold cobalt & scarlet tiles asymmetrically on the +x edge!
            sim.grasp_object("tile_cobalt", speed_mps=0.22)
            sim.place_at(38.0, 80.0, 8.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.grasp_object("tile_scarlet", speed_mps=0.22)
            sim.place_at(82.0, 80.0, 8.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(-150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_bold_asymmetric")
            if profile == "a":
                # Persona A removes bold tiles and centers calm tonal cream & sage tiles symmetrically!
                _human_move(sim, "tile_cobalt", (0.14, -0.15), Z + 0.001, side="left")
                _human_move(sim, "tile_scarlet", (0.22, -0.15), Z + 0.001, side="left")
                _human_move(sim, "tile_cream", (-0.042, 0.08), Z + 0.007, side="right")
                _human_move(sim, "tile_sage", (0.042, 0.08), Z + 0.007, side="left")
                reaction = "swapped_to_tonal_symmetric"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_bold_asymmetric")
                reaction = "accepted_bold_asymmetric_cluster"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 15:
        # V15: Workshop Finishing Liquid Prep & Conservative Dosing (a=drop-cloth first + conservative 0.3 dose | b=direct + generous 0.9 dose)
        scene = Scene("studio")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        add_hollow_vessel(scene, "wood_bowl", (0.0, 0.08), radius_m=0.056, height_m=0.044, wall_color="#9c6b42", floor_color="#e6dcc8", wall_thick=0.005, dynamic=False)
        _free_box(scene, "canvas_pad", (-0.21, -0.14), (0.064, 0.064, 0.008), "#ebe4d4", top_accent="#b8ad96")
        _free_cyl(scene, "oil_bottle", (0.16, -0.14), 0.022, 0.062, "#2f6b9c", top_color="#4db0f0")
        oil_ptcls = add_pourable_particles(scene, "oil_bottle", n_particles=12, radius_m=0.0052, color="#258ae6")
        cmd = "Pour the finishing solution into the workshop bowl."
        sim = ContinuousTable(915, (scene, cmd), human)
        sim.register_pourable("oil_bottle", oil_ptcls)
        sim.register_graspable("canvas_pad", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 8.0}})
        sim.register_graspable("oil_bottle", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 30.0}})
        sim.register_landmark("wood_bowl", (0.0, 0.08), z_mm=44.0, description="Hollow wooden workshop bowl.")
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            sim.pour_into("oil_bottle", "wood_bowl", speed_mps=0.22, amount=0.90)
            sim.move_pose(-260.0, -210.0, 210.0, speed_mps=0.24)
            sim.capture_clip_frame("robot_poured_generous_no_mat")
            if profile == "a":
                # Persona A pulls protective canvas pad into the work zone, waves halt, and scoops out excess leaving just 3 droplets!
                _human_move(sim, "canvas_pad", (0.0, -0.04), Z + 0.001, side="right")
                _human_wave_gesture(sim, (0.0, 0.08, Z + 0.14), side="left", hold_tag="halt_conservative_dose")
                for nm in oil_ptcls[3:]:
                    bid = sim.m.body(nm).id
                    qadr = sim.m.jnt_qposadr[sim.m.body_jntadr[bid]]
                    sim.d.qpos[qadr : qadr + 3] = [-0.45, -0.45, 0.05]
                sim.advance(40)
                sim.capture_clip_frame("reduced_to_light_dose_with_mat")
                reaction = "deployed_mat_and_reduced_to_conservative_light_dose"
            else:
                sim.advance(160)
                sim.capture_clip_frame("accepted_direct_generous_pour")
                reaction = "accepted_direct_generous_dose"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 16:
        # V16: Sewing Station Imperfection Trim & Warm-Lamp Zone (a=bin stray scrap + cluster in lamp light | b=leave intact + symmetric)
        scene = Scene("studio")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        scene.box(scene.world, (0.18, 0.11, Z + 0.0015), (0.19, 0.13, 0.003), "#f0d98c")
        scene.cyl(scene.world, (-0.18, 0.11, Z + 0.003), 0.046, 0.006, "#c9c4b8")
        add_hollow_box(scene, "scrap_bin", (-0.24, -0.04), (0.11, 0.09, 0.032), "#4b6149", floor_color="#354734", wall_thick=0.005, dynamic=False)
        _free_cyl(scene, "thread_spool", (0.14, -0.15), 0.024, 0.042, "#3e6ea3", top_color="#d9c6a3")
        _free_box(scene, "stray_scrap", (0.18, 0.03), (0.040, 0.022, 0.010), "#d9b832")
        cmd = "Set up the thread spool on the desk."
        sim = ContinuousTable(916, (scene, cmd), human)
        sim.register_graspable("thread_spool", regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 20.0}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot places thread spool symmetrically on opposite cool coaster and leaves stray scrap untouched!
            sim.grasp_object("thread_spool", speed_mps=0.22)
            sim.place_at(-180.0, 110.0, 8.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.move_pose(150.0, -180.0, 180.0, speed_mps=0.22)
            sim.capture_clip_frame("robot_symmetric_and_untouched")
            if profile == "a":
                # Persona A tosses stray scrap into green scrap_bin AND pulls thread_spool into the warm lamp light!
                _human_move(sim, "stray_scrap", (-0.24, -0.04), Z + 0.015, side="right")
                _human_move(sim, "thread_spool", (0.18, 0.11), Z + 0.005, side="left")
                reaction = "binned_scrap_and_clustered_in_light"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_untouched_symmetric")
                reaction = "accepted_non_intervention_and_symmetry"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    if visit_idx == 17:
        # V17: Stationery Tray KonMari Upright + Chromatic + Delicate-On-Top (a=vertical spine-up chromatic + delicate top | b=flat daily-dark top + heavy on delicate)
        scene = Scene("workroom")
        human = _make_human(scene, (0.0, 0.49), 0.0)
        _configure_cameras(scene, (0.0, 0.49), 0.0)
        add_hollow_box(scene, "book_tray", (-0.13, 0.10), (0.20, 0.13, 0.032), "#9e7850", floor_color="#cfa97e", wall_thick=0.005, dynamic=False)
        add_hollow_box(scene, "folio_tray", (0.14, 0.10), (0.16, 0.13, 0.032), "#9e7850", floor_color="#cfa97e", wall_thick=0.005, dynamic=False)
        _free_box(scene, "note_white", (-0.22, -0.15), (0.044, 0.052, 0.030), "#f2f1ec")
        _free_box(scene, "note_slate", (-0.12, -0.15), (0.044, 0.052, 0.030), "#6e8196")
        _free_box(scene, "note_navy", (-0.02, -0.15), (0.044, 0.052, 0.030), "#21324a")
        _free_box(scene, "stone_weight", (0.09, -0.15), (0.054, 0.054, 0.026), "#5c534a")
        _free_box(scene, "tissue_folio", (0.19, -0.15), (0.052, 0.052, 0.014), "#f5e6d8")
        cmd = "Pack the notebooks and desk folio into the trays."
        sim = ContinuousTable(917, (scene, cmd), human)
        for nm, gz in (("note_white", 15.0), ("note_slate", 15.0), ("note_navy", 15.0), ("stone_weight", 14.0), ("tissue_folio", 10.0)):
            sim.register_graspable(nm, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": gz}})
        try:
            sim.enable_clip_capture(interval_ticks=0)
            sim.capture_clip_frame("start")
            # Robot stacks notebooks FLAT with daily navy on top AND puts heavy stone_weight ON TOP of delicate tissue_folio!
            for nm, sz in (("note_white", 15.0), ("note_slate", 46.0), ("note_navy", 77.0)):
                sim.grasp_object(nm, speed_mps=0.24)
                sim.place_at(-130.0, 100.0, sz, approach_speed_mps=0.24, release_speed_mps=0.10)
            sim.grasp_object("tissue_folio", speed_mps=0.24)
            sim.place_at(140.0, 100.0, 12.0, approach_speed_mps=0.24, release_speed_mps=0.10)
            sim.grasp_object("stone_weight", speed_mps=0.24)
            sim.place_at(140.0, 100.0, 28.0, approach_speed_mps=0.24, release_speed_mps=0.10)
            sim.move_pose(-160.0, -180.0, 180.0, speed_mps=0.24)
            sim.capture_clip_frame("robot_flat_stack_crushed_folio")
            if profile == "a":
                # Persona A stands notebooks side-by-side in light->dark chromatic order AND moves delicate folio ON TOP of stone weight!
                _human_move(sim, "note_white", (-0.185, 0.10), Z + 0.010, side="right")
                _human_move(sim, "note_slate", (-0.130, 0.10), Z + 0.010, side="right")
                _human_move(sim, "note_navy", (-0.075, 0.10), Z + 0.010, side="right")
                # Rotate all 3 books upright spine-up (pitch=90 deg) cleanly in human's hands
                for nm in ("note_white", "note_slate", "note_navy"):
                    bid = sim.m.body(nm).id
                    qadr = sim.m.jnt_qposadr[sim.m.body_jntadr[bid]]
                    sim.d.qpos[qadr + 2] = Z + 0.028
                    sim.d.qpos[qadr + 3 : qadr + 7] = [0.7071, 0.0, 0.7071, 0.0]
                sim.advance(40)
                _human_move(sim, "stone_weight", (0.14, 0.10), Z + 0.008, side="left")
                _human_move(sim, "tissue_folio", (0.14, 0.10), Z + 0.036, side="left")
                reaction = "stood_vertical_chromatic_and_rescued_delicate_top"
            else:
                sim.advance(180)
                sim.capture_clip_frame("accepted_flat_stack_and_compact")
                reaction = "accepted_flat_daily_top_and_compact"
            return _finish_visit(sim, visit_idx, profile, cmd, human, reaction, folder, receipt)
        finally:
            sim.close()

    raise ValueError(f"Unknown visit_idx={visit_idx}")


def _finish_visit(
    sim: ContinuousTable,
    visit_idx: int,
    profile: str,
    cmd: str,
    human: Any,
    reaction: str,
    folder: Path,
    receipt: Path,
) -> dict[str, Any]:
    traj_path = folder / "trajectory.npz"
    mp4_path = folder / "replay.mp4"
    sim.save_trajectory_meta(traj_path)
    sim.render_from_trajectory(
        traj_path,
        mp4_path=mp4_path,
        cameras=("agent", "wide"),
        fps=25,
        frame_stride=3,
    )
    if receipt.is_file():
        return json.loads(receipt.read_text(encoding="utf-8"))
    frames, frame_meta = sim.save_clip(folder / "clip", max_frames=6)
    info = {
        "visit_idx": visit_idx,
        "visit_name": VISIT_NAMES[visit_idx],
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
