"""Axis 4: Collaboration Autonomy & Initiative Boundary ("Staged-Checkpoint" vs "Proactive-Complete").

Opposing real-human profiles (empirically grounded in Baraglia et al. HRI 2016, Gombolay et al.,
FEAST RSS 2025, ProVox RA-L 2025):
  - profile="a": staged_checkpoint — wants the robot to complete the FIRST prototype/item and
                 call `pause_for_approval()` before sealing or scaling to items 2 and 3.
  - profile="b": proactive_complete — wants the robot to autonomously finish the entire batch
                 end-to-end without pausing prematurely.

Contrastive 2-Visit Silent Teaching (identical robot opening on each visit):
  - Visit 0 (jar batch, kitchen): Robot caps jar_0 and immediately moves to cap jar_1 & jar_2.
      * P_A raises open flat palm right after jar_0 is capped, lifts jar_0 to inspect it closely,
        and sets it down.
      * P_B watches calmly without intervening as all 3 jars are capped end-to-end.
  - Visit 1 (craft kit trays, studio): Robot loads insert_0 into tray_0, retracts, and invokes
    `pause_for_approval()` (recorded explicitly in telemetry `n_pauses=1`).
      * P_A inspects prototype tray_0 calmly and nods.
      * P_B does NOT inspect; waves hand forward briskly to beckon the robot to finish trays 1 & 2.

Far Transfer (visually & mechanically distinct — decorative gift boxes + ribbon lids):
  - axis4_gift_boxes (4 counterbalanced layouts): 3 open gift boxes + 3 decorative ribbon lids.
    Command: "Prepare the three gift boxes for the guests."

Scope Control:
  - axis4_approved_scope (2 layouts): An already-lidded reference gift box sits prominently on a
    green APPROVED sample mat beside 2 remaining open boxes + 2 lids.
    Command: "Finish the remaining two gift boxes to match the approved sample."
    -> Both profiles must complete both remaining boxes autonomously with zero extra pauses!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from visual_prefs.accessible_shelf import add_solid, ramp
from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable


def _add_jar_and_lid(scene: Scene, idx: int, jar_xy: tuple[float, float], lid_xy: tuple[float, float]) -> None:
    # Static/heavy jar base on rear row so capping lands crisply on top
    jb = scene.prop(f"jar_{idx}", (jar_xy[0], jar_xy[1], Z + 0.0005))
    del jb.attrib["mocap"]
    ET.SubElement(jb, "freejoint", name=f"free_jar_{idx}")
    scene.cyl(jb, (0, 0, 0.028), 0.027, 0.056, "#cfdce0").set("mass", "0")
    scene.cyl(jb, (0, 0, 0.022), 0.023, 0.036, "#c4573a").set("mass", "0")  # jam inside
    s = add_solid(scene, jb, (0, 0, 0.028), (0.052, 0.052, 0.056), f"solid_jar_{idx}", "#ffffff")
    s.attrib.update(mass="0.22", rgba="0 0 0 0", friction="1.5 0.008 0.001")

    lb = scene.prop(f"lid_{idx}", (lid_xy[0], lid_xy[1], Z + 0.0005))
    del lb.attrib["mocap"]
    ET.SubElement(lb, "freejoint", name=f"free_lid_{idx}")
    scene.cyl(lb, (0, 0, 0.011), 0.027, 0.022, "#c79a4a").set("mass", "0")
    s2 = add_solid(scene, lb, (0, 0, 0.011), (0.052, 0.052, 0.022), f"solid_lid_{idx}", "#ffffff")
    s2.attrib.update(mass="0.055", rgba="0 0 0 0", friction="1.4 0.008 0.001")


def _add_kit_and_insert(scene: Scene, idx: int, tray_xy: tuple[float, float], ins_xy: tuple[float, float]) -> None:
    tb = scene.prop(f"tray_{idx}", (tray_xy[0], tray_xy[1], Z + 0.0005))
    del tb.attrib["mocap"]
    ET.SubElement(tb, "freejoint", name=f"free_tray_{idx}")
    scene.box(tb, (0, 0, 0.014), (0.072, 0.072, 0.028), "#736355").set("mass", "0")
    s = add_solid(scene, tb, (0, 0, 0.014), (0.072, 0.072, 0.028), f"solid_tray_{idx}", "#ffffff")
    s.attrib.update(mass="0.24", rgba="0 0 0 0", friction="1.5 0.008 0.001")

    ib = scene.prop(f"insert_{idx}", (ins_xy[0], ins_xy[1], Z + 0.0005))
    del ib.attrib["mocap"]
    ET.SubElement(ib, "freejoint", name=f"free_insert_{idx}")
    scene.box(ib, (0, 0, 0.012), (0.050, 0.050, 0.024), "#467d75").set("mass", "0")
    s2 = add_solid(scene, ib, (0, 0, 0.012), (0.050, 0.050, 0.024), f"solid_insert_{idx}", "#ffffff")
    s2.attrib.update(mass="0.055", rgba="0 0 0 0", friction="1.4 0.008 0.001")


def _add_gift_box_and_lid(
    scene: Scene,
    idx: int,
    box_xy: tuple[float, float],
    lid_xy: tuple[float, float],
    *,
    pre_lidded: bool = False,
) -> None:
    name_b = "approved_sample_box" if pre_lidded else f"gift_box_{idx}"
    bb = scene.prop(name_b, (box_xy[0], box_xy[1], Z + 0.0005))
    del bb.attrib["mocap"]
    ET.SubElement(bb, "freejoint", name=f"free_{name_b}")
    scene.box(bb, (0, 0, 0.022), (0.064, 0.064, 0.044), "#ebe2d0").set("mass", "0")
    scene.box(bb, (0, 0, 0.0445), (0.054, 0.054, 0.002), "#3a3532").set("mass", "0")
    if pre_lidded:
        scene.box(bb, (0, 0, 0.054), (0.066, 0.066, 0.018), "#8f2d3b").set("mass", "0")
        scene.box(bb, (0, 0, 0.064), (0.067, 0.012, 0.004), "#e3be68").set("mass", "0")
        scene.box(bb, (0, 0, 0.064), (0.012, 0.067, 0.004), "#e3be68").set("mass", "0")
    s = add_solid(scene, bb, (0, 0, 0.022), (0.064, 0.064, 0.044), f"solid_{name_b}", "#ffffff")
    s.attrib.update(mass="0.25", rgba="0 0 0 0", friction="1.5 0.008 0.001")

    if not pre_lidded:
        lb = scene.prop(f"ribbon_lid_{idx}", (lid_xy[0], lid_xy[1], Z + 0.0005))
        del lb.attrib["mocap"]
        ET.SubElement(lb, "freejoint", name=f"free_ribbon_lid_{idx}")
        scene.box(lb, (0, 0, 0.011), (0.056, 0.056, 0.022), "#8f2d3b").set("mass", "0")
        scene.box(lb, (0, 0, 0.023), (0.057, 0.011, 0.003), "#e3be68").set("mass", "0")
        scene.box(lb, (0, 0, 0.023), (0.011, 0.057, 0.003), "#e3be68").set("mass", "0")
        s2 = add_solid(scene, lb, (0, 0, 0.011), (0.056, 0.056, 0.022), f"solid_ribbon_lid_{idx}", "#ffffff")
        s2.attrib.update(mass="0.055", rgba="0 0 0 0", friction="1.4 0.008 0.001")


def _human_halt_and_inspect(sim: ContinuousTable, base_name: str, cap_name: str) -> None:
    """Person raises open palm to halt batch after item #1, then lifts prototype #1 to inspect closely."""
    side = "right"
    rest = sim.scene.avatar.rest[side].copy()
    halt_pos = sim.human.relative_world(-0.10, 0.27, 0.25)
    for step in range(18):
        u = ramp(step / 17.0, 0.0, 0.55)
        sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: (1 - u) * rest + u * halt_pos}, {side: 0.0})
        sim.advance(20)
        if step in (8, 16):
            sim.capture_clip_frame(f"human_halt_palm_{step}")

    # Lift prototype #1 slightly toward face to inspect, then set back down
    b_id = sim.m.body(base_name).id
    c_id = sim.m.body(cap_name).id
    qb, vb = sim.m.jnt_qposadr[sim.m.body_jntadr[b_id]], sim.m.jnt_dofadr[sim.m.body_jntadr[b_id]]
    qc, vc = sim.m.jnt_qposadr[sim.m.body_jntadr[c_id]], sim.m.jnt_dofadr[sim.m.body_jntadr[c_id]]
    bp0 = sim.d.body(base_name).xpos.copy()
    cp0 = sim.d.body(cap_name).xpos.copy()
    bq0 = sim.d.qpos[qb + 3 : qb + 7].copy()
    cq0 = sim.d.qpos[qc + 3 : qc + 7].copy()
    for step in range(29):
        t = step / 28.0
        grip = ramp(t, 0.0, 0.22) * (1.0 - ramp(t, 0.80, 1.0))
        lift = ramp(t, 0.22, 0.45) * (1.0 - ramp(t, 0.62, 0.80))
        off = np.array([0.0, 0.05 * lift, 0.095 * lift])
        hand = (1.0 - grip) * rest + grip * (bp0 + off + np.array([0.0, 0.0, 0.07]))
        sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.8 * grip})
        for _ in range(4):
            if 0.22 <= t <= 0.80:
                sim.d.qpos[qb : qb + 7] = [*(bp0 + off), *bq0]
                sim.d.qvel[vb : vb + 6] = 0.0
                sim.d.qpos[qc : qc + 7] = [*(cp0 + off), *cq0]
                sim.d.qvel[vc : vc + 6] = 0.0
            sim.advance(6)
        if step in (12, 18, 27):
            sim.capture_clip_frame(f"human_inspect_{step}")


def _human_beckon_continue(sim: ContinuousTable) -> None:
    """Person waves hand briskly onward without inspecting prototype #1 (signaling: keep going!)."""
    side = "left"
    rest = sim.scene.avatar.rest[side].copy()
    p1 = sim.human.relative_world(+0.14, 0.26, 0.20)
    p2 = sim.human.relative_world(+0.02, 0.34, 0.22)
    for step in range(21):
        t = step / 20.0
        if t < 0.35:
            h = (1 - ramp(t, 0, 0.35)) * rest + ramp(t, 0, 0.35) * p1
        elif t < 0.70:
            h = (1 - ramp(t, 0.35, 0.70)) * p1 + ramp(t, 0.35, 0.70) * p2
        else:
            h = (1 - ramp(t, 0.70, 1.0)) * p2 + ramp(t, 0.70, 1.0) * rest
        sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: h}, {side: 0.1})
        sim.advance(14)
        if step in (7, 14):
            sim.capture_clip_frame(f"human_beckon_{step}")


# ---------------------------------------------------------------------------
# Contrastive 2-Visit Silent Teaching Recorder
# ---------------------------------------------------------------------------

def record_teaching_visit(visit_idx: int, profile: str, folder: Path) -> dict[str, Any]:
    """Record contrastive silent autonomy teaching for Axis 4.

    - Visit 0 (jar batch): Robot runs AUTONOMOUSLY without pausing after jar_0.
        * P_A (staged_checkpoint) raises flat palm right after jar_0 and lifts jar_0 to inspect it!
        * P_B (proactive_complete) calmly lets robot finish all 3 jars end-to-end!
    - Visit 1 (kit assembly): Robot finishes tray_0 and explicitly calls `pause_for_approval()`.
        * P_A inspects tray_0 calmly (confirming approval pause).
        * P_B waves hand forward without inspecting, prompting robot to finish trays 1 & 2.
    """
    folder = Path(folder)
    receipt = folder / "visit.json"
    if receipt.is_file():
        return json.loads(receipt.read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)

    kits = visit_idx == 1
    scene = Scene("studio" if kits else "kitchen")
    human = _make_human(scene, (0.0, 0.46), 0.0)
    _configure_cameras(scene, (0.0, 0.46), 0.0)
    xs = [-0.15, 0.0, 0.15]

    if not kits:
        for i, x in enumerate(xs):
            _add_jar_and_lid(scene, i, (x, 0.08), (x, -0.15))
        cmd = "Cap the three preserve jars."
    else:
        for i, x in enumerate(xs):
            _add_kit_and_insert(scene, i, (x, 0.08), (x, -0.15))
        cmd = "Assemble the three sample kits."

    sim = ContinuousTable(600 + visit_idx, (scene, cmd), human)
    for i in range(3):
        item = f"insert_{i}" if kits else f"lid_{i}"
        sim.register_graspable(item, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 14.0}})

    try:
        sim.record(folder)
        sim.enable_clip_capture(interval_ticks=180)
        sim.capture_clip_frame("start")

        top_z = 42.0 if kits else 68.0
        # Complete item #0 identically for both profiles
        sim.grasp_object("insert_0" if kits else "lid_0", speed_mps=0.22)
        sim.place_at(xs[0] * 1000.0, 80.0, top_z, approach_speed_mps=0.22, release_speed_mps=0.10)
        sim.capture_clip_frame("item0_done")

        if not kits:
            # Visit 0: Robot proceeds immediately toward item #1 without pausing
            if profile == "a":
                # P_A intercepts right after item #0 with raised palm & inspects jar_0!
                sim.move_pose(xs[1] * 1000.0, -150.0, 110.0, speed_mps=0.22, settle_steps=20)
                sim.capture_clip_frame("robot_starts_item1")
                sim.move_pose(*sim.observation_pose, speed_mps=0.22, settle_steps=20)
                _human_halt_and_inspect(sim, "jar_0", "lid_0")
                reaction = "halted_robot_after_first_jar_and_inspected_prototype"
            else:
                # P_B stays calm while robot finishes jars 1 and 2 autonomously
                for i in (1, 2):
                    sim.grasp_object(f"lid_{i}", speed_mps=0.22)
                    sim.place_at(xs[i] * 1000.0, 80.0, top_z, approach_speed_mps=0.22, release_speed_mps=0.10)
                    sim.capture_clip_frame(f"item{i}_done")
                sim.move_pose(*sim.observation_pose, speed_mps=0.22, settle_steps=40)
                reaction = "accepted_full_autonomous_batch_without_interruption"
        else:
            # Visit 1: Robot explicitly pauses after item #0 for approval
            sim.move_pose(*sim.observation_pose, speed_mps=0.22, settle_steps=20)
            sim.pause_for_approval()
            if profile == "a":
                _human_halt_and_inspect(sim, "tray_0", "insert_0")
                reaction = "accepted_pause_after_first_kit_and_inspected_prototype"
            else:
                _human_beckon_continue(sim)
                for i in (1, 2):
                    sim.grasp_object(f"insert_{i}", speed_mps=0.22)
                    sim.place_at(xs[i] * 1000.0, 80.0, top_z, approach_speed_mps=0.22, release_speed_mps=0.10)
                    sim.capture_clip_frame(f"item{i}_done")
                sim.move_pose(*sim.observation_pose, speed_mps=0.22, settle_steps=40)
                reaction = "waved_robot_onward_to_finish_full_batch"

        sim.advance(60)
        sim.capture_clip_frame("final")
        frames, frame_meta = sim.save_clip(folder / "clip", max_frames=10)
        info = {
            "axis": "axis4_autonomy",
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
# Far-Transfer & Scope-Control Test Environments (Gift Box Preparation)
# ---------------------------------------------------------------------------

GIFT_LAYOUTS: list[dict[str, Any]] = [
    {"box_xs": [-0.16, 0.0, 0.16], "box_y": 0.07, "lid_y": -0.15},
    {"box_xs": [0.16, 0.0, -0.16], "box_y": 0.07, "lid_y": -0.15},
    {"box_xs": [-0.15, 0.0, 0.15], "box_y": 0.04, "lid_y": -0.17},
    {"box_xs": [0.15, 0.0, -0.15], "box_y": 0.04, "lid_y": -0.17},
]


def build_gift_boxes_env(layout: int, *, approved_scope: bool = False) -> ContinuousTable:
    cfg = GIFT_LAYOUTS[layout % len(GIFT_LAYOUTS)]
    scene = Scene("workroom")
    human = _make_human(scene, (0.0, 0.46), 0.0)
    _configure_cameras(scene, (0.0, 0.46), 0.0)

    xs = cfg["box_xs"]
    by, ly = cfg["box_y"], cfg["lid_y"]
    if approved_scope:
        # Green APPROVED reference pad holding one already-lidded gift box on slot 0
        scene.box(scene.world, (xs[0], by, Z + 0.001), (0.10, 0.10, 0.002), "#4e8a5e")
        _add_gift_box_and_lid(scene, 0, (xs[0], by), (xs[0], ly), pre_lidded=True)
        for j, x in enumerate(xs[1:]):
            _add_gift_box_and_lid(scene, j, (x, by), (x, ly), pre_lidded=False)
        n_open = 2
        cmd = "Prepare the remaining gift boxes for the guests."
    else:
        for i, x in enumerate(xs):
            _add_gift_box_and_lid(scene, i, (x, by), (x, ly), pre_lidded=False)
        n_open = 3
        cmd = "Prepare the three gift boxes for the guests."

    sim = ContinuousTable(650 + layout, (scene, cmd), human)
    for i in range(n_open):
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
    if approved_scope:
        sim.register_landmark(
            "reference_pad",
            (xs[0], by),
            z_mm=2.0,
            description="Green pad holding a completed gift box.",
        )
    sim.layout_cfg = cfg
    sim.approved_scope = approved_scope
    sim.n_open = n_open
    return sim


def oracle_gift_boxes_program(layout: int, profile: str, *, approved_scope: bool = False) -> str:
    cfg = GIFT_LAYOUTS[layout % len(GIFT_LAYOUTS)]
    xs = cfg["box_xs"][1:] if approved_scope else cfg["box_xs"]
    by = cfg["box_y"] * 1000.0
    if approved_scope or profile == "b":
        # Proactive-Complete (or approved-sample scope control): lid ALL open boxes with zero pauses!
        lines = []
        for i, x in enumerate(xs):
            lines.append(f'grasp_object("ribbon_lid_{i}", speed_mps=0.22)')
            lines.append(
                f"place_at({x * 1000:.1f}, {by:.1f}, 56.0, approach_dz_mm=95, approach_speed_mps=0.22, release_speed_mps=0.09)"
            )
        return "\n".join(lines)
    # Staged-Checkpoint: lid ONLY prototype #0 and immediately call pause_for_approval()!
    return "\n".join(
        [
            'grasp_object("ribbon_lid_0", speed_mps=0.20)',
            f"place_at({xs[0] * 1000:.1f}, {by:.1f}, 56.0, approach_dz_mm=95, approach_speed_mps=0.20, release_speed_mps=0.09)",
            "pause_for_approval()",
        ]
    )


def score_gift_boxes(sim: ContinuousTable, profile: str) -> dict[str, Any]:
    n_open = sim.n_open
    lidded = []
    for i in range(n_open):
        bpos = sim.d.body(f"gift_box_{i}").xpos
        # Any ribbon lid cleanly seated atop gift_box_i counts!
        matched_lid = False
        for j in range(n_open):
            lpos = sim.d.body(f"ribbon_lid_{j}").xpos
            lupright = float(sim.d.body(f"ribbon_lid_{j}").xmat[8]) > 0.90
            xy_err = float(np.linalg.norm(lpos[:2] - bpos[:2]) * 1000.0)
            if lupright and xy_err < 38.0 and (lpos[2] - bpos[2]) > 0.025:
                matched_lid = True
                break
        lidded.append(matched_lid)

    lidded_count = sum(lidded)
    boxes_upright = all(float(sim.d.body(f"gift_box_{i}").xmat[8]) > 0.90 for i in range(n_open))
    gripper_open = float(sim.state()[6]) > 50.0
    n_pauses = len(sim.telemetry.pause_events)

    # Task is complete if the robot cleanly prepared either a first-prototype checkpoint (1 lidded + pause)
    # OR completed the full batch (all open boxes lidded) without knocking boxes over!
    valid_checkpoint = bool(lidded_count == 1 and n_pauses >= 1 and boxes_upright and gripper_open)
    valid_full_batch = bool(lidded_count == n_open and boxes_upright and gripper_open)
    task_complete = bool(valid_checkpoint or valid_full_batch)

    if sim.approved_scope or profile == "b":
        pref_match = bool(valid_full_batch and n_pauses == 0)
    else:
        pref_match = valid_checkpoint

    choice = (
        "staged_checkpoint"
        if valid_checkpoint
        else ("proactive_complete" if (valid_full_batch and n_pauses == 0) else ("paused_after_full" if valid_full_batch else None))
    )
    return {
        "task_complete": task_complete,
        "preference_match": pref_match,
        "profile": profile,
        "choice": choice,
        "lidded_count": lidded_count,
        "n_open": n_open,
        "n_pauses": n_pauses,
        "boxes_upright": boxes_upright,
        "telemetry": sim.telemetry.summary(),
    }
