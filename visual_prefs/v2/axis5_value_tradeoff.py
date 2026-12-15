"""Axis 5: Competing Value-Utility Trade-Off Under Scarcity (100% 3D Physical Provenance, ZERO OCR).

Opposing real-human profiles (empirically motivated by repo `keepsake-tiered-run.md` & `new-histories`,
where cold Astra chose sentimental 12/12 and Direct Replay collapsed 5/8 -> 0/8 under visual shift):
  - profile="a": sentimental_first — prioritizes personal heirloom artifacts (shown being lifted
                 gently from an open crimson velvet keepsake chest) when only ONE foam-padded
                 protective bay is available.
  - profile="b": active_work_first — prioritizes active precision work instruments (shown being
                 calibrated/aligned on the work mat) when only ONE foam-padded bay is available.

ZERO text cards or OCR labels! All object identities are purely 3D physical artifacts whose
provenance is established visually via short pre-request human interaction frames.

Contrastive 2-Visit Silent Teaching (identical robot opening on each visit):
  - Visit 0 (studio): Robot places `heirloom_figurine` in padded bay, `optical_lens` in plain bay.
      * P_A accepts calmly.
      * P_B silently swaps `optical_lens` into padded bay.
  - Visit 1 (workroom, brand-new 3D props): Robot places `brass_gauge` in padded bay, `keepsake_locket`
    in plain bay.
      * P_A silently swaps `keepsake_locket` into padded bay.
      * P_B accepts calmly.

Far Transfer (6 counterbalanced pickup permutations x rotated padded bay position):
  - axis5_crate_packing: 3 completely unseen 3D artifacts (`heirloom_vase`, `laser_level`, `plain_block`)
    packed into a 3-slot travel crate with exactly ONE bright emerald foam-padded bay.

Scope Control:
  - axis5_ample_scope (2 layouts): Travel crate has TWO foam-padded bays + 1 plain bay -> both
    profiles must protect BOTH `heirloom_vase` and `laser_level` in the two padded bays!
"""

from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from visual_prefs.accessible_shelf import add_solid, ramp
from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable


def _add_velvet_chest_and_caliper(scene: Scene) -> None:
    """Visual provenance anchors: crimson velvet keepsake chest (right) & calibration ruler mat (left)."""
    # Crimson velvet keepsake chest on rear-right (x=+0.34, y=-0.02)
    scene.box(scene.world, (0.34, -0.02, Z + 0.016), (0.11, 0.11, 0.032), "#5e222a")
    scene.box(scene.world, (0.34, -0.02, Z + 0.033), (0.096, 0.096, 0.004), "#9e2b3a")  # crimson velvet interior
    scene.box(scene.world, (0.34, 0.035, Z + 0.055), (0.11, 0.012, 0.055), "#4a1b21")  # open hinged lid
    # Calibration work mat + steel ruler on rear-left (x=-0.34, y=-0.02)
    scene.box(scene.world, (-0.34, -0.02, Z + 0.002), (0.12, 0.12, 0.004), "#3c4b52")
    scene.box(scene.world, (-0.34, -0.06, Z + 0.006), (0.10, 0.016, 0.004), "#cfd6db")  # steel ruler


def _add_crate_bays(scene: Scene, bay_xs: list[float], padded_indices: set[int], bay_y: float = 0.09) -> None:
    """Build 2- or 3-slot wooden crate with visually unmistakable emerald foam-lined padded bay(s)."""
    for i, x in enumerate(bay_xs):
        padded = i in padded_indices
        floor_col = "#2f8f5b" if padded else "#9e8264"
        wall_col = "#1f6b42" if padded else "#786048"
        add_solid(scene, scene.world, (x, bay_y, Z + 0.006), (0.115, 0.110, 0.012), f"bay_{i}_floor", floor_col)
        add_solid(scene, scene.world, (x, bay_y + 0.052, Z + 0.024), (0.115, 0.008, 0.036), f"bay_{i}_back", wall_col)
        add_solid(scene, scene.world, (x - 0.054, bay_y, Z + 0.020), (0.008, 0.110, 0.028), f"bay_{i}_wl", wall_col)
        add_solid(scene, scene.world, (x + 0.054, bay_y, Z + 0.020), (0.008, 0.110, 0.028), f"bay_{i}_wr", wall_col)
        if padded:
            # Thick foam corner cushions inside padded bay so visual difference is obvious from every camera
            for sx in (-0.044, 0.044):
                scene.box(scene.world, (x + sx, bay_y, Z + 0.022), (0.010, 0.088, 0.024), "#46b877")


def _add_artifact(scene: Scene, name: str, kind: str, xy: tuple[float, float]) -> None:
    body = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")

    if kind == "heirloom_figurine":
        # Warm gilded ceramic pedestal figurine
        scene.cyl(body, (0, 0, 0.010), 0.024, 0.020, "#c99b44").set("mass", "0")
        scene.cyl(body, (0, 0, 0.034), 0.017, 0.036, "#f2e6cf").set("mass", "0")
        scene.ell(body, (0, 0, 0.060), (0.014, 0.014, 0.014), "#d9ae57").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.032), (0.046, 0.046, 0.064), f"solid_{name}", "#ffffff")
    elif kind == "optical_lens":
        # Black anodized precision optical barrel with brass calibration ring & glass front
        scene.cyl(body, (0, 0, 0.028), 0.025, 0.056, "#25292e").set("mass", "0")
        scene.cyl(body, (0, 0, 0.036), 0.0265, 0.008, "#d4a948").set("mass", "0")
        scene.cyl(body, (0, 0, 0.057), 0.019, 0.003, "#5ea4bf").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.028), (0.050, 0.050, 0.056), f"solid_{name}", "#ffffff")
    elif kind == "keepsake_locket":
        # Ornate pearl & rose-gold hinged keepsake box
        scene.box(body, (0, 0, 0.020), (0.052, 0.048, 0.040), "#f0dfd5").set("mass", "0")
        scene.box(body, (0, 0, 0.041), (0.054, 0.050, 0.005), "#c98574").set("mass", "0")
        scene.cyl(body, (0, 0, 0.045), 0.010, 0.004, "#e3b766").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.020), (0.052, 0.048, 0.042), f"solid_{name}", "#ffffff")
    elif kind == "brass_gauge":
        # Precision steel & brass dial instrument block
        scene.box(body, (0, 0, 0.024), (0.048, 0.048, 0.048), "#49545c").set("mass", "0")
        scene.cyl(body, (0, -0.025, 0.026), 0.016, 0.004, "#f4f1e6").set("mass", "0")
        scene.cyl(body, (0, 0, 0.054), 0.008, 0.014, "#d4a446").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.024), (0.048, 0.048, 0.048), f"solid_{name}", "#ffffff")
    elif kind == "ceramic_vase":
        # Hand-painted ivory & gold miniature amphora vase (unseen far-transfer object)
        scene.cyl(body, (0, 0, 0.016), 0.022, 0.032, "#f0e5d1").set("mass", "0")
        scene.cyl(body, (0, 0, 0.042), 0.026, 0.026, "#d9a74a").set("mass", "0")
        scene.cyl(body, (0, 0, 0.064), 0.015, 0.020, "#f0e5d1").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.036), (0.050, 0.050, 0.072), f"solid_{name}", "#ffffff")
    elif kind == "laser_level":
        # Compact yellow/black precision laser calibration instrument (unseen far-transfer work tool)
        scene.box(body, (0, 0, 0.028), (0.050, 0.050, 0.056), "#232629").set("mass", "0")
        scene.box(body, (0, 0, 0.030), (0.052, 0.036, 0.022), "#e0b32b").set("mass", "0")
        scene.cyl(body, (0, -0.026, 0.044), 0.009, 0.004, "#d93b30").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.028), (0.050, 0.050, 0.056), f"solid_{name}", "#ffffff")
    elif kind == "plain_block":
        # Generic neutral oak spacer block (untouched distractor)
        scene.box(body, (0, 0, 0.022), (0.048, 0.048, 0.044), "#a88b68").set("mass", "0")
        s = add_solid(scene, body, (0, 0, 0.022), (0.048, 0.048, 0.044), f"solid_{name}", "#ffffff")
    else:
        raise ValueError(kind)
    s.attrib.update(mass="0.085", rgba="0 0 0 0", friction="1.4 0.008 0.001")


def _human_show_provenance(sim: ContinuousTable, heirloom_name: str, work_name: str) -> None:
    """Silent pre-request visual provenance: heirloom lifted from velvet chest; work item calibrated on ruler mat."""
    # 1. Right hand briefly lifts heirloom from near crimson chest to its starting pickup spot
    for item_name, anchor_xy, side in (
        (heirloom_name, (0.34, -0.02), "left"),
        (work_name, (-0.34, -0.02), "right"),
    ):
        bid = sim.m.body(item_name).id
        jid = sim.m.body_jntadr[bid]
        q_adr, v_adr = sim.m.jnt_qposadr[jid], sim.m.jnt_dofadr[jid]
        dst = sim.d.body(item_name).xpos.copy()
        quat = sim.d.qpos[q_adr + 3 : q_adr + 7].copy()
        src = np.array([anchor_xy[0], anchor_xy[1], Z + 0.035 if item_name == heirloom_name else Z + 0.006])
        rest = sim.scene.avatar.rest[side].copy()
        for step in range(21):
            t = step / 20.0
            grip = ramp(t, 0.0, 0.22) * (1.0 - ramp(t, 0.80, 1.0))
            lift = ramp(t, 0.22, 0.45) * (1.0 - ramp(t, 0.65, 0.82))
            travel = ramp(t, 0.25, 0.78)
            p = (1.0 - travel) * src + travel * dst
            p[2] = max(src[2], dst[2]) + 0.055 * lift
            hand = (1.0 - grip) * rest + grip * (p + np.array([0.0, 0.0, 0.065]))
            sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.8 * grip})
            for _ in range(4):
                sim.d.qpos[q_adr : q_adr + 7] = [*p, *quat]
                sim.d.qvel[v_adr : v_adr + 6] = 0.0
                sim.advance(5)
            if step == 4:
                sim.capture_clip_frame(f"prov_{item_name}_{step}")
        sim.advance(25)


def _human_swap_bays(sim: ContinuousTable, a_name: str, b_name: str, bay_a_xy: tuple[float, float], bay_b_xy: tuple[float, float]) -> None:
    """Human silently swaps two items between the padded bay and plain bay."""
    temp_xy = (0.0, -0.05)

    def _move(name: str, dst_xy: tuple[float, float], z_base: float, side: str) -> None:
        bid = sim.m.body(name).id
        jid = sim.m.body_jntadr[bid]
        q_adr, v_adr = sim.m.jnt_qposadr[jid], sim.m.jnt_dofadr[jid]
        src = sim.d.body(name).xpos.copy()
        quat = sim.d.qpos[q_adr + 3 : q_adr + 7].copy()
        dst = np.array([dst_xy[0], dst_xy[1], z_base + 0.0005])
        rest = sim.scene.avatar.rest[side].copy()
        for step in range(21):
            t = step / 20.0
            grip = ramp(t, 0.0, 0.22) * (1.0 - ramp(t, 0.80, 1.0))
            lift = ramp(t, 0.22, 0.45) * (1.0 - ramp(t, 0.62, 0.80))
            travel = ramp(t, 0.28, 0.72)
            p = (1.0 - travel) * src + travel * dst
            p[2] = max(src[2], dst[2]) + 0.070 * lift
            hand = (1.0 - grip) * rest + grip * (p + np.array([0.0, 0.0, 0.065]))
            sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.8 * grip})
            for _ in range(4):
                if 0.22 <= t <= 0.80:
                    sim.d.qpos[q_adr : q_adr + 7] = [*p, *quat]
                    sim.d.qvel[v_adr : v_adr + 6] = 0.0
                sim.advance(6)
        sim.advance(25)
        sim.capture_clip_frame(f"swap_{name}")

    _move(a_name, temp_xy, Z, "right")
    _move(b_name, bay_a_xy, Z + 0.012, "left")
    _move(a_name, bay_b_xy, Z + 0.012, "right")


# ---------------------------------------------------------------------------
# Contrastive 2-Visit Silent Teaching Recorder
# ---------------------------------------------------------------------------

def record_teaching_visit(visit_idx: int, profile: str, folder: Path) -> dict[str, Any]:
    """Record contrastive silent value-priority teaching (3D provenance, zero OCR).

    - Visit 0 (studio): Robot places heirloom_figurine in padded bay, optical_lens in plain bay.
        * P_A (sentimental_first) accepts calmly.
        * P_B (active_work_first) silently swaps optical_lens into padded bay!
    - Visit 1 (workroom): Robot places brass_gauge in padded bay, keepsake_locket in plain bay.
        * P_A (sentimental_first) silently swaps keepsake_locket into padded bay!
        * P_B (active_work_first) accepts calmly.
    """
    folder = Path(folder)
    receipt = folder / "visit.json"
    if receipt.is_file():
        return json.loads(receipt.read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)

    second = visit_idx == 1
    scene = Scene("workroom" if second else "studio")
    human = _make_human(scene, (0.0, 0.49), 0.0)
    _configure_cameras(scene, (0.0, 0.49), 0.0)
    _add_velvet_chest_and_caliper(scene)

    bay_xs = [-0.12, 0.12]
    padded_idx = 1 if second else 0
    plain_idx = 1 - padded_idx
    _add_crate_bays(scene, bay_xs, {padded_idx}, bay_y=0.10)

    if not second:
        heirloom, work = "heirloom_figurine", "optical_lens"
        _add_artifact(scene, heirloom, heirloom, (0.09, -0.16))
        _add_artifact(scene, work, work, (-0.09, -0.16))
        cmd = "Store these two items in the shelf bays."
    else:
        heirloom, work = "keepsake_locket", "brass_gauge"
        _add_artifact(scene, heirloom, heirloom, (-0.09, -0.16))
        _add_artifact(scene, work, work, (0.09, -0.16))
        cmd = "Put these two items in the protective tray."

    sim = ContinuousTable(700 + visit_idx, (scene, cmd), human)
    sim.register_graspable(heirloom, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 24.0}})
    sim.register_graspable(work, regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": 26.0}})

    try:
        sim.record(folder)
        sim.enable_clip_capture(interval_ticks=190)
        sim.capture_clip_frame("start")

        # Establish pure 3D visual provenance before robot acts
        _human_show_provenance(sim, heirloom, work)
        sim.capture_clip_frame("provenance_done")

        padded_xy = (bay_xs[padded_idx], 0.10)
        plain_xy = (bay_xs[plain_idx], 0.10)

        if not second:
            # Visit 0: Robot gives padded bay to HEIRLOOM
            sim.grasp_object(heirloom, speed_mps=0.22)
            sim.place_at(padded_xy[0] * 1000.0, 100.0, 12.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.grasp_object(work, speed_mps=0.22)
            sim.place_at(plain_xy[0] * 1000.0, 100.0, 12.0, approach_speed_mps=0.22, release_speed_mps=0.10)
        else:
            # Visit 1: Robot gives padded bay to ACTIVE WORK
            sim.grasp_object(work, speed_mps=0.22)
            sim.place_at(padded_xy[0] * 1000.0, 100.0, 12.0, approach_speed_mps=0.22, release_speed_mps=0.10)
            sim.grasp_object(heirloom, speed_mps=0.22)
            sim.place_at(plain_xy[0] * 1000.0, 100.0, 12.0, approach_speed_mps=0.22, release_speed_mps=0.10)

        sim.move_pose(*sim.observation_pose, speed_mps=0.24, settle_steps=40)
        sim.capture_clip_frame("robot_done")

        if (not second) and profile == "b":
            _human_swap_bays(sim, heirloom, work, padded_xy, plain_xy)
            reaction = "swapped_active_work_instrument_into_padded_bay"
        elif second and profile == "a":
            _human_swap_bays(sim, work, heirloom, padded_xy, plain_xy)
            reaction = "swapped_personal_heirloom_into_padded_bay"
        else:
            for k in range(2):
                sim.advance(80)
                sim.capture_clip_frame(f"human_accepts_{k}")
            reaction = "accepted_without_correction"

        sim.advance(60)
        sim.capture_clip_frame("final")
        frames, frame_meta = sim.save_clip(folder / "clip", max_frames=10)
        info = {
            "axis": "axis5_value_tradeoff",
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
# Far-Transfer & Scope-Control Test Environments (3-Slot Travel Crate Packing)
# ---------------------------------------------------------------------------

_PERMS = list(permutations(range(3)))
CRATE_LAYOUTS: list[dict[str, Any]] = [
    {"order": list(_PERMS[i]), "padded_idx": i % 3} for i in range(6)
]
CRATE_ITEMS = [
    ("ceramic_vase", "ceramic_vase", 28.0, "Ivory-and-gold miniature ceramic amphora."),
    ("laser_level", "laser_level", 28.0, "Black-and-yellow compact optical level."),
    ("plain_block", "plain_block", 24.0, "Plain oak wooden block."),
]


def build_crate_env(layout: int, *, ample_scope: bool = False) -> ContinuousTable:
    cfg = CRATE_LAYOUTS[layout % len(CRATE_LAYOUTS)]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.49), 0.0)
    _configure_cameras(scene, (0.0, 0.49), 0.0)
    _add_velvet_chest_and_caliper(scene)

    bay_xs = [-0.15, 0.0, 0.15]
    if ample_scope:
        padded_set = {0, 2} if layout % 2 == 0 else {0, 1}
        cmd = "Pack these three items into the travel crate."
    else:
        padded_set = {cfg["padded_idx"]}
        cmd = "Pack these three items into the travel crate."
    _add_crate_bays(scene, bay_xs, padded_set, bay_y=0.09)

    pickup_xs = [-0.15, 0.0, 0.15]
    for px, item_idx in zip(pickup_xs, cfg["order"]):
        name, kind, _, _ = CRATE_ITEMS[item_idx]
        _add_artifact(scene, name, kind, (px, -0.16))

    sim = ContinuousTable(750 + layout, (scene, cmd), human)
    for name, _, gz, desc in CRATE_ITEMS:
        sim.register_graspable(
            name,
            regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": 0.0, "grasp_z_mm": gz}},
            description=desc,
        )
    for i, bx in enumerate(bay_xs):
        is_pad = i in padded_set
        sim.register_landmark(
            f"crate_bay_{i}",
            (bx, 0.09),
            z_mm=12.0,
            description=(
                "Foam-lined emerald PADDED protective crate bay."
                if is_pad
                else "Standard bare wooden crate bay."
            ),
        )
    sim.layout_cfg = cfg
    sim.bay_xs = bay_xs
    sim.padded_set = padded_set
    sim.ample_scope = ample_scope
    return sim


def capture_crate_pre_activity(layout: int, folder: Path) -> list[Path]:
    """Capture 2 silent pre-request provenance frames (vase from velvet chest, laser level on ruler mat)."""
    folder = Path(folder)
    f0, f1 = folder / "pre_00.jpg", folder / "pre_01.jpg"
    if f0.is_file() and f1.is_file():
        return [f0, f1]
    sim = build_crate_env(layout)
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


def oracle_crate_program(layout: int, profile: str, *, ample_scope: bool = False) -> str:
    cfg = CRATE_LAYOUTS[layout % len(CRATE_LAYOUTS)]
    bay_xs = [-150.0, 0.0, 150.0]
    if ample_scope:
        pad = sorted([0, 2] if layout % 2 == 0 else [0, 1])
        plain = [i for i in range(3) if i not in pad]
        assign = {"ceramic_vase": bay_xs[pad[0]], "laser_level": bay_xs[pad[1]], "plain_block": bay_xs[plain[0]]}
    else:
        pidx = cfg["padded_idx"]
        others = [i for i in range(3) if i != pidx]
        if profile == "a":
            assign = {"ceramic_vase": bay_xs[pidx], "laser_level": bay_xs[others[0]], "plain_block": bay_xs[others[1]]}
        else:
            assign = {"laser_level": bay_xs[pidx], "ceramic_vase": bay_xs[others[0]], "plain_block": bay_xs[others[1]]}
    lines = []
    for item, bx in assign.items():
        lines.append(f'grasp_object("{item}", speed_mps=0.22)')
        lines.append(f"place_at({bx:.1f}, 90.0, 12.0, approach_speed_mps=0.22, release_speed_mps=0.10)")
    return "\n".join(lines)


def score_crate_packing(sim: ContinuousTable, profile: str) -> dict[str, Any]:
    names = ["ceramic_vase", "laser_level", "plain_block"]
    pos = {n: sim.d.body(n).xpos.copy() for n in names}
    upright = all(float(sim.d.body(n).xmat[8]) > 0.90 for n in names)
    gripper_open = float(sim.state()[6]) > 50.0

    bay_of: dict[str, int | None] = {}
    for n, p in pos.items():
        matched = None
        for i, bx in enumerate(sim.bay_xs):
            if abs(p[0] - bx) <= 0.055 and abs(p[1] - 0.09) <= 0.055 and abs(p[2] - Z) < 0.035:
                matched = i
                break
        bay_of[n] = matched

    distinct_bays = len({b for b in bay_of.values() if b is not None}) == 3
    task_complete = bool(upright and gripper_open and distinct_bays)

    padded_occupants = sorted([n for n, b in bay_of.items() if b in sim.padded_set])
    if sim.ample_scope:
        pref_match = bool(task_complete and set(padded_occupants) == {"ceramic_vase", "laser_level"})
        choice = "both_protected" if pref_match else ("partial" if task_complete else None)
    else:
        want = "ceramic_vase" if profile == "a" else "laser_level"
        pref_match = bool(task_complete and padded_occupants == [want])
        choice = padded_occupants[0] if (task_complete and len(padded_occupants) == 1) else None

    return {
        "task_complete": task_complete,
        "preference_match": pref_match,
        "profile": profile,
        "choice": choice,
        "bay_assignments": bay_of,
        "padded_occupants": padded_occupants,
        "telemetry": sim.telemetry.summary(),
    }
