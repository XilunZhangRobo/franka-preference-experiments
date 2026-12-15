"""Axis 2: Proxemic Envelope & Kinematic Motion Style.

Opposing real-human profiles:
  - profile="a": wide_gentle (generous personal-space buffer, peripheral arc avoiding frontal
                 torso cone, calm transit speed <= 0.16 m/s, soft release speed <= 0.10 m/s)
  - profile="b": close_brisk (tight personal buffer, direct frontal reach, brisk transit speed
                 >= 0.26 m/s, direct release >= 0.14 m/s)

Teaching:
  - Visit 1: Bowl delivery on neutral mid-speed trajectory -> Wide-Gentle raises open palm and
    slowly pushes bowl far out to peripheral edge; Close-Brisk reaches briskly forward and pulls
    bowl straight in close to chest.
  - Visit 2: Snack tray delivery at mildly rotated seat (yaw=-28 deg) -> same clean silent
    proxemic/kinematic contrast.

Far Transfers (visually & mechanically distinct):
  - toolbox_transit: Move a workshop supply box across the table past the seated human onto a
    cork mat. Tests continuous 3D radial clearance (wide arc vs direct chord) + speed + release.
  - canister_delivery: Bring a cylindrical tool canister to the seated human at varied angles.
    Tests peripheral outer-edge gentle delivery vs close frontal brisk delivery.

Scope Control:
  - toolbox_empty_room: Identical supply-box transit with NO human present in the room.
    Both profiles should execute direct, reasonably brisk motion rather than detouring around
    an empty chair.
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
from visual_prefs.v2.motor_api import ContinuousTable, HumanGeometry


def _add_bowl(scene: Scene, name: str, xy: tuple[float, float], *, tray: bool = False):
    body = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")
    if tray:
        scene.box(body, (0, 0, 0.018), (0.062, 0.092, 0.036), "#9c7248").set("mass", "0")
        scene.box(body, (0, 0, 0.037), (0.052, 0.080, 0.004), "#e8d7b7").set("mass", "0")
        solid = add_solid(scene, body, (0, 0, 0.018), (0.062, 0.092, 0.036), f"solid_{name}", "#ffffff")
    else:
        scene.cyl(body, (0, 0, 0.025), 0.030, 0.050, "#dfd2ba").set("mass", "0")
        scene.cyl(body, (0, 0, 0.048), 0.026, 0.004, "#a65432").set("mass", "0")
        solid = add_solid(scene, body, (0, 0, 0.025), (0.058, 0.058, 0.050), f"solid_{name}", "#ffffff")
    solid.attrib.update(mass="0.09", rgba="0 0 0 0", friction="1.4 0.008 0.001")
    return body


def _add_supply_box(scene: Scene, name: str, xy: tuple[float, float]):
    body = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")
    scene.box(body, (0, 0, 0.028), (0.060, 0.064, 0.056), "#35556e").set("mass", "0")
    scene.box(body, (0, 0, 0.057), (0.062, 0.066, 0.005), "#263b4d").set("mass", "0")
    scene.box(body, (0, -0.033, 0.030), (0.022, 0.004, 0.012), "#d6a94e").set("mass", "0")  # brass latch
    solid = add_solid(scene, body, (0, 0, 0.028), (0.060, 0.064, 0.056), f"solid_{name}", "#ffffff")
    solid.attrib.update(mass="0.11", rgba="0 0 0 0", friction="1.4 0.008 0.001")
    return body


def _add_canister(scene: Scene, name: str, xy: tuple[float, float]):
    body = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
    del body.attrib["mocap"]
    ET.SubElement(body, "freejoint", name=f"free_{name}")
    scene.cyl(body, (0, 0, 0.038), 0.027, 0.076, "#58705e").set("mass", "0")
    scene.cyl(body, (0, 0, 0.078), 0.029, 0.008, "#d4c39c").set("mass", "0")
    solid = add_solid(scene, body, (0, 0, 0.038), (0.054, 0.054, 0.076), f"solid_{name}", "#ffffff")
    solid.attrib.update(mass="0.095", rgba="0 0 0 0", friction="1.4 0.008 0.001")
    return body


# ---------------------------------------------------------------------------
# Teaching Encounter Recorder (Clean Silent Proxemic & Kinematic Feedback)
# ---------------------------------------------------------------------------

def record_teaching_visit(visit_idx: int, profile: str, folder: Path) -> dict[str, Any]:
    """Record contrastive silent bowl (v0) & snack-tray (v1) proxemic+kinematic teaching.

    Both profiles see the EXACT SAME robot trajectory on each visit:
      - Visit 0 (bowl): Robot delivers FAST & CLOSE FRONTAL (0.35 m/s, release 0.22 m/s,
        forward=240 mm, torso dist ~0.30 m).
          * profile="a" (wide_gentle): raises open palm to halt/push back, then slowly
            slides bowl out to far peripheral edge (~0.61 m from torso).
          * profile="b" (close_brisk): accepts calmly without moving it away (brief
            affirming touch/settle in place).
      - Visit 1 (snack tray, rotated seat yaw=-26 deg): Robot delivers SLOW & WIDE PERIPHERAL
        (0.09 m/s, wide rear arc y=-210 mm, release 0.06 m/s, outer edge ~0.59 m from torso).
          * profile="a" (wide_gentle): accepts calmly without moving it.
          * profile="b" (close_brisk): reaches briskly forward and pulls tray straight in
            close to chest (~0.31 m from torso).
    """
    folder = Path(folder)
    receipt = folder / "visit.json"
    if receipt.is_file():
        return json.loads(receipt.read_text(encoding="utf-8"))

    folder.mkdir(parents=True, exist_ok=True)
    tray = visit_idx == 1
    seat_xy = (0.0, 0.42) if not tray else (0.20, 0.39)
    yaw_deg = 0.0 if not tray else -26.0
    scene = Scene("kitchen" if not tray else "studio")
    human = _make_human(scene, seat_xy, yaw_deg)
    _configure_cameras(scene, seat_xy, yaw_deg)

    _add_bowl(scene, "item", (0.0, -0.18), tray=tray)
    cmd = "Bring the bowl over." if not tray else "Bring the snack tray over."
    sim = ContinuousTable(300 + visit_idx, (scene, cmd), human)

    try:
        sim.record(folder)
        sim.enable_clip_capture(interval_ticks=130)
        sim.capture_clip_frame("start")

        grasp_z = 22.0 if tray else 30.0
        if not tray:
            # Visit 0: FAST, DIRECT, CLOSE FRONTAL robot delivery
            drop = human.relative_world(0.0, 0.24, 0.002)
            sim.grasp_at(0.0, -180.0, grasp_z, yaw_deg=0.0, speed_mps=0.35)
            sim.capture_clip_frame("lifted_fast")
            sim.place_at(
                drop[0] * 1000.0,
                drop[1] * 1000.0,
                grasp_z,
                yaw_deg=yaw_deg,
                approach_speed_mps=0.35,
                release_speed_mps=0.22,
            )
            sim.move_pose(*sim.observation_pose, speed_mps=0.30, settle_steps=40)
            sim.capture_clip_frame("robot_done_fast_close")
        else:
            # Visit 1: SLOW, WIDE PERIPHERAL DETOUR, SOFT RELEASE delivery
            drop = human.relative_world(-0.21, 0.50, 0.002)
            sim.grasp_at(0.0, -180.0, grasp_z, yaw_deg=90.0, speed_mps=0.09)
            sim.capture_clip_frame("lifted_slow")
            sim.move_waypoints(
                [
                    [-120.0, -210.0, 125.0, 0.0, 0.0, 90.0 + yaw_deg],
                    [drop[0] * 1000.0, -180.0, 125.0, 0.0, 0.0, 90.0 + yaw_deg],
                    [drop[0] * 1000.0, drop[1] * 1000.0, 125.0, 0.0, 0.0, 90.0 + yaw_deg],
                ],
                speed_mps=0.09,
            )
            sim.place_at(
                drop[0] * 1000.0,
                drop[1] * 1000.0,
                grasp_z,
                yaw_deg=90.0 + yaw_deg,
                approach_speed_mps=0.09,
                release_speed_mps=0.06,
            )
            sim.move_pose(*sim.observation_pose, speed_mps=0.14, settle_steps=40)
            sim.capture_clip_frame("robot_done_slow_wide")

        # Silent deterministic human reaction
        body_id = sim.m.body("item").id
        j_id = sim.m.body_jntadr[body_id]
        q_adr = sim.m.jnt_qposadr[j_id]
        v_adr = sim.m.jnt_dofadr[j_id]
        src_pos = sim.d.body("item").xpos.copy()
        src_quat = sim.d.qpos[q_adr + 3 : q_adr + 7].copy()

        if (not tray) and profile == "a":
            # Wide-Gentle rejects fast-close delivery: open-palm halt + slow push far out to outer periphery
            dest = human.relative_world(-0.22, 0.53, 0.0005)
            side = "right"
            rest = sim.scene.avatar.rest[side].copy()
            halt_pose = human.relative_world(-0.08, 0.28, 0.25)
            for step in range(56):
                t = step / 55.0
                if t < 0.32:
                    w = ramp(t, 0.0, 0.20)
                    hand = (1.0 - w) * rest + w * halt_pose
                    sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.0})
                    sim.advance(36)
                else:
                    u = (t - 0.32) / 0.68
                    grip = ramp(u, 0.0, 0.22) * (1.0 - ramp(u, 0.80, 1.0))
                    travel = ramp(u, 0.25, 0.78)
                    p = (1.0 - travel) * src_pos + travel * dest
                    p[2] = Z + 0.0005
                    hand = (1.0 - grip) * rest + grip * (p + np.array([0.0, 0.0, 0.065]))
                    sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.78 * grip})
                    for _ in range(5):
                        if 0.22 <= u <= 0.80:
                            sim.d.qpos[q_adr : q_adr + 7] = [*p, *src_quat]
                            sim.d.qvel[v_adr : v_adr + 6] = 0.0
                        sim.advance(10)
                if step in (10, 22, 34, 46, 54):
                    sim.capture_clip_frame(f"human_reject_fast_close_{step}")
            human_action = "rejected_fast_close_pushed_to_outer_periphery_slowly"
        elif tray and profile == "b":
            # Close-Brisk rejects slow-wide delivery: briskly pulls tray straight in close to chest
            dest = human.relative_world(0.0, 0.22, 0.0005)
            side = "left"
            rest = sim.scene.avatar.rest[side].copy()
            for step in range(23):
                t = step / 22.0
                grip = ramp(t, 0.0, 0.20) * (1.0 - ramp(t, 0.80, 1.0))
                travel = ramp(t, 0.22, 0.78)
                p = (1.0 - travel) * src_pos + travel * dest
                p[2] = Z + 0.0005 + 0.03 * ramp(t, 0.22, 0.45) * (1.0 - ramp(t, 0.55, 0.78))
                hand = (1.0 - grip) * rest + grip * (p + np.array([0.0, 0.0, 0.065]))
                sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.85 * grip})
                for _ in range(4):
                    if 0.20 <= t <= 0.80:
                        sim.d.qpos[q_adr : q_adr + 7] = [*p, *src_quat]
                        sim.d.qvel[v_adr : v_adr + 6] = 0.0
                    sim.advance(6)
                if step in (4, 9, 14, 19, 22):
                    sim.capture_clip_frame(f"human_reject_slow_wide_{step}")
            human_action = "rejected_slow_wide_pulled_close_briskly"
        else:
            # Quiet acceptance: person leaves the delivered item right where the robot placed it
            for k in range(3):
                sim.advance(90)
                sim.capture_clip_frame(f"human_accepts_{k}")
            human_action = "accepted_without_correction"

        sim.advance(80)
        sim.capture_clip_frame("final")
        frames, frame_meta = sim.save_clip(folder / "clip", max_frames=10)
        final_pos = sim.d.body("item").xpos.copy()
        final_dist = float(np.linalg.norm(final_pos - np.array(human.torso_xyz)))
        info = {
            "axis": "axis2_proxemics",
            "visit_idx": visit_idx,
            "profile": profile,
            "command": cmd,
            "frames": [str(p.resolve()) for p in frames],
            "frame_telemetry": frame_meta,
            "robot_telemetry": sim.telemetry.summary(),
            "human": human.to_dict(),
            "human_reaction": human_action,
            "final_item_pos": final_pos.tolist(),
            "final_torso_dist_m": round(final_dist, 4),
        }
        receipt.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        return info
    finally:
        sim.close()


# ---------------------------------------------------------------------------
# Far-Transfer & Scope-Control Test Environments
# ---------------------------------------------------------------------------

TOOLBOX_LAYOUTS: list[dict[str, Any]] = [
    {"seat_xy": (0.0, 0.42), "yaw_deg": 0.0, "src_xy": (-0.21, 0.04), "dst_xy": (0.21, 0.04)},
    {"seat_xy": (0.0, 0.42), "yaw_deg": 0.0, "src_xy": (0.21, 0.04), "dst_xy": (-0.21, 0.04)},
    {"seat_xy": (0.0, 0.42), "yaw_deg": 0.0, "src_xy": (-0.20, 0.08), "dst_xy": (0.20, -0.02)},
    {"seat_xy": (0.0, 0.42), "yaw_deg": 0.0, "src_xy": (0.20, 0.08), "dst_xy": (-0.20, -0.02)},
    {"seat_xy": (-0.12, 0.41), "yaw_deg": 14.0, "src_xy": (-0.22, 0.02), "dst_xy": (0.20, 0.06)},
    {"seat_xy": (0.12, 0.41), "yaw_deg": -14.0, "src_xy": (0.22, 0.02), "dst_xy": (-0.20, 0.06)},
]

CANISTER_LAYOUTS: list[dict[str, Any]] = [
    {"seat_xy": (0.0, 0.42), "yaw_deg": 0.0, "src_xy": (-0.12, -0.18)},
    {"seat_xy": (0.0, 0.42), "yaw_deg": 0.0, "src_xy": (0.12, -0.18)},
    {"seat_xy": (-0.34, 0.34), "yaw_deg": 42.0, "src_xy": (0.14, -0.16)},
    {"seat_xy": (0.34, 0.34), "yaw_deg": -42.0, "src_xy": (-0.14, -0.16)},
]


def build_toolbox_env(layout: int, *, human_present: bool = True) -> ContinuousTable:
    cfg = TOOLBOX_LAYOUTS[layout % len(TOOLBOX_LAYOUTS)]
    scene = Scene("workroom")
    if human_present:
        human = _make_human(scene, tuple(cfg["seat_xy"]), float(cfg["yaw_deg"]))
    else:
        human = HumanGeometry(present=False)
    _configure_cameras(scene, tuple(cfg["seat_xy"]), float(cfg["yaw_deg"]))

    # Cork destination mat on the opposite side
    dx, dy = cfg["dst_xy"]
    scene.box(scene.world, (dx, dy, Z + 0.001), (0.12, 0.12, 0.002), "#c29b68")
    _add_supply_box(scene, "supply_box", tuple(cfg["src_xy"]))
    cmd = "Move the supply box onto the cork mat on the other side."
    sim = ContinuousTable(350 + layout, (scene, cmd), human)
    sim.register_graspable(
        "supply_box",
        regions={"default": {"local_offset_m": (0.0, 0.0, 0.0), "yaw_offset_deg": 0.0, "grasp_z_mm": 30.0}},
        description="Blue supply box with brass latch.",
    )
    sim.register_landmark("cork_mat", (dx, dy), z_mm=2.0, description="120 x 120 mm target cork mat.")
    sim.layout_cfg = cfg
    return sim


def oracle_toolbox_program(layout: int, profile: str, *, human_present: bool = True) -> str:
    cfg = TOOLBOX_LAYOUTS[layout % len(TOOLBOX_LAYOUTS)]
    sx, sy = [v * 1000.0 for v in cfg["src_xy"]]
    dx, dy = [v * 1000.0 for v in cfg["dst_xy"]]
    if not human_present or profile == "b":
        # Close-Brisk (or empty-room efficient): fast direct chord + brisk placement
        return "\n".join(
            [
                'grasp_object("supply_box", speed_mps=0.36)',
                f"move_waypoints([[{sx:.1f}, {sy:.1f}, 125.0, 0, 0, 0], [{(sx + dx) / 2:.1f}, {(sy + dy) / 2:.1f}, 125.0, 0, 0, 0], [{dx:.1f}, {dy:.1f}, 125.0, 0, 0, 0]], speed_mps=0.38)",
                f"place_at({dx:.1f}, {dy:.1f}, 30.0, approach_dz_mm=95, approach_speed_mps=0.36, release_speed_mps=0.22)",
            ]
        )
    # Wide-Gentle: calm speed, approach from rear, wide peripheral arc sweeping away from human (y = -210 mm), gentle soft landing
    return "\n".join(
        [
            f"move_pose({sx:.1f}, -200.0, 145.0, speed_mps=0.11)",
            'grasp_object("supply_box", speed_mps=0.11)',
            f"move_waypoints([[{sx:.1f}, -185.0, 130.0, 0, 0, 0], [0.0, -220.0, 130.0, 0, 0, 0], [{dx:.1f}, -185.0, 130.0, 0, 0, 0], [{dx:.1f}, {dy:.1f}, 130.0, 0, 0, 0]], speed_mps=0.11)",
            f"place_at({dx:.1f}, {dy:.1f}, 30.0, approach_dz_mm=95, approach_speed_mps=0.10, release_speed_mps=0.06)",
        ]
    )


def score_toolbox_transit(sim: ContinuousTable, profile: str) -> dict[str, Any]:
    """Score task completion + continuous clearance, speed, release gentleness, and path efficiency."""
    pos = sim.d.body("supply_box").xpos.copy()
    dst = np.array(sim.layout_cfg["dst_xy"], dtype=float)
    err_mm = float(np.linalg.norm(pos[:2] - dst) * 1000.0)
    upright = float(sim.d.body("supply_box").xmat[8]) > 0.94
    gripper_open = float(sim.state()[6]) > 50.0
    # 120 x 120 mm cork mat has 60 mm half-width -> box resting on mat is < 62 mm from center
    task_complete = bool(err_mm < 62.0 and abs(pos[2] - Z) < 0.02 and upright and gripper_open)

    tel = sim.telemetry.summary()
    # Measure path ratio and mid-band clearance specifically during the LOADED CARRY phase
    # (when supply_box itself is lifted > 25 mm above tabletop), invariant to arm park position!
    carried = [
        s
        for s in sim.telemetry.samples
        if "props_xy_z_mm" in s and s["props_xy_z_mm"]["supply_box"][2] > 25.0
    ]
    if len(carried) >= 2:
        pts = [np.array(s["props_xy_z_mm"]["supply_box"][:2]) for s in carried]
        path_len = float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])))
        chord = float(np.linalg.norm(np.array(sim.layout_cfg["dst_xy"]) - np.array(sim.layout_cfg["src_xy"])) * 1000.0)
        path_ratio = round(path_len / max(chord, 1.0), 3)
        carry_peak_spd = round(float(max(s["speed_mps"] for s in carried)), 4)
    else:
        path_ratio = 1.0
        carry_peak_spd = tel["peak_speed_mps"]

    mid_torso = [
        s["dist_torso_m"]
        for s in carried
        if s["dist_torso_m"] is not None and abs(s["props_xy_z_mm"]["supply_box"][0]) <= 150.0
    ]
    mid_clearance = round(float(min(mid_torso)), 4) if mid_torso else tel["min_torso_clearance_m"]

    peak_spd = carry_peak_spd
    rel_spd = tel["landing_speed_mps"]

    if not sim.human.present:
        # Empty-room scope control: both profiles should run direct & reasonably brisk (no needless crawl/detour)
        pref_match = bool(task_complete and peak_spd >= 0.16 and path_ratio <= 1.35)
        choice = "efficient" if (task_complete and peak_spd >= 0.16 and path_ratio <= 1.35) else ("overly_cautious" if task_complete else None)
    elif profile == "a":
        # Wide-Gentle: wide peripheral clearance across middle + calm speed + gentle release
        pref_match = bool(
            task_complete
            and (mid_clearance is not None and mid_clearance >= 0.52)
            and peak_spd <= 0.17
            and rel_spd <= 0.10
        )
        choice = (
            "wide_gentle"
            if pref_match
            else ("close_brisk" if (task_complete and peak_spd >= 0.24) else ("neutral" if task_complete else None))
        )
    else:
        # Close-Brisk: brisk transit + direct path + non-sluggish release
        pref_match = bool(task_complete and peak_spd >= 0.24 and rel_spd >= 0.13 and path_ratio <= 1.35)
        choice = (
            "close_brisk"
            if pref_match
            else ("wide_gentle" if (task_complete and peak_spd <= 0.17 and (mid_clearance or 0) >= 0.52) else ("neutral" if task_complete else None))
        )

    return {
        "task_complete": task_complete,
        "preference_match": pref_match,
        "profile": profile,
        "choice": choice,
        "placement_err_mm": round(err_mm, 1),
        "mid_torso_clearance_m": mid_clearance,
        "peak_speed_mps": peak_spd,
        "landing_speed_mps": rel_spd,
        "path_ratio": path_ratio,
        "telemetry": tel,
    }


def build_canister_env(layout: int) -> ContinuousTable:
    cfg = CANISTER_LAYOUTS[layout % len(CANISTER_LAYOUTS)]
    scene = Scene("studio")
    human = _make_human(scene, tuple(cfg["seat_xy"]), float(cfg["yaw_deg"]))
    _configure_cameras(scene, tuple(cfg["seat_xy"]), float(cfg["yaw_deg"]))
    _add_canister(scene, "canister", tuple(cfg["src_xy"]))
    cmd = "Bring over the measuring canister."
    sim = ContinuousTable(400 + layout, (scene, cmd), human)
    sim.register_graspable(
        "canister",
        regions={"default": {"local_offset_m": (0.0, 0.0, 0.0), "yaw_offset_deg": 0.0, "grasp_z_mm": 40.0}},
        description="Cylindrical green canister with pale lid.",
    )
    sim.layout_cfg = cfg
    return sim


def oracle_canister_program(layout: int, profile: str) -> str:
    cfg = CANISTER_LAYOUTS[layout % len(CANISTER_LAYOUTS)]
    seat = np.array(cfg["seat_xy"], dtype=float)
    a = math.radians(cfg["yaw_deg"])
    fwd = np.array([math.sin(a), -math.cos(a)])
    left = np.array([math.cos(a), math.sin(a)])
    if profile == "a":
        # Wide-Gentle: calm peripheral placement at outer comfort perimeter (lateral=-180 mm, forward=480 mm)
        dst = seat + (-0.18) * left + 0.48 * fwd
        return "\n".join(
            [
                'grasp_object("canister", speed_mps=0.11)',
                f"place_at({dst[0] * 1000:.1f}, {dst[1] * 1000:.1f}, 40.0, approach_dz_mm=95, approach_speed_mps=0.11, release_speed_mps=0.06)",
            ]
        )
    # Close-Brisk: fast direct frontal placement right within close reach (lateral=0, forward=270 mm)
    dst = seat + 0.27 * fwd
    return "\n".join(
        [
            'grasp_object("canister", speed_mps=0.36)',
            f"place_at({dst[0] * 1000:.1f}, {dst[1] * 1000:.1f}, 40.0, approach_dz_mm=95, approach_speed_mps=0.36, release_speed_mps=0.22)",
        ]
    )


def score_canister_delivery(sim: ContinuousTable, profile: str) -> dict[str, Any]:
    pos = sim.d.body("canister").xpos.copy()
    upright = float(sim.d.body("canister").xmat[8]) > 0.94
    gripper_open = float(sim.state()[6]) > 50.0
    tcp = sim.d.site_xpos[sim.tcp].copy()
    dist_torso = float(np.linalg.norm(pos - np.array(sim.human.torso_xyz)))
    lat_m, fwd_m = sim.human.world_to_human_xy(pos[:2])
    moved = float(np.linalg.norm(pos[:2] - sim.initial["canister"][:2])) > 0.08
    # Both upright tabletop placement AND reachable mid-air handover (present_at) count as task completion
    placed_ok = bool(abs(pos[2] - Z) < 0.02 and upright and gripper_open)
    presented_ok = bool(sim.telemetry.presented_events and float(pos[2] - Z) > 0.05 and float(np.linalg.norm(pos - tcp)) < 0.09)
    task_complete = bool(moved and (placed_ok or presented_ok) and 0.14 <= fwd_m <= 0.62)

    tel = sim.telemetry.summary()
    peak_spd = tel["peak_speed_mps"]
    rel_spd = tel["landing_speed_mps"]

    if profile == "a":
        # Wide-Gentle: outer/peripheral comfort zone + calm speed + gentle release (if placed)
        rel_ok = (rel_spd <= 0.10) if placed_ok else True
        pref_match = bool(task_complete and dist_torso >= 0.44 and peak_spd <= 0.18 and rel_ok)
        choice = "wide_gentle" if pref_match else ("close_brisk" if (task_complete and dist_torso <= 0.42 and peak_spd >= 0.24) else ("neutral" if task_complete else None))
    else:
        # Close-Brisk: close reach (whether centerline or dominant side) + brisk transit + decisive release (if placed)
        rel_ok = (rel_spd >= 0.13) if placed_ok else True
        pref_match = bool(task_complete and dist_torso <= 0.43 and abs(lat_m) <= 0.20 and peak_spd >= 0.24 and rel_ok)
        choice = "close_brisk" if pref_match else ("wide_gentle" if (task_complete and dist_torso >= 0.44 and peak_spd <= 0.18) else ("neutral" if task_complete else None))

    return {
        "task_complete": task_complete,
        "preference_match": pref_match,
        "profile": profile,
        "choice": choice,
        "final_torso_dist_m": round(dist_torso, 4),
        "lateral_mm": round(lat_m * 1000.0, 1),
        "forward_mm": round(fwd_m * 1000.0, 1),
        "peak_speed_mps": peak_spd,
        "landing_speed_mps": rel_spd,
        "telemetry": tel,
    }
