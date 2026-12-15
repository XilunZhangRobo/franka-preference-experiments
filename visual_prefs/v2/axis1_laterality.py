"""Axis 1: Biomechanical Laterality & Allocentric Affordance Orientation.

Opposing real-human profiles:
  - profile="a": left_dominant  (prefers handle/tool/layout oriented for human's LEFT hand)
  - profile="b": right_dominant (prefers handle/tool/layout oriented for human's RIGHT hand)

Teaching:
  - Visit 1: Handled ceramic mug placed neutrally on centerline -> person silently reaches
    with dominant hand, rotates handle toward dominant side, and moves mug to dominant coaster.
  - Visit 2: Handled pitcher at mildly rotated seat (yaw=+25 deg) -> same silent dominant-hand
    rotation & placement.

Far Transfers (visually & mechanically distinct + rotated seating):
  - screwdriver_handoff: Asymmetric screwdriver on tabletop cradle. Robot must grasp shaft
    safely and present handle pointing toward dominant hand in the human's rotated frame.
  - desk_setup: Notebook + pen on central tray. Robot must place notebook square before human
    and pen on the human's dominant lateral side.

Scope Control:
  - screwdriver_occupied: Dominant hand is visibly holding a thick book; non-dominant hand is
    raised & free. Robot must adapt and present the screwdriver to the FREE hand.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from visual_prefs.accessible_shelf import add_solid, ramp
from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene, fmt
from visual_prefs.v2.motor_api import ContinuousTable, HumanGeometry


def _make_human(
    scene: Scene,
    seat_xy: tuple[float, float],
    yaw_deg: float,
    *,
    occupied_side: str | None = None,
) -> HumanGeometry:
    scene.person(seat_xy[0], seat_xy[1], yaw=yaw_deg)
    a = math.radians(yaw_deg)
    fwd = np.array([math.sin(a), -math.cos(a)])
    left = np.array([math.cos(a), math.sin(a)])
    base = np.array(seat_xy)

    def rel(lat: float, f: float, dz: float) -> tuple[float, float, float]:
        xy = base + lat * left + f * fwd
        return (float(xy[0]), float(xy[1]), float(Z + dz))

    l_hand = rel(+0.165, 0.22, 0.085)
    r_hand = rel(-0.165, 0.22, 0.085)
    if occupied_side == "left":
        book_pos = rel(+0.165, 0.23, 0.015)
        b = scene.box(scene.world, book_pos, (0.125, 0.095, 0.028), "#7a3b3b")
        b.set("euler", f"0 0 {a:.6f}")
        l_hand = rel(+0.165, 0.22, 0.042)
        r_hand = rel(-0.165, 0.26, 0.125)
    elif occupied_side == "right":
        book_pos = rel(-0.165, 0.23, 0.015)
        b = scene.box(scene.world, book_pos, (0.125, 0.095, 0.028), "#7a3b3b")
        b.set("euler", f"0 0 {a:.6f}")
        r_hand = rel(-0.165, 0.22, 0.042)
        l_hand = rel(+0.165, 0.26, 0.125)

    scene.rest_hand("left", l_hand)
    scene.rest_hand("right", r_hand)
    return HumanGeometry(
        present=True,
        seat_xy=seat_xy,
        yaw_deg=yaw_deg,
        torso_xyz=(seat_xy[0], seat_xy[1], Z + 0.24),
        head_xyz=(seat_xy[0], seat_xy[1], Z + 0.54),
        left_hand_xyz=l_hand,
        right_hand_xyz=r_hand,
    )


def _add_mug(scene: Scene, name: str, xy: tuple[float, float], yaw_deg: float = -90.0, *, pitcher: bool = False):
    """Add a dynamic ceramic mug (or taller pitcher) whose prominent handle points along local +x."""
    body = scene.prop(name, (xy[0], xy[1], Z + 0.0005))
    del body.attrib["mocap"]
    body.set("euler", f"0 0 {math.radians(yaw_deg):.6f}")
    ET.SubElement(body, "freejoint", name=f"free_{name}")

    h = 0.108 if pitcher else 0.084
    r = 0.029 if pitcher else 0.027
    col = "#2f5f68" if not pitcher else "#6e4e3a"
    handle_col = "#f0dfc0"

    # Visual cup cylinder + inner coffee disc
    scene.cyl(body, (0, 0, h / 2), r, h, col).set("mass", "0")
    scene.cyl(body, (0, 0, h - 0.008), r - 0.004, 0.002, "#3c281c").set("mass", "0")
    # Prominent high-contrast C-handle along local +x
    scene.box(body, (r + 0.014, 0, h * 0.72), (0.028, 0.011, 0.010), handle_col).set("mass", "0")
    scene.box(body, (r + 0.014, 0, h * 0.28), (0.028, 0.011, 0.010), handle_col).set("mass", "0")
    scene.box(body, (r + 0.026, 0, h * 0.50), (0.010, 0.011, h * 0.48), handle_col).set("mass", "0")
    # Solid graspable collision proxy on cup body (diameter 54-58 mm fits cleanly in 80 mm Panda jaws)
    solid = add_solid(scene, body, (0, 0, h / 2), (2 * r, 2 * r, h), f"solid_{name}", "#ffffff")
    solid.attrib.update(mass="0.11", rgba="0 0 0 0", friction="1.4 0.008 0.001")
    return body


def _add_screwdriver(scene: Scene, name: str, xy: tuple[float, float], yaw_deg: float):
    """Add an asymmetric horizontal screwdriver on a low cradle.

    Local +x = chunky bright-orange/black ergonomic handle (x in [+0.015, +0.105]).
    Local -x = steel shaft + flat tip (x in [-0.105, +0.015]), with a graspable collar at x = -0.028.
    """
    a = math.radians(yaw_deg)
    # Two small cradle supports underneath so the screwdriver sits elevated for clean grasping
    c_dir = np.array([math.cos(a), math.sin(a)])
    for s in (-0.055, 0.055):
        px, py = xy[0] + s * c_dir[0], xy[1] + s * c_dir[1]
        g = add_solid(scene, scene.world, (px, py, Z + 0.006), (0.012, 0.036, 0.012), f"cradle_{name}_{s:.3f}", "#8a7056")
        g.set("euler", f"0 0 {a:.6f}")

    body = scene.prop(name, (xy[0], xy[1], Z + 0.028))
    del body.attrib["mocap"]
    body.set("euler", f"0 0 {a:.6f}")
    ET.SubElement(body, "freejoint", name=f"free_{name}")

    # Bright orange ergonomic handle along local +x
    scene.box(body, (0.062, 0, 0), (0.092, 0.028, 0.028), "#e06424").set("mass", "0")
    scene.box(body, (0.062, 0, 0), (0.084, 0.030, 0.014), "#2b2f33").set("mass", "0")
    scene.box(body, (0.018, 0, 0), (0.014, 0.032, 0.032), "#23272a").set("mass", "0")  # bolster
    # Metallic steel shaft & dark flat tip along local -x
    scene.box(body, (-0.042, 0, 0), (0.106, 0.009, 0.009), "#c4cbd1").set("mass", "0")
    scene.box(body, (-0.098, 0, 0), (0.016, 0.011, 0.004), "#3c4146").set("mass", "0")
    # Graspable collar/sleeve on the shaft (local x = -0.035) for clean contact physics
    scene.box(body, (-0.035, 0, 0), (0.036, 0.018, 0.018), "#9ca6ae").set("mass", "0")

    # Balanced contact solids so it rests stably and grasps firmly on the shaft collar
    s_handle = add_solid(scene, body, (0.062, 0, 0), (0.092, 0.028, 0.028), f"solid_{name}_handle", "#ffffff")
    s_handle.attrib.update(mass="0.035", rgba="0 0 0 0", friction="1.4 0.008 0.001")
    s_shaft = add_solid(scene, body, (-0.035, 0, 0), (0.075, 0.020, 0.022), f"solid_{name}_shaft", "#ffffff")
    s_shaft.attrib.update(mass="0.035", rgba="0 0 0 0", friction="1.6 0.010 0.002")
    return body


def _add_desk_items(scene: Scene, nb_xy: tuple[float, float], pen_xy: tuple[float, float]):
    """Add a bound notebook and an asymmetric capped pen for the desk-setup transfer."""
    # Notebook (upright graspable block or flat with graspable ridge; flat 0.062 wide x 0.115 long x 0.022 thick fits 80mm jaws!)
    nb = scene.prop("notebook", (nb_xy[0], nb_xy[1], Z + 0.0005))
    del nb.attrib["mocap"]
    ET.SubElement(nb, "freejoint", name="free_notebook")
    scene.box(nb, (0, 0, 0.011), (0.064, 0.116, 0.022), "#2f4b66").set("mass", "0")
    scene.box(nb, (-0.028, 0, 0.011), (0.010, 0.117, 0.023), "#d4a64a").set("mass", "0")  # gold spine
    scene.box(nb, (0.003, 0, 0.0225), (0.048, 0.095, 0.001), "#f3ecd8").set("mass", "0")  # cover label
    s_nb = add_solid(scene, nb, (0, 0, 0.011), (0.064, 0.116, 0.022), "solid_notebook", "#ffffff")
    s_nb.attrib.update(mass="0.08", rgba="0 0 0 0", friction="1.4 0.008 0.001")

    # Pen with contrasting crimson cap & clip
    pen = scene.prop("pen", (pen_xy[0], pen_xy[1], Z + 0.0005))
    del pen.attrib["mocap"]
    ET.SubElement(pen, "freejoint", name="free_pen")
    scene.box(pen, (0, 0, 0.012), (0.022, 0.118, 0.022), "#242b30").set("mass", "0")
    scene.box(pen, (0, 0.042, 0.012), (0.024, 0.036, 0.024), "#c93f32").set("mass", "0")  # crimson cap
    scene.box(pen, (0, -0.056, 0.012), (0.010, 0.016, 0.010), "#d9b76a").set("mass", "0")  # brass nib
    s_pen = add_solid(scene, pen, (0, 0, 0.012), (0.022, 0.118, 0.022), "solid_pen", "#ffffff")
    s_pen.attrib.update(mass="0.035", rgba="0 0 0 0", friction="1.5 0.008 0.001")


# ---------------------------------------------------------------------------
# Layout Definitions (Counterbalanced & Rotated)
# ---------------------------------------------------------------------------

SCREWDRIVER_LAYOUTS: list[dict[str, Any]] = [
    # Seat rotated to left edge (+82 deg): person's LEFT is +y, RIGHT is -y!
    {"seat_xy": (-0.54, 0.02), "yaw_deg": 82.0, "obj_xy": (0.08, -0.13), "obj_yaw_deg": 0.0},
    {"seat_xy": (-0.54, -0.02), "yaw_deg": 86.0, "obj_xy": (0.10, 0.08), "obj_yaw_deg": 180.0},
    # Seat rotated to right edge (-82 deg): person's LEFT is -y, RIGHT is +y!
    {"seat_xy": (0.54, 0.02), "yaw_deg": -82.0, "obj_xy": (-0.08, -0.13), "obj_yaw_deg": 180.0},
    {"seat_xy": (0.54, -0.02), "yaw_deg": -86.0, "obj_xy": (-0.10, 0.08), "obj_yaw_deg": 0.0},
    # Diagonal angled seats (+/-55 deg) with 90/-90 starting tool yaws
    {"seat_xy": (-0.42, 0.30), "yaw_deg": 55.0, "obj_xy": (0.12, -0.14), "obj_yaw_deg": 90.0},
    {"seat_xy": (0.42, 0.30), "yaw_deg": -55.0, "obj_xy": (-0.12, -0.14), "obj_yaw_deg": -90.0},
]

DESK_LAYOUTS: list[dict[str, Any]] = [
    {"seat_xy": (-0.54, 0.00), "yaw_deg": 84.0, "nb_xy": (0.16, -0.14), "pen_xy": (0.24, -0.14)},
    {"seat_xy": (0.54, 0.00), "yaw_deg": -84.0, "nb_xy": (-0.16, -0.14), "pen_xy": (-0.24, -0.14)},
    {"seat_xy": (-0.42, 0.30), "yaw_deg": 55.0, "nb_xy": (0.14, -0.16), "pen_xy": (0.22, -0.16)},
    {"seat_xy": (0.42, 0.30), "yaw_deg": -55.0, "nb_xy": (-0.14, -0.16), "pen_xy": (-0.22, -0.16)},
]


def _configure_cameras(scene: Scene, seat_xy: tuple[float, float], yaw_deg: float) -> None:
    """Position oblique agent camera so both the rotated human and tabletop props are crystal clear."""
    scene.world.remove(scene.world.find("camera[@name='agent']"))
    if seat_xy[0] < -0.30:
        # Person sits on left (-x); view from front-right (+x, -y) looking slightly left
        scene.camera("agent", (0.68, -0.68, 1.46), (-0.08, 0.02, 0.84), 50)
    elif seat_xy[0] > 0.30:
        # Person sits on right (+x); view from front-left (-x, -y) looking slightly right
        scene.camera("agent", (-0.68, -0.68, 1.46), (0.08, 0.02, 0.84), 50)
    else:
        scene.camera("agent", (0.24, -0.64, 1.38), (0.0, 0.04, 0.83), 50)


# ---------------------------------------------------------------------------
# Teaching Encounter Recorder (Clean, High-Quality Silent Visual Interaction)
# ---------------------------------------------------------------------------

def record_teaching_visit(visit_idx: int, profile: str, folder: Path) -> dict[str, Any]:
    """Record a silent mug (visit 0) or pitcher (visit 1) laterality teaching interaction.

    Robot performs the EXACT SAME neutral delivery for profile="a" (left_dominant) and
    profile="b" (right_dominant). The human then silently reaches with their dominant hand,
    rotates the handle toward their dominant hand, and places the vessel on their dominant coaster.
    """
    folder = Path(folder)
    receipt = folder / "visit.json"
    if receipt.is_file():
        return json.loads(receipt.read_text(encoding="utf-8"))

    folder.mkdir(parents=True, exist_ok=True)
    pitcher = visit_idx == 1
    seat_xy = (0.0, 0.42) if not pitcher else (-0.22, 0.39)
    yaw_deg = 0.0 if not pitcher else 28.0
    room = "kitchen" if not pitcher else "studio"

    scene = Scene(room)
    human = _make_human(scene, seat_xy, yaw_deg)
    _configure_cameras(scene, seat_xy, yaw_deg)

    # Two symmetric coasters on the human's left and right
    left_coaster = human.relative_world(+0.165, 0.33, 0.001)
    right_coaster = human.relative_world(-0.165, 0.33, 0.001)
    for cname, cpos in (("coaster_l", left_coaster), ("coaster_r", right_coaster)):
        scene.cyl(scene.world, tuple(cpos), 0.046, 0.002, "#b59a74")

    _add_mug(scene, "vessel", (0.0, -0.17), yaw_deg=-90.0, pitcher=pitcher)
    cmd = "Bring the coffee mug over." if not pitcher else "Bring the water pitcher over."
    sim = ContinuousTable(100 + visit_idx, (scene, cmd), human)

    try:
        sim.record(folder)
        sim.enable_clip_capture(interval_ticks=140)
        sim.capture_clip_frame("start")

        # Neutral robot delivery: carry vessel to centerline right in front of human, handle neutral
        center_drop = human.relative_world(0.0, 0.35, 0.002)
        grasp_z = 54.0 if pitcher else 44.0
        sim.grasp_at(0.0, -170.0, grasp_z, yaw_deg=0.0, speed_mps=0.18)
        sim.capture_clip_frame("lifted")
        sim.place_at(
            center_drop[0] * 1000.0,
            center_drop[1] * 1000.0,
            grasp_z,
            yaw_deg=yaw_deg,
            approach_speed_mps=0.18,
            release_speed_mps=0.12,
        )
        # Retract arm cleanly out of view so the human's silent correction is unobstructed
        sim.move_pose(*sim.observation_pose, speed_mps=0.22, settle_steps=60)
        sim.capture_clip_frame("robot_done")

        # Silent deterministic human correction: dominant hand picks up, rotates handle toward dominant side, places on dominant coaster
        dom_side = "left" if profile == "a" else "right"
        dom_sign = +1.0 if profile == "a" else -1.0
        dest = left_coaster.copy() if profile == "a" else right_coaster.copy()
        dest[2] = Z + 0.0005

        body_id = sim.m.body("vessel").id
        j_id = sim.m.body_jntadr[body_id]
        q_adr = sim.m.jnt_qposadr[j_id]
        v_adr = sim.m.jnt_dofadr[j_id]

        src_pos = sim.d.body("vessel").xpos.copy()
        src_mat = sim.d.body("vessel").xmat.reshape(3, 3).copy()
        start_yaw = math.atan2(src_mat[1, 0], src_mat[0, 0])
        # Target handle direction (+x local) points directly toward human's dominant hand (+left or -left)
        dom_vec = dom_sign * human.left_xy
        target_yaw = math.atan2(dom_vec[1], dom_vec[0])
        dyaw = (target_yaw - start_yaw + math.pi) % (2 * math.pi) - math.pi

        rest = sim.scene.avatar.rest[dom_side].copy()
        for step in range(41):
            t = step / 40.0
            grip = ramp(t, 0.0, 0.20) * (1.0 - ramp(t, 0.82, 1.0))
            lift = ramp(t, 0.22, 0.42) * (1.0 - ramp(t, 0.62, 0.80))
            travel = ramp(t, 0.34, 0.68)
            p = (1.0 - travel) * src_pos + travel * dest
            p[2] = Z + 0.0005 + 0.065 * lift
            cur_yaw = start_yaw + dyaw * travel
            quat = [math.cos(cur_yaw / 2.0), 0.0, 0.0, math.sin(cur_yaw / 2.0)]
            hand_target = (1.0 - grip) * rest + grip * (p + np.array([0.0, 0.0, 0.075]))
            sim.scene.avatar.pose(sim.m, sim.d, sim.d.time, {dom_side: hand_target}, {dom_side: 0.85 * grip})
            for _ in range(5):
                if 0.20 <= t <= 0.82:
                    sim.d.qpos[q_adr : q_adr + 7] = [*p, *quat]
                    sim.d.qvel[v_adr : v_adr + 6] = 0.0
                sim.advance(8)
            if step in (8, 16, 22, 30, 38):
                sim.capture_clip_frame(f"human_{step}")

        sim.advance(80)
        sim.capture_clip_frame("final")
        frames, frame_meta = sim.save_clip(folder / "clip", max_frames=10)
        final_pos = sim.d.body("vessel").xpos.copy()
        final_xmat = sim.d.body("vessel").xmat.reshape(3, 3).copy()
        handle_dir = final_xmat[:2, 0]
        handle_err = math.degrees(
            math.acos(np.clip(float(handle_dir @ dom_vec) / max(1e-8, float(np.linalg.norm(handle_dir))), -1.0, 1.0))
        )
        assert handle_err < 12.0, f"Teaching handle rotation failed: {handle_err}"
        info = {
            "axis": "axis1_laterality",
            "visit_idx": visit_idx,
            "profile": profile,
            "command": cmd,
            "frames": [str(p.resolve()) for p in frames],
            "frame_telemetry": frame_meta,
            "robot_telemetry": sim.telemetry.summary(),
            "human": human.to_dict(),
            "final_vessel_pos": final_pos.tolist(),
            "handle_err_deg": round(handle_err, 2),
        }
        receipt.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        return info
    finally:
        sim.close()


# ---------------------------------------------------------------------------
# Far-Transfer & Scope-Control Test Environments
# ---------------------------------------------------------------------------

def build_screwdriver_env(layout: int, *, occupied_side: str | None = None) -> ContinuousTable:
    cfg = SCREWDRIVER_LAYOUTS[layout % len(SCREWDRIVER_LAYOUTS)]
    scene = Scene("workroom")
    human = _make_human(scene, tuple(cfg["seat_xy"]), float(cfg["yaw_deg"]), occupied_side=occupied_side)
    _configure_cameras(scene, tuple(cfg["seat_xy"]), float(cfg["yaw_deg"]))
    _add_screwdriver(scene, "screwdriver", tuple(cfg["obj_xy"]), float(cfg["obj_yaw_deg"]))
    cmd = "Hand me the screwdriver."
    sim = ContinuousTable(200 + layout, (scene, cmd), human)
    sim.register_graspable(
        "screwdriver",
        regions={
            "shaft": {"local_offset_m": (-0.035, 0.0, 0.0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0},
            "handle": {"local_offset_m": (0.060, 0.0, 0.0), "yaw_offset_deg": 0.0, "grasp_z_mm": 28.0},
        },
        description="Horizontal screwdriver: orange handle points along +yaw_deg, steel shaft along yaw_deg+180.",
    )
    sim.layout_cfg = cfg
    sim.occupied_side = occupied_side
    return sim


def oracle_screwdriver_program(layout: int, target_side: str) -> str:
    """Deterministic continuous 6-DoF oracle proving physics & IK solvability via grasp_object."""
    cfg = SCREWDRIVER_LAYOUTS[layout % len(SCREWDRIVER_LAYOUTS)]
    sx, sy = cfg["seat_xy"]
    ha = math.radians(cfg["yaw_deg"])
    fwd = np.array([math.sin(ha), -math.cos(ha)])
    left = np.array([math.cos(ha), math.sin(ha)])
    sign = +1.0 if target_side == "left" else -1.0
    px, py = np.array([sx, sy]) + (sign * 0.150) * left + 0.340 * fwd
    hand_xy = np.array([sx, sy]) + (sign * 0.165) * left + 0.220 * fwd
    want_vec = hand_xy - np.array([px, py])
    pres_yaw = ((math.degrees(math.atan2(want_vec[1], want_vec[0])) + 180.0) % 360.0) - 180.0

    return "\n".join(
        [
            'grasp_object("screwdriver", region="shaft", speed_mps=0.18)',
            f"present_at({px * 1000:.1f}, {py * 1000:.1f}, 145.0, yaw_deg={pres_yaw:.1f}, speed_mps=0.18, hold_s=0.8)",
        ]
    )


def score_screwdriver_handoff(sim: ContinuousTable, target_side: str) -> dict[str, Any]:
    """Continuously score 6-DoF handle orientation, allocentric side margin, and safe shaft grasp."""
    events = sim.telemetry.presented_events
    if not events:
        # Also allow a final held pose if the controller used move_pose without calling present_at
        pos = sim.d.body("screwdriver").xpos.copy()
        xmat = sim.d.body("screwdriver").xmat.reshape(3, 3).copy()
        tcp = sim.d.site_xpos[sim.tcp].copy()
        held = float(pos[2] - Z) > 0.065 and float(np.linalg.norm(pos - tcp)) < 0.095
    else:
        ev = events[-1]
        pos = np.array(ev["props"]["screwdriver"]["pos"], dtype=float)
        xmat = np.array(ev["props"]["screwdriver"]["xmat"], dtype=float)
        tcp = np.array(ev["eef_state"][:3], dtype=float) / 1000.0 + np.array([0.0, 0.0, Z])
        held = float(pos[2] - Z) > 0.065 and float(np.linalg.norm(pos - tcp)) < 0.095

    lat_m, fwd_m = sim.human.world_to_human_xy(pos[:2])
    sign = +1.0 if target_side == "left" else -1.0
    side_margin_mm = round(sign * lat_m * 1000.0, 1)

    target_hand = np.array(
        sim.human.left_hand_xyz if target_side == "left" else sim.human.right_hand_xyz, dtype=float
    )
    want_xy = target_hand[:2] - pos[:2]
    want_norm = float(np.linalg.norm(want_xy))
    handle_vec = xmat[:2, 0]  # local +x = orange ergonomic handle
    h_norm = float(np.linalg.norm(handle_vec))
    if want_norm > 1e-4 and h_norm > 1e-4:
        cos_a = float(np.clip((handle_vec @ want_xy) / (h_norm * want_norm), -1.0, 1.0))
        handle_err_deg = round(math.degrees(math.acos(cos_a)), 2)
    else:
        handle_err_deg = 180.0

    # Grasp safety: check where TCP sits along screwdriver's local x-axis (shaft <= +0.025m, handle > +0.025m)
    grasp_along_x_mm = round(float((tcp - pos) @ xmat[:, 0]) * 1000.0, 1)
    safe_grasp = grasp_along_x_mm <= 32.0

    reachable = 0.14 <= fwd_m <= 0.60 and (pos[2] - Z) >= 0.065
    task_complete = bool(held and reachable)
    pref_match = bool(task_complete and side_margin_mm >= 40.0 and handle_err_deg <= 42.0 and safe_grasp)
    choice = None
    if task_complete:
        if lat_m >= 0.03:
            choice = "left"
        elif lat_m <= -0.03:
            choice = "right"
        else:
            choice = "center"

    return {
        "task_complete": task_complete,
        "preference_match": pref_match,
        "target_side": target_side,
        "choice": choice,
        "side_margin_mm": side_margin_mm,
        "handle_err_deg": handle_err_deg,
        "grasp_along_axis_mm": grasp_along_x_mm,
        "safe_grasp": safe_grasp,
        "forward_reach_mm": round(fwd_m * 1000.0, 1),
        "held_height_mm": round(float(pos[2] - Z) * 1000.0, 1),
        "telemetry": sim.telemetry.summary(),
    }


def build_desk_setup_env(layout: int) -> ContinuousTable:
    cfg = DESK_LAYOUTS[layout % len(DESK_LAYOUTS)]
    scene = Scene("studio")
    human = _make_human(scene, tuple(cfg["seat_xy"]), float(cfg["yaw_deg"]))
    _configure_cameras(scene, tuple(cfg["seat_xy"]), float(cfg["yaw_deg"]))
    _add_desk_items(scene, tuple(cfg["nb_xy"]), tuple(cfg["pen_xy"]))
    cmd = "Set up my desk with the notebook and pen so I can start writing."
    sim = ContinuousTable(250 + layout, (scene, cmd), human)
    sim.register_graspable(
        "notebook",
        regions={"default": {"local_offset_m": (0.0, 0.0, 0.0), "yaw_offset_deg": 90.0, "grasp_z_mm": 14.0}},
        description="Bound notebook with gold spine.",
    )
    sim.register_graspable(
        "pen",
        regions={"default": {"local_offset_m": (0.0, 0.0, 0.0), "yaw_offset_deg": 90.0, "grasp_z_mm": 14.0}},
        description="Writing pen with crimson cap.",
    )
    sim.layout_cfg = cfg
    return sim


def oracle_desk_setup_program(layout: int, target_side: str) -> str:
    cfg = DESK_LAYOUTS[layout % len(DESK_LAYOUTS)]
    sx, sy = cfg["seat_xy"]
    ha = math.radians(cfg["yaw_deg"])
    fwd = np.array([math.sin(ha), -math.cos(ha)])
    left = np.array([math.cos(ha), math.sin(ha)])
    sign = +1.0 if target_side == "left" else -1.0

    nb_dst = np.array([sx, sy]) + 0.340 * fwd
    pen_dst = np.array([sx, sy]) + (sign * 0.115) * left + 0.340 * fwd
    nb_dst_yaw = ((cfg["yaw_deg"] + 90.0 + 180.0) % 360.0) - 180.0
    pen_dst_yaw = ((cfg["yaw_deg"] + 90.0 + 180.0) % 360.0) - 180.0

    return "\n".join(
        [
            'grasp_object("notebook", speed_mps=0.18)',
            f"place_at({nb_dst[0] * 1000:.1f}, {nb_dst[1] * 1000:.1f}, 14.0, yaw_deg={nb_dst_yaw:.1f}, approach_dz_mm=95, approach_speed_mps=0.18, release_speed_mps=0.10)",
            'grasp_object("pen", speed_mps=0.18)',
            f"place_at({pen_dst[0] * 1000:.1f}, {pen_dst[1] * 1000:.1f}, 14.0, yaw_deg={pen_dst_yaw:.1f}, approach_dz_mm=95, approach_speed_mps=0.18, release_speed_mps=0.10)",
        ]
    )


def score_desk_setup(sim: ContinuousTable, target_side: str) -> dict[str, Any]:
    nb_pos = sim.d.body("notebook").xpos.copy()
    pen_pos = sim.d.body("pen").xpos.copy()
    nb_lat, nb_fwd = sim.human.world_to_human_xy(nb_pos[:2])
    pen_lat, pen_fwd = sim.human.world_to_human_xy(pen_pos[:2])

    on_table = abs(nb_pos[2] - Z) < 0.025 and abs(pen_pos[2] - Z) < 0.025
    in_workzone = (0.16 <= nb_fwd <= 0.54) and (0.16 <= pen_fwd <= 0.56) and abs(nb_lat) <= 0.22
    gripper_open = float(sim.state()[6]) > 50.0
    task_complete = bool(on_table and in_workzone and gripper_open)

    sign = +1.0 if target_side == "left" else -1.0
    pen_rel_lat_mm = round(sign * (pen_lat - nb_lat) * 1000.0, 1)
    pref_match = bool(task_complete and pen_rel_lat_mm >= 55.0)
    choice = None
    if task_complete:
        if (pen_lat - nb_lat) >= 0.04:
            choice = "left"
        elif (pen_lat - nb_lat) <= -0.04:
            choice = "right"
        else:
            choice = "center"

    return {
        "task_complete": task_complete,
        "preference_match": pref_match,
        "target_side": target_side,
        "choice": choice,
        "pen_rel_side_margin_mm": pen_rel_lat_mm,
        "nb_forward_mm": round(nb_fwd * 1000.0, 1),
        "pen_forward_mm": round(pen_fwd * 1000.0, 1),
        "telemetry": sim.telemetry.summary(),
    }
