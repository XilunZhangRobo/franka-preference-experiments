"""Silent participant response on the accessible household ordering fixtures."""

from pathlib import Path

import mujoco
import numpy as np

from tools.accessible_shelf_study import book_exchanges, snap
from visual_prefs.accessible_fabric_correction import hand_vertices
from visual_prefs.accessible_shelf import SHELF_TOP, SHELF_Y, TABLE
from visual_prefs.interaction_study import save


def _skin_gap(vertices, center, rotation, geom):
    """Distance from the nearest animated hand vertex to the graspable solid."""
    local = (vertices - center) @ rotation
    if geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        radial = np.linalg.norm(local[:, :2], axis=1) - geom.size[0]
        axial = abs(local[:, 2]) - geom.size[1]
        excess = np.column_stack((radial, axial))
    elif geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX:
        excess = abs(local) - geom.size
    else:
        raise ValueError("Participant grip requires a graspable box or cylinder")
    return float(np.linalg.norm(np.maximum(excess, 0), axis=1).min())


def _carry(sim, folder, images, name, destination, *, inspect=False):
    avatar = sim.scene.avatar
    body = sim.m.body(name)
    geom = sim.m.geom("solid_" + name)
    origin = sim.d.body(name).xpos.copy()
    rotation = sim.d.geom(geom.id).xmat.reshape(3, 3).copy()
    center_offset = sim.d.geom(geom.id).xpos.copy() - origin
    box = geom.type[0] == mujoco.mjtGeom.mjGEOM_BOX
    half_height = geom.size[2] if box else geom.size[1]
    half_depth = geom.size[1] if box else geom.size[0]
    grasp_offset = center_offset + rotation @ [0, half_depth * 0.5, half_height * 0.7]
    joint = sim.m.jnt_qposadr[body.jntadr[0]]
    dof = sim.m.jnt_dofadr[body.jntadr[0]]
    quat = sim.d.qpos[joint + 3 : joint + 7].copy()
    start_time = float(sim.d.time)
    reach = np.array([0, 0.035 if inspect else 0, 0.128])
    pose = avatar.pose
    grip = 0.76
    rest = avatar.rest

    # The seated record listener faces the row diagonally. Evaluate the actual
    # animated hands at both ends and over the arc, where one arm may be short.
    def reach_score(side):
        gaps = []
        for point in (origin, origin + reach, destination + reach, destination):
            pose(sim.m, sim.d, start_time, {side: point + grasp_offset}, {side: grip})
            gaps.append(
                _skin_gap(hand_vertices(avatar, side), point + center_offset, rotation, geom)
            )
        effort = np.linalg.norm(rest[side] - origin - grasp_offset) + np.linalg.norm(
            rest[side] - destination - grasp_offset
        )
        return max(gaps), float(effort)

    side = min(rest, key=reach_score)
    held_gaps = []
    pickup = origin + grasp_offset
    drop = destination + grasp_offset
    rate = 0.05

    def blend(a, b, u):
        return a + (b - a) * (u * u * (3 - 2 * u))

    def stroke(a, b, duration, phase, start_grip, end_grip, arch=0):
        frames = max(2, round(duration / rate))
        for i in range(1, frames + 1):
            u = i / frames
            p = blend(a, b, u) + [0, 0, arch * np.sin(np.pi * u)]
            hand = p if phase != "carry" else p + grasp_offset
            pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: blend(start_grip, end_grip, u)})
            if phase == "carry":
                gap = _skin_gap(hand_vertices(avatar, side), p + center_offset, rotation, geom)
                held_gaps.append(gap)
                if gap > 0.005:
                    raise RuntimeError(f"Animated hand missed {name} by {gap * 1000:.1f} mm")
                # Only the held object follows the scripted grasp. Other bodies
                # stay dynamic, and gravity and contacts decide final support.
                for _ in range(5):
                    sim.d.qpos[joint : joint + 7] = [*p, *quat]
                    sim.d.qvel[dof : dof + 6] = 0
                    sim.advance(5)
            else:
                sim.advance(25)

    stroke(rest[side], pickup, 0.7, "approach", 0, grip, arch=0.034)
    stroke(origin, origin + reach, 0.54, "carry", grip, grip)
    if inspect:
        stroke(origin + reach, origin + reach, 0.65, "carry", grip, grip)
    else:
        duration = max(0.52, np.linalg.norm(destination - origin) / 0.36)
        stroke(origin + reach, destination + reach, duration, "carry", grip, grip)
    images.append(snap(sim, folder / f"{len(images):03}.jpg"))
    stroke(destination + reach, destination, 0.54, "carry", grip, grip)
    released_at = float(sim.d.time)
    stroke(drop, rest[side], 0.64, "withdraw", grip, 0, arch=0.034)
    images.append(snap(sim, folder / f"{len(images):03}.jpg"))
    return {
        "object": name,
        "hand": side,
        "from_xyz_m": origin.tolist(),
        "to_xyz_m": destination.tolist(),
        "start_s": start_time,
        "release_s": released_at,
        "end_s": float(sim.d.time),
        "worst_held_vertex_gap_mm": round(1000 * max(held_gaps), 3),
        "peak_planned_lift_mm": round(1000 * reach[2]),
    }


def respond(sim, folder, active: set[str], *, already_correct: bool) -> list[Path]:
    """Film an exchange or a positive use-and-return in the live completed scene."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    before = sim.metrics()
    order = before["order_from_Matts_left"]
    if (
        not active
        or not active.issubset(order)
        or not before["task_complete"]
        or before["preference_match"] != already_correct
        or (set(order[: len(active)]) == active) != already_correct
    ):
        raise ValueError("The physical shelf and requested participant response disagree")
    sim.move(sim.observation_pose)
    images = [snap(sim, folder / "000.jpg")]
    motion = []
    original = {name: sim.d.body(name).xpos.copy() for name in order}
    if already_correct:
        name = order[0]
        motion.append(_carry(sim, folder, images, name, original[name], inspect=True))
    else:
        for displaced, current in book_exchanges(order, active):
            target_x, source_x = original[displaced][0], original[current][0]
            for name, destination in [
                (displaced, [target_x, -0.115, TABLE + 0.0002]),
                (current, [target_x, SHELF_Y, SHELF_TOP + 0.0002]),
                (displaced, [source_x, SHELF_Y, SHELF_TOP + 0.0002]),
            ]:
                motion.append(_carry(sim, folder, images, name, np.asarray(destination)))
    sim.advance(150)
    after = sim.metrics()
    planned = order.copy()
    if not already_correct:
        for displaced, current in book_exchanges(order, active):
            i, j = order.index(displaced), order.index(current)
            planned[i], planned[j] = planned[j], planned[i]
    receipt = {
        "kind": "use-and-return" if already_correct else "direct exchanges",
        "binding": "Animated hand with scripted object grasp and free release",
        "before": before,
        "after": after,
        "planned_order": planned,
        "motions": motion,
        "camera_frames": [p.name for p in images],
    }
    save(folder.with_name(folder.name + "-receipt.json"), receipt)
    if after["order_from_Matts_left"] != planned or not after["preference_match"]:
        raise RuntimeError("Matt’s action failed its measured shelf endpoint")
    return images
