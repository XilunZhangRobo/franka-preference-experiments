"""A simulated participant physically inspects a finished jar during the next seal pickup."""

import numpy as np

from .accessible_fabric_correction import hand_vertices


def inspect(sim, jar, seal):
    avatar = sim.scene.avatar
    body = sim.m.body(jar).id
    start = sim.d.body(jar).xpos.copy()
    goal = start + [0, 0.030, 0.035]
    side = min(avatar.rest, key=lambda s: np.linalg.norm(avatar.rest[s] - goal))
    rest = avatar.rest[side].copy()
    target = goal.copy()

    def pose(x, grip):
        avatar.pose(sim.m, sim.d, sim.d.time, {side: x}, {side: grip})

    begin = float(sim.d.time)
    for t in np.linspace(0, 1, 36):
        pose(rest + (target - rest) * t + [0, 0, 0.048 * np.sin(np.pi * t)], 0.68 * t)
        sim.advance(10)
    pad = int(np.argmin(np.linalg.norm(hand_vertices(avatar, side) - goal, axis=1)))
    for _ in range(12):
        target += np.clip(goal - hand_vertices(avatar, side)[pad], -0.016, 0.016)
        pose(target, 0.68)
        sim.advance(5)
    anchor = hand_vertices(avatar, side)[pad].copy()
    gap = float(np.linalg.norm(anchor - goal))
    if gap > 0.006:
        raise ValueError(f"Hand missed the jar grasp patch by {1000 * gap:.1f} mm")
    initial_rot = sim.d.xmat[body].reshape(3, 3).copy()
    trace = []
    dof = sim.m.jnt_dofadr[sim.m.body_jntadr[body]]
    for f in np.r_[np.linspace(0, 1, 55), np.ones(53), np.linspace(1, 0, 55), np.zeros(30)]:
        t = f * f * (3 - 2 * f)
        desired = anchor + [0, 0.020 * t, 0.084 * t]
        for _ in range(2):
            target += np.clip(desired - hand_vertices(avatar, side)[pad], -0.012, 0.012)
            pose(target, 0.68)
        hand = hand_vertices(avatar, side)[pad]
        offset = hand - anchor
        velocity = sim.d.qvel[dof : dof + 3]
        force = 95 * (start + offset - sim.d.xpos[body]) - 2.8 * velocity
        force[2] += (sim.m.body_mass[body] + 0.0066) * 9.81
        sim.d.xfrc_applied[body, :3] = np.clip(force, -8.0, 8.0)
        orientation = sim.d.xmat[body].reshape(3, 3)
        rot_error = sum(np.cross(orientation[:, k], initial_rot[:, k]) for k in range(3)) * 0.5
        ang_world = orientation @ sim.d.qvel[dof + 3 : dof + 6]
        sim.d.xfrc_applied[body, 3:] = np.clip(0.13 * rot_error - 0.008 * ang_world, -0.09, 0.09)
        sim.advance(10)
        touching = any(
            set(sim.m.geom_bodyid[[c.geom1, c.geom2]]) == {body, sim.m.body(seal).id}
            and c.dist <= 0.0005
            for c in sim.d.contact
        )
        trace.append(
            dict(
                t=float(sim.d.time),
                lift_m=float(sim.d.xpos[body, 2] - start[2]),
                seal_supported=touching,
                speed_m_s=float(np.linalg.norm(sim.d.qvel[dof : dof + 3])),
            )
        )
    sim.d.xfrc_applied[body, :] = 0
    release = target.copy()
    for t in np.linspace(0, 1, 35):
        pose(release + (rest - release) * t + [0, 0, 0.04 * np.sin(np.pi * t)], 0.68 * (1 - t))
        sim.advance(10)
    held = [
        r for r in trace if r["lift_m"] > 0.055 and r["speed_m_s"] < 0.025 and r["seal_supported"]
    ]
    result = dict(
        jar=jar,
        seal=seal,
        start=begin,
        end=float(sim.d.time),
        skin_grasp_error_mm=1000 * gap,
        peak_lift_mm=1000 * max(r["lift_m"] for r in trace),
        supported_still_s=len(held) * 10 * sim.m.opt.timestep,
        returned_error_mm=1000 * float(np.linalg.norm(sim.d.xpos[body] - start)),
        trace=trace,
    )
    if result["supported_still_s"] < 0.4 or result["returned_error_mm"] > 6:
        raise RuntimeError(
            f"Physical human response failed {jar} start {start} end {sim.d.xpos[body]} anchor {anchor} hand {hand} height {result['peak_lift_mm']:.1f}: {result['supported_still_s']:.2f}s support, {result['returned_error_mm']:.2f} mm displacement"
        )
    return result
