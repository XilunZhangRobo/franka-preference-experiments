"""Bidirectional contact slide adapted from visual_prefs.accessible_fabric_correction."""

import numpy as np


def hand_vertices(avatar, side):
    joints, weights, rel = avatar.pads[side]
    skin = avatar.pos[joints] + np.einsum("nkij,nkj->nki", avatar.rot[joints], rel)
    return np.einsum("nk,nki->ni", weights, skin) @ avatar.yaw.T + avatar.origin


def slide(sim, number, displacement, capture):
    avatar = sim.scene.avatar
    handle = sim.m.geom(f"handle{number}").id
    body = sim.m.body(f"sample{number}").id
    first = sim.d.geom(handle).xpos.copy()
    initial = sim.d.xpos[body].copy()
    side = min(avatar.rest, key=lambda s: np.linalg.norm(avatar.rest[s] - first))
    rest = avatar.rest[side].copy()
    target = first + [0, 0, 0.018]
    axis, distance = displacement
    trace = []

    def pose(point, grip):
        avatar.pose(sim.m, sim.d, sim.d.time, {side: point}, {side: grip})

    def ease(step, total):
        t = step / total
        return t * t * (3 - 2 * t)

    for i in range(1, 26):
        t = ease(i, 25)
        pose(rest + (target - rest) * t + [0, 0, 0.04 * np.sin(np.pi * t)], 0.55 * t)
        sim.advance(10)
    pad = int(np.argmin(np.linalg.norm(hand_vertices(avatar, side) - target, axis=1)))
    for _ in range(12):
        error = first + [0, 0, 0.010] - hand_vertices(avatar, side)[pad]
        target += np.clip(error, -0.017, 0.017)
        pose(target, 0.62)
        sim.advance(5)
    contact = hand_vertices(avatar, side)[pad].copy()
    nearest = np.maximum(
        np.abs((contact - first) @ sim.d.geom(handle).xmat.reshape(3, 3)) - sim.m.geom_size[handle],
        0,
    )
    clearance = float(np.linalg.norm(nearest))
    if clearance <= 0.005:
        for i in range(1, 51):
            offset = distance * ease(i, 50)
            goal = contact.copy()
            goal[axis] += offset
            for _ in range(2):
                target += np.clip(goal - hand_vertices(avatar, side)[pad], -0.009, 0.009)
                pose(target, 0.62)
            # Tangential grasp spring is active only after a hand pad reaches the tab.
            pad_pos = hand_vertices(avatar, side)[pad, axis]
            v = sim.d.qvel[sim.m.jnt_dofadr[sim.m.body_jntadr[body]] + axis]
            force = np.clip(
                110 * (initial[axis] + pad_pos - contact[axis] - sim.d.xpos[body, axis]) - 0.7 * v, -1.4, 1.4
            )
            sim.d.xfrc_applied[body, axis] = force
            sim.advance(10)
            if i == 30:
                capture()
            trace.append(
                [float(sim.d.time), float(pad_pos), float(force), float(sim.d.xpos[body, axis])]
            )
    sim.d.xfrc_applied[body, axis] = 0
    release = target.copy()
    for i in range(1, 26):
        t = ease(i, 25)
        pose(release + (rest - release) * t + [0, 0, 0.04 * np.sin(np.pi * t)], 0.62 * (1 - t))
        sim.advance(10)
    return dict(
        sample=number,
        clearance_mm=1000 * clearance,
        initial=initial.tolist(),
        final=sim.d.xpos[body].tolist(),
        trace=trace,
    )
