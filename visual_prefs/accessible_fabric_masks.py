"""Independent reset with loose opaque paper sleeves and an open viewing counter."""

from xml.etree.ElementTree import SubElement

import numpy as np

from .accessible_fabric import TRAY_X, SampleTable, build, solid
from .accessible_fabric_correction import hand_vertices
from .scene import fmt


class MaskTable(SampleTable):
    def __init__(self, seed=203):
        scene, command = build(seed)
        for geom in list(scene.world.findall("geom")):
            if geom.get("name", "").startswith("rail"):
                scene.world.remove(geom)
        for i, x in enumerate(TRAY_X):
            b = SubElement(
                scene.world, "body", name=f"mask{i}", pos=fmt((x, 0.234, scene.table_z + 0.004))
            )
            SubElement(b, "freejoint", name=f"free_mask{i}")
            solid(
                scene.box(b, (0, 0, 0), (0.122, 0.038, 0.0025), "#f1e9d6"), f"maskpaper{i}", 0.015
            )
            solid(
                scene.box(b, (0, 0.007, 0.005), (0.018, 0.012, 0.008), "#b8a989"),
                f"masktab{i}",
                0.001,
            )
        super().__init__(seed, prepared=(scene, command))


def carry(sim, index, dest):
    avatar = sim.scene.avatar
    body = sim.m.body(f"mask{index}").id
    tab = sim.m.geom(f"masktab{index}").id
    origin = sim.d.xpos[body].copy()
    at = sim.d.geom(tab).xpos.copy()
    side = min(avatar.rest, key=lambda s: np.linalg.norm(avatar.rest[s] - at))
    rest = avatar.rest[side].copy()
    target = at + [0, 0, 0.005]

    def pose(p, grip):
        avatar.pose(sim.m, sim.d, sim.d.time, {side: p}, {side: grip})

    for t in np.linspace(0, 1, 25):
        pose(rest + t * (target - rest) + [0, 0, 0.04 * np.sin(np.pi * t)], 0.6 * t)
        sim.advance(10)
    pad = int(np.argmin(np.linalg.norm(hand_vertices(avatar, side) - at, axis=1)))
    for _ in range(10):
        target += np.clip(at + [0, 0, 0.003] - hand_vertices(avatar, side)[pad], -0.018, 0.018)
        pose(target, 0.65)
        sim.advance(5)
    contact = hand_vertices(avatar, side)[pad].copy()
    near = np.maximum(
        np.abs((contact - at) @ sim.d.geom(tab).xmat.reshape(3, 3)) - sim.m.geom_size[tab], 0
    )
    clearance = float(np.linalg.norm(near))
    if clearance > 0.006:
        raise RuntimeError(f"Missed loose paper tab by {clearance:.3f} m")
    start = float(sim.d.time)
    trace = []
    for t in np.linspace(0, 1, 76):
        f = t * t * (3 - 2 * t)
        desired = contact + f * (dest - origin) + [0, 0, 0.047 * np.sin(np.pi * t)]
        for _ in range(2):
            target += np.clip(desired - hand_vertices(avatar, side)[pad], -0.010, 0.010)
            pose(target, 0.65)
        delta = hand_vertices(avatar, side)[pad] - contact
        dof = sim.m.jnt_dofadr[sim.m.body_jntadr[body]]
        velocity = sim.d.qvel[dof : dof + 3]
        force = 70 * (origin + delta - sim.d.xpos[body]) - 0.95 * velocity
        force[2] += sim.m.body_mass[body] * 9.81
        sim.d.xfrc_applied[body, :3] = np.clip(force, -1.2, 1.2)
        sim.advance(10)
        trace.append([float(sim.d.time), *sim.d.xpos[body].tolist()])
    sim.d.xfrc_applied[body, :] = 0
    release = target.copy()
    for t in np.linspace(0, 1, 24):
        pose(release + (rest - release) * t + [0, 0, 0.04 * np.sin(np.pi * t)], 0.65 * (1 - t))
        sim.advance(10)
    return dict(
        index=index,
        clearance_mm=1000 * clearance,
        start=start,
        end=float(sim.d.time),
        initial=origin.tolist(),
        target=dest.tolist(),
        final=sim.d.xpos[body].tolist(),
        trace=trace,
    )
