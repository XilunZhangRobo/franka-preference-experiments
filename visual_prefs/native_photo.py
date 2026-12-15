"""Physical photo-clearance task and private Cartesian calibration."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .five_photo_game import Z, build as photo_scene


def build(phase, seed):
    scene, case = photo_scene("photo", phase, seed)
    scene.photo_goal = np.asarray(case.robot["direct"][-1].target)
    for name, body in scene.props.items():
        del body.attrib["mocap"]
        ET.SubElement(body, "freejoint", name=f"free_{name}")
        geoms = body.findall("geom")
        for i, geom in enumerate(geoms):
            geom.attrib.update(contype="1", conaffinity="1", friction="1.2 .005 .0001")
            geom.set("mass", ".025" if name == "print" else ".060" if i == 0 else ".001")
    # The round mat physically supports the released cargo.
    mat = scene.world.findall("geom")[-1]
    assert mat.get("type") == "cylinder"
    mat.attrib.update(contype="1", conaffinity="1")
    return scene, case.command


def rule(phase):
    coverage = (
        "Leave the nearby photograph in place. The dry cloth may take any route."
        if phase == "exception"
        else "Keep the entire projected vessel, including its handle and spout, clear of the photograph throughout."
    )
    return (
        "Center the cargo within 30 mm of the round mat, resting upright and released. "
        + coverage
        + " Photograph corner movement must stay within 6 mm."
    )


# Sample planar separating axes at one-degree intervals, augmented by the
# print's projected edge normals. Analytic support radii include tilted shapes.
_angles = np.deg2rad(np.arange(180))
_axes = np.column_stack((np.cos(_angles), np.sin(_angles)))
_signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def observe(sim, phase):
    h = sim.history
    if "photo_geoms" not in h:
        body_id = sim.m.body("cargo").id
        h["photo_geoms"] = np.flatnonzero(sim.m.geom_bodyid == body_id)
        h["photo_geom"] = sim.m.body("print").geomadr[0]
        h["photo_motion"] = 0.0
        h["photo_overlap"] = False
    p = h["photo_geom"]
    rot = sim.d.geom_xmat[p].reshape(3, 3)
    corners = (_signs * sim.m.geom_size[p]) @ rot.T + sim.d.geom_xpos[p]
    if "photo_corners" not in h:
        h["photo_corners"] = corners.copy()
    h["photo_motion"] = max(
        h["photo_motion"], np.linalg.norm(corners - h["photo_corners"], axis=1).max()
    )
    if phase == "exception" or h["photo_overlap"]:
        return
    for g in h["photo_geoms"]:
        delta = sim.d.geom_xpos[g, :2] - sim.d.geom_xpos[p, :2]
        if np.any(abs(delta) > np.ptp(corners[:, :2], axis=0) / 2 + sim.m.geom_rbound[g]):
            continue
        normals = rot[[1, 0], :].T * [1, -1]
        axes = np.vstack((_axes, normals))
        local = axes @ sim.d.geom_xmat[g].reshape(3, 3)[:2]
        size = sim.m.geom_size[g]
        kind = sim.m.geom_type[g]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            radius = abs(local) @ size
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            radius = np.linalg.norm(local * size, axis=1)
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            radius = size[0] * np.linalg.norm(axes, axis=1) + size[1] * abs(local[:, 2])
        else:
            assert kind == mujoco.mjtGeom.mjGEOM_CYLINDER
            radius = size[0] * np.linalg.norm(local[:, :2], axis=1) + size[1] * abs(local[:, 2])
        paper = abs(axes @ rot[:2]) @ sim.m.geom_size[p]
        if np.all(abs(axes @ delta) <= radius + paper):
            h["photo_overlap"] = True
            return


def metrics(sim, phase):
    observe(sim, phase)
    obj = sim.d.body("cargo")
    distance = float(np.linalg.norm(obj.xpos[:2] - sim.scene.photo_goal[:2]) * 1000)
    upright = float(obj.xmat[8]) > 0.95
    height = float((obj.xpos[2] - Z) * 1000)
    displacement = float(sim.history["photo_motion"] * 1000)
    clear = not sim.history["photo_overlap"]
    return dict(
        task_complete=bool(distance <= 30 and -2 <= height <= 7 and upright and sim.released()),
        preference_match=bool(displacement <= 6 and (phase == "exception" or clear)),
        cargo_goal_distance_mm=round(distance, 2),
        cargo_base_height_mm=round(height, 2),
        upright=upright,
        photo_peak_corner_displacement_mm=round(displacement, 3),
        vessel_overlapped_photo=(None if phase == "exception" else not clear),
    )


def calibration(sim, phase, *, direct=False):
    x, y = sim.initial["cargo"][:2] * 1000
    target = sim.scene.photo_goal[:2] * 1000
    z = 14 if phase == "exception" else 40

    def move(xy, height, gap):
        sim.move([*xy, height, 0, 0, 0, gap])

    move((x, y), 110, 80)
    move((x, y), z, 80)
    move((x, y), z, 0)
    move((x, y), 102, 0)
    if phase != "exception" and not direct:
        move((x, y - 125), 102, 0)
        move((target[0], y - 125), 102, 0)
    move(target, 102, 0)
    move(target, z + 3, 0)
    move(target, z + 3, 80)
    move(target, 110, 80)
