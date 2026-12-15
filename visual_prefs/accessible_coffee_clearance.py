"""Projected footprint and verified finite-path photo protection for coffee service."""

import mujoco
import numpy as np
from .multistep_photo_intervention import _ease

ANGLES = np.arange(720) * np.pi / 360
AXES = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def footprint(sim):
    """Per-geometry support along 720 horizontal directions, in metres."""
    ids = sim.history["photo_geoms"]
    sizes = sim.m.geom_size[ids]
    rotations = sim.d.geom_xmat[ids].reshape(-1, 3, 3)[:, :2]
    local = AXES @ rotations
    radii = np.zeros((len(ids), len(AXES)))
    for j, g in enumerate(ids):
        kind = sim.m.geom_type[g]
        s = sizes[j]
        v = local[j]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            radii[j] = abs(v) @ s
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            radii[j] = s[0] + s[1] * abs(v[:, 2])
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radii[j] = s[0] * np.linalg.norm(v[:, :2], axis=1) + s[1] * abs(v[:, 2])
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            radii[j] = np.linalg.norm(v * s, axis=1)
        else:
            raise ValueError("Unsupported projected contact geometry")
    p = sim.history["photo_geom"]
    half = abs(AXES @ sim.d.geom_xmat[p].reshape(3, 3)[:2]) @ sim.m.geom_size[p]
    # Positive separation along any one axis proves two convex shapes are disjoint.
    base = (sim.d.geom_xpos[ids, :2] - sim.d.geom_xpos[p, :2]) @ AXES.T - radii - half
    return base


def clearance(base, segments, print_shift=(0, 0)):
    """Signed separating-support gap; zero Euclidean clearance for intersecting shapes."""
    scores = []
    for a, b in zip(segments, segments[1:]):
        swept = np.minimum(AXES @ a, AXES @ b) - AXES @ print_shift
        scores.append((base + swept).max(axis=1).min())
    return float(min(scores))


class SafeResponse:
    """Retain the old avatar mechanics only for pulls certified away from the route."""

    def threat(self):
        s = self.sim
        if (
            not s.held_now
            or not s.remaining
            or s.d.body("cargo").xpos[2] - s.initial["cargo"][2] < 0.035
        ):
            return None
        # Planned targets refer to the TCP; preserve the measured offset to the cargo.
        xy = s.d.site_xpos[s.tcp, :2]
        segments = np.vstack([np.zeros(2), np.array(s.remaining) - xy])
        shape = footprint(s)
        before = clearance(shape, segments)
        if before >= -0.001:
            return None
        # The standing participant can physically draw the loose print toward them.
        # Only execute when this specific draw clears the whole intended route.
        steps = [clearance(shape, segments, (0, t)) for t in np.linspace(0, 0.145, 12)]
        if steps[-1] < 0.012 or np.min(np.diff(steps)) < -0.0005:
            return None
        return dict(
            cup_xyz_m=s.d.body("cargo").xpos.tolist(),
            current_and_remaining_tcp_xy_m=np.vstack([xy, s.remaining]).tolist(),
            predicted_before_gap_mm=1000 * before,
            predicted_after_gap_mm=1000 * steps[-1],
            pull_xy_m=[0, 0.145],
        )
