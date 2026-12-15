"""Private human response for the coffee teaching scene, driven by observed motion."""

import numpy as np


def _ease(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _heading_into_print(center, heading, geom, half):
    """Intersect a forward ray with the oriented print expanded by the cup radius."""
    axes = geom.xmat.reshape(3, 3)[:2, :2]
    p = (center - geom.xpos[:2]) @ axes
    v = heading @ axes
    near, far = 0.0, 0.29
    for pos, vel, radius in zip(p, v, half[:2] + 0.036):
        if abs(vel) < 1e-7:
            if abs(pos) > radius:
                return False
        else:
            t0, t1 = sorted(((-radius - pos) / vel, (radius - pos) / vel))
            near, far = max(near, t0), min(far, t1)
    return near <= far


class CoffeeIntervention:
    def __init__(self, sim):
        self.sim = sim
        self.avatar = sim.scene.avatar
        self.photo = sim.m.body("wedding_print").id
        self.geom = int(sim.m.body_geomadr[self.photo])
        self.half = sim.m.geom_size[self.geom]
        self.cups = {sim.m.body(f"cup{i}").id: f"cup{i}" for i in range(3)}
        self.anchor = {}
        self.events = []
        self.phase = "waiting"
        self.side = "right"
        self.last_pose = -1.0
        self.on_event = None

    def hand_vertices(self, side):
        a = self.avatar
        joints, weights, rel = a.pads[side]
        skin = a.pos[joints] + np.einsum("nkij,nkj->nki", a.rot[joints], rel)
        return np.einsum("nk,nki->ni", weights, skin) @ a.yaw.T + a.origin

    def hand_clearance(self):
        g = self.sim.d.geom(self.geom)
        rot = g.xmat.reshape(3, 3)
        out = {}
        for side in self.avatar.rest:
            local = (self.hand_vertices(side) - g.xpos) @ rot
            dist = np.maximum(abs(local) - self.half, 0)
            out[side] = float(1000 * np.linalg.norm(dist, axis=1).min())
        return out

    def event(self, phase, **fields):
        self.phase = phase
        self.start = self.sim.d.time
        self.events.append(dict(phase=phase, time_s=self.start, **fields))
        if self.on_event:
            self.on_event(phase)

    def threat(self):
        s = self.sim
        grasp = {cup: set() for cup in self.cups}
        for c in s.d.contact:
            if c.dist > 0:
                continue
            a, b = s.m.geom_bodyid[[c.geom1, c.geom2]]
            if b in self.cups:
                a, b = b, a
            if a in grasp and b in s.fingers:
                grasp[a].add(b)
        for cup, name in self.cups.items():
            pos = s.d.xpos[cup]
            if grasp[cup] != s.fingers or pos[2] - s.initial[name][2] < 0.035:
                self.anchor.pop(cup, None)
                continue
            start = self.anchor.setdefault(cup, pos[:2].copy())
            delta = pos[:2] - start
            length = np.linalg.norm(delta)
            if length < 0.012:
                continue
            self.anchor[cup] = pos[:2].copy()
            if _heading_into_print(pos[:2], delta / length, s.d.geom(self.geom), self.half):
                return dict(
                    cup=name, cup_xyz_m=pos.tolist(), measured_heading=(delta / length).tolist()
                )
        return None

    def step(self):
        s = self.sim
        if self.phase == "done":
            return
        if self.phase == "waiting":
            cue = self.threat()
            if cue is None:
                return
            photo = s.d.geom(self.geom)
            self.origin = photo.xpos.copy()
            self.touch = self.origin + [0, self.half[1] + 0.009, 0.018]
            self.side = min(
                self.avatar.rest,
                key=lambda side: np.linalg.norm(self.avatar.rest[side] - self.touch),
            )
            self.event("reach", **cue)

        elapsed = s.d.time - self.start
        rest = self.avatar.rest[self.side]
        grip = 0.65
        if self.phase == "reach":
            f = _ease(elapsed / 0.36)
            target = rest + f * (self.touch - rest)
            target[2] += 0.045 * np.sin(np.pi * f)
        elif self.phase == "slide":
            f = _ease(elapsed / 0.52)
            target = self.touch + [0, 0.145 * f, 0]
        else:
            f = _ease(elapsed / 0.42)
            endpoint = self.release_target
            target = endpoint + f * (rest - endpoint)
            target[2] += 0.045 * np.sin(np.pi * f)
            grip *= 1 - f

        if s.d.time - self.last_pose >= 0.019 or self.phase == "withdraw" and elapsed >= 0.42:
            lean = (1 - f) if self.phase == "withdraw" else float(self.phase == "slide")

            def pose():
                self.avatar.pose(
                    s.m,
                    s.d,
                    s.d.time,
                    {self.side: target},
                    {self.side: grip},
                    minimum_standing_lean=lean,
                )

            pose()
            if self.phase == "slide":
                # Keep the same patch of hand skin on the same part of the print
                # even as the shoulder and wrist change posture during the pull.
                goal = self.contact_start + [0, 0.145 * f, 0]
                for _ in range(3):
                    pad = self.hand_vertices(self.side)[self.pad]
                    target += np.clip(goal - pad, -0.02, 0.02)
                    pose()
                self.pad_y = self.hand_vertices(self.side)[self.pad, 1]
            if self.phase != "withdraw":
                self.release_target = target.copy()
            self.last_pose = s.d.time
        if self.phase == "slide":
            # A tangential grasp spring couples the measured pad displacement
            # to the free print. Its mass, table friction and contacts still act.
            desired = self.origin[1] + self.pad_y - self.contact_start[1]
            velocity = s.d.qvel[s.m.jnt_dofadr[s.m.body_jntadr[self.photo]] + 1]
            s.d.xfrc_applied[self.photo, 1] = np.clip(
                24 * (desired - s.d.geom(self.geom).xpos[1]) - 0.4 * velocity, -0.45, 0.45
            )

        if self.phase == "reach" and elapsed >= 0.36:
            gap = self.hand_clearance()[self.side]
            if gap <= 6:
                vertices = self.hand_vertices(self.side)
                edge = self.origin + [0, self.half[1] - 0.004, self.half[2]]
                self.pad = int(np.argmin(np.linalg.norm(vertices - edge, axis=1)))
                self.contact_start = vertices[self.pad].copy()
                self.pad_y = self.contact_start[1]
                self.event("slide", nearest_hand_skin_mm=gap)
            elif elapsed >= 0.55:
                self.event("missed", nearest_hand_skin_mm=gap)
                self.event("withdraw")
        elif self.phase == "slide" and elapsed >= 0.52:
            s.d.xfrc_applied[self.photo, 1] = 0.0
            self.event("withdraw")
        elif self.phase == "withdraw" and elapsed >= 0.42:
            self.event("done")
