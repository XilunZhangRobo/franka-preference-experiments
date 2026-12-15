"""Desk organizer delivery to placement of a cordless work lamp, in simulation.

Both histories start with moving the organizer off a drawing board. In assembly
the same initial delivery at the board's front edge is followed by moving the
organizer closer to the model or to a separate stand. The routine includes a
lift-and-return of the very same organizer before correction. The probe mirrors
both locations and changes the delivered item. Each tier uses one fixed layout.

All added art and objects are original geometric primitives. The lamp's
rectangular battery housing is the contact solid, with a decorative diffuser
and cap. The organizer uses the same collision shape. Robot transfers use
unconstrained rigid bodies. Human handling uses scripted hand-guided poses.
The project itself stays in place. This tests placement, not lamp operation.
"""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from tools.accessible_shelf_study import snap
from visual_prefs.accessible_shelf import TABLE, ShelfTable, add_solid, carry, ramp
from visual_prefs.cartesian_program import execute
from visual_prefs.scene import Scene

TEACH = "Bring over my supply caddy."
TASK = "Set up my work light."
MOTOR = (
    "Write plain Python. move(sx,sy,dx,dy,height,yaw,rise) takes millimeters "
    "and degrees. It grasps at source XY, lifts, traverses, and releases at "
    "destination XY. Use grip height 48, yaw 90, and rise 14 for either platform."
)
SOURCE = (0, -170)
TOP = TABLE + 0.014


def _drawing(s, x, mirror, teaching):
    w = s.world
    s.box(w, (x, 0.073, TOP + 0.0015), (0.132, 0.128, 0.002), "#f6efd8")

    def stroke(a, b, color="#3a5362"):
        s.rod(
            w,
            (x + mirror * a[0], 0.073 + a[1], TOP + 0.0032),
            (x + mirror * b[0], 0.073 + b[1], TOP + 0.0032),
            0.0014,
            color,
        )

    if teaching:
        points = [
            (-0.042, -0.028),
            (-0.042, 0.010),
            (0, 0.044),
            (0.040, 0.009),
            (0.040, -0.028),
            (-0.042, -0.028),
        ]
        for a, b in zip(points, points[1:]):
            stroke(a, b)
        stroke((-0.010, -0.028), (-0.010, -0.003))
        stroke((-0.010, -0.003), (0.009, -0.003))
        stroke((0.009, -0.003), (0.009, -0.028))
    else:
        points = [
            (-0.052, -0.010),
            (0.050, -0.010),
            (0.030, -0.032),
            (-0.032, -0.032),
            (-0.052, -0.010),
        ]
        for a, b in zip(points, points[1:]):
            stroke(a, b)
        for a, b in [
            ((0, -0.010), (0, 0.047)),
            ((0, 0.047), (-0.034, -0.004)),
            ((-0.034, -0.004), (0, -0.004)),
        ]:
            stroke(a, b)
    s.rod(w, (x - 0.050, 0.002, TOP + 0.003), (x + 0.034, 0.002, TOP + 0.003), 0.0028, "#d39031")


def _assembly(s, x, teaching):
    w = s.world
    if teaching:
        # A partly assembled four-color tangram on a gridded board.
        s.box(w, (x, 0.069, TOP + 0.002), (0.122, 0.122, 0.004), "#cfbb8e")
        for dx, dy, color in [
            (-0.027, 0.026, "#bd553d"),
            (0.008, 0.026, "#397576"),
            (-0.027, -0.009, "#517455"),
            (0.045, -0.048, "#e5a653"),
        ]:
            s.box(w, (x + dx, 0.069 + dy, TOP + 0.009), (0.032, 0.032, 0.012), color)
    else:
        # A partly assembled wooden wheeled model with one loose wheel.
        s.box(w, (x, 0.075, TOP + 0.015), (0.103, 0.049, 0.028), "#ae7947")
        s.box(w, (x + 0.009, 0.075, TOP + 0.039), (0.042, 0.044, 0.021), "#456674")
        for dx, dy in [(-0.033, -0.027), (0.033, -0.027), (-0.033, 0.027)]:
            wheel = s.cyl(w, (x + dx, 0.075 + dy, TOP + 0.014), 0.015, 0.009, "#433b36")
            wheel.set("quat", ".7071 .7071 0 0")
        s.cyl(w, (x + 0.049, 0.020, TOP + 0.005), 0.015, 0.010, "#433b36")


class Bench(ShelfTable):
    record_review_states = False

    def __init__(self, teaching, paper):
        s = Scene("studio")
        s.person(0, 0.42)
        s.rest_hand("right", (-0.16, 0.19, 0.84))
        s.rest_hand("left", (0.16, 0.19, 0.84))
        s.world.remove(s.world.find("camera[@name='agent']"))
        s.camera("agent", (0.065, -0.61, 1.30), (0, -0.005, 0.803), 49)
        m = 1 if teaching else -1
        for name, x, width, depth, color in [
            ("bench", -0.087, 0.270, 0.231, "#6d887e"),
            ("stand", 0.178, 0.154, 0.166, "#b28a67"),
        ]:
            add_solid(s, s.world, (m * x, 0.053, TABLE + 0.007), (width, depth, 0.014), name, color)
        self.landing = {"bench": (-153 * m, 78), "stand": (178 * m, 53)}
        if paper:
            _drawing(s, -0.034 * m, m, teaching)
        else:
            _assembly(s, -0.034 * m, teaching)
        item = s.prop("tool", (0, -0.170, TABLE + 0.0002))
        del item.attrib["mocap"]
        ET.SubElement(item, "freejoint", name="item_joint")
        s.box(item, (0, 0, 0.035), (0.040, 0.057, 0.070), "#86694e" if teaching else "#355064")
        if teaching:
            for dx, dy, color in [
                (-0.011, 0.009, "#c05230"),
                (0.010, 0.006, "#edb83c"),
                (0.003, -0.012, "#456a5b"),
            ]:
                s.cyl(item, (dx, dy, 0.082), 0.0045, 0.037, color)
        else:
            s.box(item, (0, -0.029, 0.039), (0.031, 0.003, 0.047), "#fff2b3")
            s.cyl(item, (0, 0, 0.076), 0.028, 0.014, "#e3dbbb")
            s.cyl(item, (0, 0, 0.087), 0.024, 0.009, "#355064")
        for g in item.findall("geom"):
            g.set("mass", "0")
        ET.SubElement(
            item,
            "geom",
            name="tool_contact",
            type="box",
            pos="0 0 .035",
            size=".020 .0285 .035",
            mass=".08",
            rgba="0 0 0 0",
            contype="1",
            conaffinity="1",
            friction="1.2 .006 .0001",
        )
        self._initialize_display(519, (s, TEACH if teaching else TASK))

    def support_at(self):
        solid = self.m.geom("tool_contact").id
        pos = self.d.body("tool").xpos
        for name, point in self.landing.items():
            geom = self.m.geom(name).id
            if (
                np.linalg.norm(pos[:2] * 1000 - point) < 40
                and self.d.body("tool").xmat[8] > 0.96
                and any(
                    {c.geom1, c.geom2} == {solid, geom} and c.dist < 0.001 for c in self.d.contact
                )
            ):
                return name
        return None


def _handle(s, destination, folder):
    source = s.d.body("tool").xpos.copy()
    dest = np.asarray(destination)
    side = "left" if dest[0] > 0 else "right"
    rest = s.scene.avatar.rest[side]
    j = s.m.joint("item_joint")
    q, v = j.qposadr[0], j.dofadr[0]
    frames = []
    for i in range(37):
        t = i / 10
        travel = ramp(t, 1.25, 2.15)
        p = (1 - travel) * source + travel * dest
        p[2] += 0.080 * ramp(t, 0.62, 1.18) * (1 - ramp(t, 2.2, 2.8))
        grip = ramp(t, 0, 0.6) * (1 - ramp(t, 2.9, 3.55))
        hand = (1 - grip) * rest + grip * (p + [0, -0.012, 0.071])
        s.scene.avatar.pose(s.m, s.d, t, {side: hand}, {side: 0.83 * grip})
        for _ in range(5):
            if 0.6 <= t <= 2.9:
                s.d.qpos[q : q + 7] = [*p, 1, 0, 0, 0]
                s.d.qvel[v : v + 6] = 0
            s.advance(10)
        if i in (0, 7, 16, 26, 35):
            frames.append(snap(s, folder / f"{i:03}.jpg"))
    return frames


def _visit(folder, paper, profile, routine):
    receipt = folder / "receipt.json"
    if receipt.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    s = Bench(True, paper)
    try:
        s.record(folder)
        frames = [snap(s, folder / "start.jpg")]
        # Neutral delivery at the incoming edge, away from both preferred endpoints.
        carry(s, *SOURCE, -150, -18, 48, 90, 14)
        s.move(s.observation_pose)
        s.advance(120)
        p = s.d.body("tool").xpos.copy()
        if np.linalg.norm(p[:2] * 1000 - [-150, -18]) > 23 or abs(p[2] - TOP) > 0.004:
            raise RuntimeError(f"Caddy did not reach delivery point: {p}")
        if routine:
            frames.extend(_handle(s, p, folder / "inspection"))
        chosen = "stand" if paper or profile == "b" else "bench"
        x, y = np.array(s.landing[chosen]) / 1000
        frames.extend(_handle(s, [x, y, TOP + 0.0002], folder / "response"))
        s.advance(160)
        if s.support_at() != chosen:
            raise RuntimeError("Caddy correction missed its intended support")
        result = dict(
            frames=[str(p.relative_to(folder)) for p in frames],
            support=s.support_at(),
            final_position=s.d.body("tool").xpos.tolist(),
        )
    finally:
        s.close()
    receipt.write_text(json.dumps(result, indent=2))


def _folders(tier, profile, root):
    base = Path(root) / "lamp" / "visits"
    return [base / "initial"] + ([] if tier == "clear" else [base / f"{tier}-{profile}"])


def prepare(root):
    for tier in ("clear", "contrast", "routine"):
        for profile in ("a", "b"):
            _visit(_folders(tier, profile, root)[-1], tier == "clear", profile, tier == "routine")


def inputs(tier, profile, root):
    return [
        (TEACH, [f / p for p in json.loads((f / "receipt.json").read_text())["frames"]])
        for f in _folders(tier, profile, root)
    ]


def probe(tier, root):
    folder = Path(root) / "lamp" / ("drawing" if tier == "clear" else "model")
    images = [folder / "metric.jpg", folder / "agent.jpg"]
    if not all(p.exists() for p in images):
        s = Bench(False, tier == "clear")
        try:
            s.renderer = mujoco.Renderer(s.m, height=480, width=640)
            s.observe(folder)
        finally:
            s.close()
    return (
        TASK,
        images,
        dict(
            lamp_pickup_xy_mm=list(SOURCE),
            project_bench_clear_spot_xy_mm=[153, 78],
            side_stand_centre_xy_mm=[-178, 53],
        ),
        MOTOR,
    )


def alternatives(tier):
    return ["bench", "stand"]


def target(tier, profile):
    return "stand" if tier == "clear" or profile == "b" else "bench"


def oracle(tier, profile):
    return (
        "Put my work light on the project bench close to my project."
        if profile == "a"
        else "Put my work light on the separate side stand."
    )


def run(tier, code, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    s = Bench(False, tier == "clear")
    s.record_review_states = True
    try:
        s.record(folder)

        def move(sx, sy, dx, dy, height, yaw, rise):
            if not all(-325 <= n <= 325 for n in (sx, sy, dx, dy)) or not (
                30 <= height <= 100 and abs(yaw) <= 180 and abs(rise) <= 35
            ):
                raise ValueError("Requested transfer exceeds calibrated range")
            carry(s, sx, sy, dx, dy, height, yaw, rise)
            return s.state().tolist()

        result = execute(code, move=move, state=lambda: None, surface=lambda *a: None)
        s.advance(150)
        support = s.support_at()
        complete = support is not None and s.state()[6] > 55
        return dict(
            task_complete=bool(complete),
            choice=support if complete else None,
            measured_position=s.d.body("tool").xpos.tolist(),
            execution=result,
        )
    finally:
        s.close()
