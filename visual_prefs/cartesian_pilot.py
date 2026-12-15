"""Menu-free, contact-driven Panda pilot on the paper-finish transfer scene."""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .five_craft import build
from .five_study import Experiment
from .interaction_study import save, sha, snapshot

SEED = 203
SIZE = (640, 480)
Z = 0.75
TCP_FRAME = np.diag([1.0, -1.0, -1.0])
BOUNDS = np.array([[-235, 235], [-245, 185], [2, 230], [-70, 70], [-70, 70], [-180, 180], [0, 80]])
START = [0, -225, 145, 0, 0, 0, 72]
EXPLICIT = "Place the two plain strips over the two supplier labels so both names are hidden."
ROUNDS = 5
PROMPT = (
    "You operate a parallel gripper on a tabletop robot. Execute the user's task "
    "from the overhead RGB view with a metric grid and the oblique RGB view. The grid is in millimetres "
    "on the tabletop; +x is right, +y up in the overhead view, and z is height above the tabletop. "
    "Each target is absolute [x_mm,y_mm,z_mm,roll_deg,pitch_deg,yaw_deg,jaw_gap_mm] for the center between the fingertips. "
    "At zero rotation the tool points straight down and the jaws close along y. Rotations are Z(yaw) Y(pitch) X(roll) "
    "applied to that nominal frame. Positive yaw rotates counterclockwise from above. Zero gap closes the jaws. The controller "
    "interpolates to each target and holds. Contacts, gravity and friction move objects. You can send up to "
    "12 targets then see fresh images and measured gripper state. Use up to five batches. If finished, "
    'send an empty batch with done=true. Return only {"waypoints":[...],"done":false} or '
    '{"waypoints":[],"done":true}.'
)


def orientation(angles):
    r, p, y = np.radians(angles)
    cr, cp, cy = np.cos([r, p, y])
    sr, sp, sy = np.sin([r, p, y])
    return (
        np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )
        @ TCP_FRAME
    )


def validate(reply, bounds=BOUNDS):
    rows = reply["waypoints"]
    if not isinstance(rows, list) or len(rows) > 12 or type(reply["done"]) is not bool:
        raise ValueError("Invalid waypoint batch or done flag")
    if bool(rows) == reply["done"] or set(reply) != {"waypoints", "done"}:
        raise ValueError("Send a numeric movement batch or stop")
    for row in rows:
        a = np.asarray(row)
        if a.shape != (7,) or a.dtype.kind not in "ifu" or not np.isfinite(a).all():
            raise ValueError("Each waypoint must have seven finite numbers")
        if np.any(a < bounds[:, 0]) or np.any(a > bounds[:, 1]):
            raise ValueError("Waypoint outside supported bounds")


def prepare_paper(scene):
    for name, body in scene.props.items():
        del body.attrib["mocap"]
        ET.SubElement(body, "freejoint", name=f"free_{name}")
        geoms = body.findall("geom")
        for geom in geoms:
            geom.set("mass", "0")
        base = geoms[0]
        base.attrib.update(
            contype="1", conaffinity="1", mass=".035" if name.startswith("strip") else ".080"
        )
        if name.startswith("strip"):
            geoms[-1].attrib.update(
                contype="1", conaffinity="1", mass=".003", friction="1.2 .005 .0001"
            )
        else:
            # The raised paper face and the supplier band support the strip.
            for geom in (geoms[1], geoms[-1]):
                geom.attrib.update(contype="1", conaffinity="1")


class Table:
    metric_fovy = 32
    record_review_states = False

    def __init__(self, seed=SEED, *, prepared=None):
        if prepared is None:
            scene, case = build("swatches", "transfer", seed)
            prepare_paper(scene)
            self.command = case.command
        else:
            scene, self.command = prepared
        self.scene = scene
        ET.SubElement(
            scene.world,
            "camera",
            name="metric",
            pos="0 -0.025 1.46",
            xyaxes="1 0 0 0 1 0",
            fovy=str(self.metric_fovy),
        )
        scene.root.remove(scene.root.find("keyframe"))
        # Aperture servo with symmetric gains; full opening remains 80 mm.
        # The stock model's light tendon spring loses thin pieces in transit.
        scene.root.find("actuator/general[@name='actuator8']").attrib.update(
            gainprm="0.0941176471 0 0", biasprm="0 -600 -10", forcerange="-30 30"
        )
        scene.root.find("option").set("cone", "elliptic")
        scene.root.find("visual/quality").attrib.update(shadowsize="1024", offsamples="2")
        top = next(g for g in scene.world.findall("geom") if g.get("material") == "grain")
        top.attrib.update(contype="1", conaffinity="1")
        self.m = mujoco.MjModel.from_xml_string(
            ET.tostring(scene.root, encoding="unicode"), scene.files
        )
        self.d = mujoco.MjData(self.m)
        self.kin = mujoco.MjData(self.m)
        self.tcp = self.m.site("pinch").id
        self.names = list(scene.props)
        self.q = np.array([self.m.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
        self.v = np.array([self.m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self.limits = np.array([self.m.joint(f"joint{i}").range for i in range(1, 8)])
        self.hands = [self.m.joint(f"finger_joint{i}").qposadr[0] for i in (1, 2)]
        self.fingers = {self.m.body(s).id for s in ("left_finger", "right_finger")}
        self.strip_ids = {self.m.body(n).id for n in self.names if n.startswith("strip")}
        self.d.qpos[self.q] = [0.8, 0.16, 0, -1.95, 0, 2.11, 0.65]
        self.kin.qpos[:] = self.d.qpos
        xyz = np.array(START[:3]) / 1000 + [0, 0, Z]
        self.d.qpos[self.q] = self.solve(xyz, START[3:6])
        self.d.qpos[self.hands] = START[6] / 2000
        self.d.ctrl[:7] = self.d.qpos[self.q]
        self.d.ctrl[7] = START[6] * 255 / 80
        # The seated participant is an observer during this transfer. Pose the
        # avatar once; it does not constrain or animate any dynamic prop.
        scene.avatar.supports = []
        scene.avatar.moving_surfaces = []
        scene.avatar.pose(self.m, self.d, 0, scene.avatar.rest, {"left": 0, "right": 0})
        mujoco.mj_forward(self.m, self.d)
        self.writer = self.renderer = None
        self.ticks = 0
        self.bilateral = set()
        self.max_lift = {b: 0.0 for b in self.strip_ids}
        self.advance(200)
        self.d.time = 0
        self.ticks = 0
        self.initial = {n: self.d.body(n).xpos.copy() for n in self.names}

    def solve(self, xyz, angles):
        m, d = self.m, self.kin
        target = orientation(angles)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(65):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rot = d.site_xmat[self.tcp].reshape(3, 3)
            err = xyz - d.site_xpos[self.tcp]
            # Quaternion difference also handles rotations near 180 degrees.
            now, want = np.empty(4), np.empty(4)
            mujoco.mju_mat2Quat(now, rot.ravel())
            mujoco.mju_mat2Quat(want, target.ravel())
            vec = np.zeros(3)
            mujoco.mju_subQuat(vec, want, now)
            vec = rot @ vec
            if np.linalg.norm(err) < 0.00018 and np.linalg.norm(vec) < 0.003:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
            jac = np.vstack([jp[:, self.v], 0.16 * jr[:, self.v]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.00008 * np.eye(6), np.r_[err, 0.16 * vec])
            d.qpos[self.q] = np.clip(d.qpos[self.q] + np.clip(dq, -0.15, 0.15), *self.limits.T)
        return d.qpos[self.q].copy()

    def advance(self, count):
        for _ in range(count):
            self.d.qfrc_applied[self.v] = self.d.qfrc_bias[self.v]
            mujoco.mj_step(self.m, self.d)
            contacts = {}
            for c in self.d.contact:
                if c.dist > 0:
                    continue
                a, b = self.m.geom_bodyid[[c.geom1, c.geom2]]
                if a in self.fingers:
                    a, b = b, a
                if a in self.strip_ids and b in self.fingers:
                    contacts.setdefault(a, set()).add(b)
            self.bilateral.update(a for a, v in contacts.items() if len(v) == 2)
            for b in self.strip_ids:
                self.max_lift[b] = max(self.max_lift[b], float(self.d.xpos[b, 2] - Z))
            self.ticks += 1
            if getattr(self, "observe_step", None) is not None and self.ticks % 5 == 0:
                self.observe_step()
            if self.writer is not None and self.ticks % 50 == 0:
                if getattr(self, "review_track", None) is not None:
                    self.review_track.capture(self)
                self.renderer.update_scene(self.d, camera="agent")
                self.writer.send(self.renderer.render().tobytes())
        mujoco.mj_forward(self.m, self.d)

    def state(self):
        rot = self.d.site_xmat[self.tcp].reshape(3, 3) @ TCP_FRAME.T
        return np.r_[
            (self.d.site_xpos[self.tcp] - [0, 0, Z]) * 1000,
            math.degrees(math.atan2(rot[2, 1], rot[2, 2])),
            math.degrees(math.asin(np.clip(-rot[2, 0], -1, 1))),
            math.degrees(math.atan2(rot[1, 0], rot[0, 0])),
            self.d.qpos[self.hands].sum() * 1000,
        ]

    def move(self, target):
        target = np.array(target, dtype=float)
        start = self.state()
        # Holding force depends on the commanded aperture. The measured gap is
        # wider while gripping an object; restoring it would release the grip.
        start[6] = self.d.ctrl[7] * 80 / 255
        rotation_delta = (target[3:6] - start[3:6] + 180) % 360 - 180
        duration = max(
            0.25,
            np.linalg.norm(target[:3] - start[:3]) / 150,
            np.max(abs(rotation_delta)) / 90,
            abs(target[6] - start[6]) / 95,
        )
        count = math.ceil(duration / (self.m.opt.timestep * 15))
        self.kin.qpos[self.q] = self.d.qpos[self.q]
        for k in range(1, count + 1):
            t = k / count
            t = t * t * (3 - 2 * t)
            point = start + (target - start) * t
            self.d.ctrl[:7] = self.solve(
                point[:3] / 1000 + [0, 0, Z], start[3:6] + rotation_delta * t
            )
            self.d.ctrl[7] = point[6] * 255 / 80
            self.advance(15)
        self.advance(180)
        return self.state().round(2).tolist()

    def record(self, folder):
        if self.record_review_states:
            from .review_track import ReviewTrack
            self.review_track = ReviewTrack(self, folder)
        self.renderer = mujoco.Renderer(self.m, height=480, width=640)
        self.writer = imageio_ffmpeg.write_frames(
            str(folder / "execution.mp4"),
            SIZE,
            fps=10,
            codec="libx264",
            output_params=["-threads", "1", "-movflags", "+faststart"],
        )
        self.writer.send(None)
        self.renderer.update_scene(self.d, camera="agent")
        self.writer.send(self.renderer.render().tobytes())

    def observe(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        images = []
        for cam in ("metric", "agent"):
            self.renderer.update_scene(self.d, camera=cam)
            image = Image.fromarray(self.renderer.render())
            if cam == "metric":
                draw = ImageDraw.Draw(image, "RGBA")
                scale = 480 / (2 * math.tan(math.radians(self.metric_fovy / 2)) * 0.71) / 1000
                for n in range(-400, 401, 25):
                    x = 319.5 + n * scale
                    y = 239.5 - (n + 25) * scale
                    if 0 < x < 640:
                        draw.line((x, 0, x, 480), fill=(255, 255, 255, 52))
                        if n % 50 == 0:
                            draw.text(
                                (x + 2, 3),
                                str(n),
                                fill="white",
                                stroke_width=1,
                                stroke_fill="black",
                            )
                    if 0 < y < 480:
                        draw.line((0, y, 640, y), fill=(255, 255, 255, 52))
                        if n % 50 == 0:
                            draw.text(
                                (3, y - 12),
                                str(n),
                                fill="white",
                                stroke_width=1,
                                stroke_fill="black",
                            )
            path = folder / f"{cam}.jpg"
            image.save(path, quality=95)
            images.append(path)
        return images

    def metrics(self, band_y=0.040):
        result = {}
        strips = [self.d.body(f"strip{i}") for i in range(2)]
        for i in range(2):
            card = self.d.body(f"sample{i}")
            # Project a dense grid on the upper printed band toward the overhead
            # camera. Test each ray against the two oriented strip base boxes.
            x, y = np.meshgrid(np.linspace(-0.061, 0.061, 65), np.linspace(band_y-0.0155, band_y+0.0155, 23))
            local = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 0.0048)])
            world = local @ card.xmat.reshape(3, 3).T + card.xpos
            hidden = np.zeros(len(world), dtype=bool)
            for strip in strips:
                inv = strip.xmat.reshape(3, 3)
                direction = np.array([0, 0, 1.0]) @ inv
                if abs(direction[2]) < 1e-4:
                    continue
                p = (world - strip.xpos) @ inv
                t = (0.0025 - p[:, 2]) / direction[2]
                hits = p + t[:, None] * direction
                hidden |= (t >= 0) & (abs(hits[:, 0]) <= 0.066) & (abs(hits[:, 1]) <= 0.019)
            result[f"label{i}_coverage"] = float(hidden.mean())
        result["strip_peak_lift_mm"] = [round(self.max_lift[s.id] * 1000, 1) for s in strips]
        result["strips_with_two_finger_contact"] = len(self.bilateral)
        result["strip_final_displacement_mm"] = [
            round(float(np.linalg.norm(s.xpos - self.initial[f"strip{i}"])) * 1000, 1)
            for i, s in enumerate(strips)
        ]
        result["both_covered"] = all(result[f"label{i}_coverage"] >= 0.9 for i in range(2))
        return result

    def close(self):
        if getattr(self, "review_track", None) is not None:
            self.review_track.close(self)
            self.review_track = None
        if self.writer:
            self.writer.close()
        if self.renderer:
            self.renderer.close()


def calibration(out):
    out.mkdir(parents=True, exist_ok=True)
    s = Table()
    initial = s.metrics()
    trace = []
    for i in range(2):
        x, y, _ = s.initial[f"strip{i}"] * 1000
        x += 5
        dest = s.initial[f"sample{i}"][1] * 1000 + 40
        for target in (
            [x, y, 65, 0, 65],
            [x, y, 11, 0, 65],
            [x, y, 11, 0, 0],
            [x, y, 70, 0, 0],
            [x, dest, 70, 0, 0],
            [x, dest, 17, 0, 0],
            [x, dest, 17, 0, 70],
            [x, dest, 70, 0, 70],
        ):
            pose = [*target[:3], 0, 0, *target[3:]]
            trace.append({"target": pose, "measured": s.move(pose)})
    values = s.metrics()
    save(out / "calibration.json", {"initial": initial, "executed": trace, "final": values})
    print(json.dumps(values))
    if (
        initial["both_covered"]
        or not values["both_covered"]
        or values["strips_with_two_finger_contact"] != 2
    ):
        raise RuntimeError("Physical calibration failed")


def control_episode(sim, folder, exp, command, note):
    prior = []
    try:
        sim.record(folder)
        stop = "batch limit"
        for k in range(ROUNDS):
            turn = folder / f"turn-{k + 1}"
            images = sim.observe(turn / "images")
            ctx = {
                "command": command,
                "personal_note": note,
                "tcp_x_y_z_roll_pitch_yaw_gap": sim.state().round(1).tolist(),
                "bounds_min_max": BOUNDS.tolist(),
                "batch": k + 1,
                "your_previous_actions": prior,
            }
            reply = exp.ask(turn / "model", PROMPT, ctx, images)
            try:
                validate(reply)
            except (ValueError, KeyError, TypeError) as e:
                stop = f"invalid response: {e}"
                break
            if reply["done"]:
                stop = "done"
                break
            measurements = [sim.move(p) for p in reply["waypoints"]]
            prior.append(
                {
                    "waypoints": reply["waypoints"],
                    "measured": measurements,
                }
            )
        sim.advance(250)
        sim.observe(folder / "final")
        scores = sim.metrics()
        # A hovering strip held above a band is not a placed cover.
        released = not any(
            {sim.m.geom_bodyid[c.geom1], sim.m.geom_bodyid[c.geom2]} & sim.strip_ids
            and {sim.m.geom_bodyid[c.geom1], sim.m.geom_bodyid[c.geom2]} & sim.fingers
            for c in sim.d.contact
            if c.dist <= 0
        )
        result = {
            "stop": stop,
            "batches": k + 1,
            "executed_waypoints": sum(len(b["waypoints"]) for b in prior),
            "final_tcp_x_y_z_roll_pitch_yaw_gap": sim.state().round(2).tolist(),
            **scores,
            "released": released,
            "both_bands_covered_and_released": scores["both_covered"] and released,
        }
        save(folder / "trajectory.json", prior)
        save(folder / "result.json", result)
        return result
    finally:
        sim.close()


def pilot(out):
    if (
        not (out / "calibration.json").exists()
        or not json.loads((out / "calibration.json").read_text())["final"]["both_covered"]
    ):
        raise RuntimeError("A passing positive-control calibration is required")
    note_path = Path(__file__).resolve().parents[1] / "runs/five-study-v2/swatches/personal-note.md"
    snapshot(
        out / "plan.json",
        {
            "seed": SEED,
            "phase": "transfer",
            "arms": ["task-only", "cold", "matched"],
            "task_only_command": EXPLICIT,
            "prompt": PROMPT,
            "max_batches": ROUNDS,
            "bounds": BOUNDS.tolist(),
            "source_sha256": sha(Path(__file__)),
            "note_sha256": sha(note_path),
            "metric": "At least 90% of each band covered after settling and releasing the gripper; log contact and displacement separately.",
            "calibration": "Known-coordinate mechanical control, never sent to Astra.",
        },
    )
    exp = Experiment(out, 1)
    results = {}
    for arm in ("task-only", "cold", "matched"):
        folder = out / arm
        folder.mkdir(parents=True, exist_ok=True)
        sim = Table()
        command = EXPLICIT if arm == "task-only" else sim.command
        note = note_path.read_text() if arm == "matched" else ""
        results[arm] = control_episode(sim, folder, exp, command, note)
    save(out / "results.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("calibrate", "run", "control"))
    cli.add_argument("out", type=Path)
    cli.add_argument("--task", help="Free-form task for the paper-sample bench in control mode")
    cli.add_argument("--seed", type=int, default=SEED, help="Paper bench layout in control mode")
    args = cli.parse_args()
    folder = args.out.resolve()
    if args.mode == "control":
        if not args.task or not args.task.strip():
            cli.error("control requires --task")
        if folder.exists():
            cli.error("Choose a fresh output directory for control")
        folder.mkdir(parents=True)
        snapshot(
            folder / "plan.json",
            {
                "task": args.task,
                "seed": args.seed,
                "model": "gpt-6.2-astra",
                "prompt": PROMPT,
                "bounds": BOUNDS.tolist(),
                "source_sha256": sha(Path(__file__)),
                "metrics": "Band coverage is a scene diagnostic; interpret custom tasks from the recorded state and replay.",
            },
        )
        control_episode(Table(args.seed), folder, Experiment(folder, 1), args.task, "")
    else:
        (calibration if args.mode == "calibrate" else pilot)(folder)
