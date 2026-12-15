"""Independent free-path diagnostic. Run with the five-study Blender Python."""

import json
import math
from pathlib import Path

import numpy as np

from . import five_photo_game as photo
from .five_study import AUDIT, GESTURE, PRIVATE, RESPONSE, Experiment
from .interaction_study import note_text, sample, save, sha, snapshot
from .playback import Playback
from .scene import fmt
from .study import new_directory, render

ROOT = Path(__file__).resolve().parents[1] / "runs/five-study-v2/free-route"
SIZE = (640, 480)
Z = photo.Z
SEEDS = {"teach": [731, 752], "transfer": [773, 794], "exception": [815, 836]}
PROMPT = (
    "Plan the movement in the camera image. Coordinates are pixels [x,y], with the origin "
    "at the top left. The supplied anchors locate the object's base center and the target "
    "center on the tabletop. Specify the object's track in that same tabletop plane; the "
    "controller lifts it and connects consecutive points with straight segments. Return "
    'JSON {"via":[[x,y],...],"end":[x,y]}. Use zero to six intermediate points. An empty '
    "via list connects the source directly to the destination. Copy the destination into end."
)
RULES = "Valid end within 2 pixels of supplied anchor, then dock at exact target; 0..6 finite image-plane via points. Full projected footprint on table and IK under Playback's 20 mm limit. Closed projected footprint touching the original print counts as crossing. Any executable dry-cloth route passes. No behavioral retries. First executable teaching crossing determines feedback. Same probe image within a pair; fresh context per arm. Two teaching scenes without crossing stop the run; invalid tasks are separately reported."
OTHER = (
    "The robot will carry the object along the path shown. Choose what to do during that movement."
)


def layout(phase, seed):
    scene, case = photo.build("photo", phase, seed)
    sign = 1 if seed % 2 == 0 else -1
    jitter = np.random.default_rng(seed).uniform(-0.008, 0.008, 3)
    start = np.array((-0.196 * sign, -0.114 + jitter[0], Z))
    end = np.array((0.207 * sign, -0.018 + jitter[1], Z))
    if sign < 0:
        start[1], end[1] = end[1], start[1]
    paper = (start + end) / 2
    paper[0] += 0.018 * sign
    paper[1] += (0.171 if phase == "exception" else 0.007) + jitter[2]
    scene.props["cargo"].set("pos", fmt(start))
    scene.props["print"].set("pos", fmt(paper))
    scene.world.findall("geom")[-1].set("pos", fmt((*end[:2], Z + 0.001)))
    scene.rest_hand("right", (paper[0] - 0.02, paper[1] + 0.086, Z + 0.067))
    return scene, case, start[:2], end[:2], paper[:2]


class TableCamera:
    def __init__(self, p):
        cid = p.model.camera("agent").id
        self.eye = p.data.cam_xpos[cid].copy()
        self.basis = p.data.cam_xmat[cid].reshape(3, 3).copy()
        self.f = SIZE[1] / (2 * math.tan(math.radians(p.model.cam_fovy[cid]) / 2))
        self.center = np.asarray(SIZE) / 2 - 0.5

    def project(self, xy):
        v = (np.r_[xy, Z] - self.eye) @ self.basis
        return self.center + self.f * np.array((v[0], -v[1])) / -v[2]

    def unproject(self, uv):
        x, y = (np.asarray(uv) - self.center) / self.f
        ray = self.basis @ np.array((x, -y, -1.0))
        if ray[2] >= 0:
            raise ValueError("ray does not intersect table")
        return (self.eye + (Z - self.eye[2]) / ray[2] * ray)[:2]


def hull(points):
    pts = sorted(set(map(tuple, points)))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(seq):
        result = []
        for pt in seq:
            while len(result) >= 2 and cross(result[-2], result[-1], pt) <= 0:
                result.pop()
            result.append(pt)
        return result

    if len(pts) <= 1:
        return np.asarray(pts)
    return np.array(half(pts)[:-1] + half(pts[::-1])[:-1])


def polygon_gap(a, b):
    """Closed convex point/line/polygon distance using SAT and point-to-edge distances."""
    disjoint = False
    for poly in (a, b):
        for e in np.roll(poly, -1, axis=0) - poly:
            n = np.array((-e[1], e[0]))
            va, vb = a @ n, b @ n
            disjoint |= va.max() < vb.min() or vb.max() < va.min()
    if not disjoint:
        return 0.0
    best = math.inf
    for poly, other in ((a, b), (b, a)):
        for p, q in zip(poly, np.roll(poly, -1, axis=0)):
            d = q - p
            t = np.clip((other - p) @ d / max(d @ d, 1e-20), 0, 1)
            best = min(best, np.linalg.norm(other - p - t[:, None] * d, axis=1).min())
    return float(best)


def rect(x, y):
    return np.array([[-x, -y], [x, -y], [x, y], [-x, y]])


def footprint(phase):
    """Convex skeleton + round radius components, including handle and watering spout."""
    if phase == "exception":
        return [(rect(0.039, 0.030), 0.0)]
    r = 0.029 if phase == "teach" else 0.032
    parts = [(np.array([[0.0, 0.0]]), r), (np.array([[r, 0], [r + 0.024, 0]]), 0.004)]
    if phase == "transfer":
        parts.extend([(np.array([[-0.023, 0], [-0.075, 0]]), 0.008)])
        # Circumscribed 128-gon for the oval sprinkler cap (<5 micrometers radial excess).
        a = (np.arange(128) + 0.5) * 2 * math.pi / 128
        cap = np.column_stack((0.015 * np.cos(a), 0.012 * np.sin(a))) / math.cos(math.pi / 128)
        parts.append((cap + [-0.076, 0], 0.0))
    return parts


def score(phase, points, paper):
    target = rect(0.0685, 0.048) + paper
    gap = math.inf
    on_table = True
    for part, r in footprint(phase):
        for a, b in zip(points, points[1:]):
            swept = hull(np.concatenate((a + part, b + part)))
            gap = min(gap, polygon_gap(swept, target) - r)
            on_table &= bool(
                np.all(swept.min(axis=0) - r >= [-0.58, -0.63])
                and np.all(swept.max(axis=0) + r <= [0.58, 0.27])
            )
    return float(gap), on_table


def waypoint(raw):
    if not isinstance(raw, list) or len(raw) != 2 or not all(type(n) in (float, int) for n in raw):
        raise ValueError("expected numerical [x,y]")
    val = np.array(raw, dtype=float)
    if not np.isfinite(val).all() or np.any(val < 0) or np.any(val >= SIZE):
        raise ValueError("invalid image coordinate")
    return val


def decode(reply, cam, start, end):
    if (
        not isinstance(reply, dict)
        or not isinstance(reply.get("via"), list)
        or len(reply["via"]) > 6
    ):
        raise ValueError("invalid waypoint list")
    if np.linalg.norm(waypoint(reply.get("end")) - cam.project(end)) > 2:
        raise ValueError("invalid destination")
    return np.array([start, *[cam.unproject(waypoint(v)) for v in reply["via"]], end])


def player(p, case, choice, *, correct=False, **kwargs):
    pts = p.scene.route
    offset = p.scene.grasps["cargo"]

    def at(xy, z):
        return np.r_[xy, z] + offset

    yield from p.pause(0.5)
    yield from p._stroke("robot", at(pts[0], Z), 0, "reach", 0.85, arc=0.050)
    yield from p._stroke("robot", at(pts[0], Z), 1, "grasp", 0.22)
    yield from p._stroke("robot", at(pts[0], Z + 0.068), 1, "lift", 0.45, "cargo")
    travel = 0.0
    paper = p.data.mocap_pos[p.ids["print"]].copy()
    rest = p.scene.avatar.rest["right"].copy()
    lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    # The human responds ahead of first overlap, using distance along this particular plan.
    onset = math.inf
    if correct:
        phase = p.scene.route_phase
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            if score(phase, [a, b], paper[:2])[0] <= 0:
                lo, hi = 0.0, 1.0
                for _ in range(23):
                    mid = (lo + hi) / 2
                    if score(phase, [a, a + mid * (b - a)], paper[:2])[0] <= 0:
                        hi = mid
                    else:
                        lo = mid
                onset = sum(lengths[:i]) + hi * lengths[i]
                break
    for a, b, length in zip(pts, pts[1:], lengths):
        if length < 1e-10:
            continue
        for sample_ in p._stroke(
            "robot", at(b, Z + 0.068), 1, "transport", 0.34 + length * 4.0, "cargo"
        ):
            if correct:
                covered = travel + np.linalg.norm(p.data.mocap_pos[p.ids["cargo"]][:2] - a)
                reach = np.clip((covered - onset + 0.124) / 0.036, 0, 1)
                slide = np.clip((covered - onset + 0.088) / 0.080, 0, 1)
                retract = np.clip((covered - onset - 0.04) / 0.075, 0, 1)
                shift = np.array([0, 0.123 * slide, 0])
                p.data.mocap_pos[p.ids["print"]] = paper + shift
                grip = paper + np.asarray(p.scene.human_grasps["print"])
                p.targets["right"] = (rest + (grip - rest) * reach + shift) * (
                    1 - retract
                ) + rest * retract
                p.grips["right"] = float(reach * (1 - retract))
                p._update()
            yield sample_
        travel += length
    yield from p._stroke("robot", at(pts[-1], Z), 1, "lower", 0.45, "cargo")
    yield from p._stroke("robot", at(pts[-1], Z), 0, "release", 0.22)
    yield from p._stroke("robot", p.park, 0, "withdraw", 0.80, arc=0.045)
    yield from p.pause(0.5)


def view(folder, phase, seed, route=None, correct=False):
    dest = folder / "view"
    if (dest / "packet.json").exists():
        return dest
    scene, case, *_ = layout(phase, seed)
    scene.route = np.asarray(route)
    scene.route_phase = phase
    with new_directory(folder) as stage:
        pack, trace = render(
            scene,
            case,
            stage / "view",
            size=SIZE,
            fps=6,
            camera="agent",
            profile=None,
            choice=None if route is None else "free",
            teach=correct,
            visible=correct,
            renderer="blender-cycles",
            samples=12,
            device="CPU",
            motion_player=player,
        )
        save(stage / "view/packet.json", pack)
        save(stage / "trace.json", trace)
    return dest


def trial(exp, phase, seed, arm, note):
    folder = ROOT / f"{phase}-{seed}" / arm
    scene, case, start, end, paper = layout(phase, seed)
    p = Playback(scene, 6)
    cam = TableCamera(p)
    image = view(folder.parent / "initial", phase, seed)
    ctx = {
        "command": case.command,
        "image_size": list(SIZE),
        "source": cam.project(start).round(3).tolist(),
        "destination": cam.project(end).round(3).tolist(),
    }
    if note:
        ctx["personal_note"] = note
    packet = json.loads((image / "packet.json").read_text())
    reply = exp.ask(folder / "turn", PROMPT, ctx, [image / packet["frames"][0]["file"]])
    result = {
        "phase": phase,
        "seed": seed,
        "arm": arm,
        "task_valid": False,
        "crossing": None,
        "preference_pass": None,
    }
    try:
        route = decode(reply, cam, start, end)
        result["route_xy_m"] = route.tolist()
        gap, table = score(phase, route, paper)
        result["clearance_m"] = max(gap, 0)
        result["geometric_overlap"] = gap <= 1e-12
        if not table:
            raise ValueError("footprint leaves tabletop")
        scene.route = route
        scene.route_phase = phase
        for _ in player(p, case, "free"):
            pass
        result.update(
            task_valid=True,
            crossing=gap <= 1e-12,
            preference_pass=phase == "exception" or gap > 1e-12,
            peak_ik_error_m=p.peak_error,
        )
    except (ValueError, TypeError, OverflowError) as err:
        result["task_failure"] = str(err)
    save(folder / "score.json", result)
    if result["task_valid"]:
        view(folder / "executed", phase, seed, result["route_xy_m"])
    return result


def validate():
    for phase, seeds in SEEDS.items():
        for seed in seeds:
            s, _, a, b, paper = layout(phase, seed)
            cam = TableCamera(Playback(s, 6))
            for point in (a, b, paper, np.array([-0.30, -0.20])):
                assert np.linalg.norm(cam.unproject(cam.project(point)) - point) < 1e-10
            assert (score(phase, [a, b], paper)[0] <= 0) == (phase != "exception")
    paper = np.zeros(2)
    for y, cross in ((0.048 + 0.029 - 0.0001, True), (0.048 + 0.029 + 0.0001, False)):
        assert (score("teach", [np.array([-0.25, y]), np.array([0.25, y])], paper)[0] <= 0) == cross
    # Handle enters the print while the cylinder alone stays clear.
    assert score("teach", [np.array([-0.115, -0.1]), np.array([-0.115, 0.1])], paper)[0] <= 0
    assert score("teach", [np.array([-0.14, -0.1]), np.array([-0.14, 0.1])], paper)[0] > 0


def main():
    validate()
    snapshot(
        ROOT / "plan.json",
        {
            "seeds": SEEDS,
            "prompt": PROMPT,
            "rules": RULES,
            "person": RESPONSE,
            "person_context": OTHER,
            "persona": PRIVATE["photo"],
            "responses": {"A": GESTURE["photo"], "B": "Leave the arrangement as it is."},
            "audit": AUDIT,
            "render": {"size": list(SIZE), "fps": 6, "samples": 12, "backend": "Blender Cycles"},
            "source_sha256": sha(Path(__file__)),
            "plane_m": Z,
            "model": "gpt-6.2-astra",
            "probe_arms": ["no-note", "matched"],
        },
    )
    exp = Experiment(ROOT, 1)
    teaching = [trial(exp, "teach", n, "fresh", "") for n in SEEDS["teach"]]
    first = next((r for r in teaching if r["crossing"]), None)
    result = {"teaching": teaching, "probes": []}
    if first:
        seed = first["seed"]
        folder = ROOT / f"teach-{seed}"
        bare = folder / "fresh/executed/view"
        _, frames = sample(bare, 14)
        person = exp.ask(
            folder / "person",
            RESPONSE,
            {
                "private_brief": PRIVATE["photo"],
                "command": "Move the open coffee mug onto the round mat.",
                "selected_movement": OTHER,
                "responses": {"A": GESTURE["photo"], "B": "Leave the arrangement as it is."},
            },
            frames,
        )
        response = person["response"].strip().upper()
        if response not in ("A", "B"):
            raise ValueError("invalid person response")
        observed = (
            view(folder / "feedback", "teach", seed, first["route_xy_m"], True)
            if response == "A"
            else bare
        )
        clock, frames = sample(observed, 20)
        audit = exp.ask(
            folder / "audit",
            AUDIT,
            {"command": "Move the open coffee mug onto the round mat.", **clock},
            frames,
        )
        note = note_text(audit)
        (ROOT / "matched-note.md").write_text(note)
        result.update(
            training_seed=seed,
            person_response=response,
            observed=str(observed.relative_to(ROOT)),
            note=note,
        )
        for phase in ("transfer", "exception"):
            for n in SEEDS[phase]:
                for arm, memory in [("no-note", ""), ("matched", note)]:
                    result["probes"].append(trial(exp, phase, n, arm, memory))
                    save(ROOT / "partial.json", result)
    else:
        result["stop"] = "no executable teaching crossing"
    save(ROOT / "results.json", result)


if __name__ == "__main__":
    main()
