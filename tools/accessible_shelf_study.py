"""Fresh development trials on the accessible shelf fixture. Run from the checkout."""

import argparse
import ast
import json
from pathlib import Path

import numpy as np
from PIL import Image

from visual_prefs.accessible_shelf import SHELF_TOP, SHELF_Y, TABLE, ShelfTable, carry, ramp
from visual_prefs.cartesian_program import execute
from visual_prefs.five_study import Experiment

OUT = Path("runs/accessible_shelf")
LEARNER = """You control a simulated Franka. Read the human's command, personal note if supplied, and camera images. Some images may show what just happened before the command. The final two show the present workspace from overhead and from the robot's oblique camera. Use these observations to decide what to move and where. Return a JSON object with program (plain Python code) and a short account of what you saw that motivated the program. Write the complete manipulation program. You may use lists, for over a list or range, indexing, assignments and numeric arithmetic. transfer(sx,sy,dx,dy,grip_z,yaw,rise) is a generic contact maneuver: at (sx,sy), approach vertically with open jaws, descend to grip_z, squeeze, lift to clearance, traverse to (dx,dy), lower to grip_z+rise, open and retract. Coordinates, height and rise are in mm. It does not identify, snap, center or orient objects. Yaw zero closes along y, 90 along x. From the person's viewpoint, left along this shelf is increasing x. Each object needs a vacant landing spot. Do not use imports or any other robot functions."""
AUDIT = """Review the chronological camera images of the robot's previous shelving task and the person's subsequent actions. Return JSON with observation, interpretation, and note. In the note, write only what this encounter supports about how this person wants the robot to act in future. Distinguish observation from inference, acknowledge uncertainty, and identify the circumstances in which it may matter."""


def save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2) + "\n")


def snap(s, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    s.renderer.update_scene(s.d, camera="agent")
    Image.fromarray(s.renderer.render()).save(p, quality=94)
    return p


def book_exchanges(order_from_left, current_reads):
    """Pair an occupied target slot with a current read outside Matt's left group."""
    boundary = len(current_reads)
    occupied = [book for book in order_from_left[:boundary] if book not in current_reads]
    outside = [book for book in order_from_left[boundary:] if book in current_reads]
    return list(zip(occupied, outside, strict=True))


def actor(s, folder):
    """Scripted participant correction. Free bodies are guided during the human grasp."""
    if s.kind != "books":
        return []
    order = sorted(s.names, key=lambda n: -s.d.body(n).xpos[0])
    exchanges = book_exchanges(order, s.scene.current_reads)
    if not exchanges:
        return []
    # Return the arm to its observation position so its wrist does not hide
    # the hand or the starting slot in the frames the learner receives.
    s.move(s.observation_pose)
    images = [snap(s, folder / "000.jpg")]
    n = 0

    def move_one(name, pos):
        nonlocal n
        body = s.m.body(name)
        addr = s.m.jnt_qposadr[body.jntadr[0]]
        vel = s.m.jnt_dofadr[body.jntadr[0]]
        origin = s.d.body(name).xpos.copy()
        h = s.m.geom("solid_" + name).size[2] * 2
        dest = np.asarray(pos)
        side = "left" if np.mean([origin[0], dest[0]]) >= 0 else "right"
        rest = s.scene.avatar.rest[side]
        for i in range(38):
            t = i / 10
            p = origin.copy()
            p[2] += 0.135 * ramp(t, 0.65, 1.25)
            u = ramp(t, 1.3, 2.25)
            p = (1 - u) * p + u * (dest + [0, 0, 0.135])
            u = ramp(t, 2.3, 2.95)
            p = (1 - u) * p + u * dest
            jaw = p + [0, -0.015, h - 0.009]
            grip = ramp(t, 0, 0.62) * (1 - ramp(t, 3.04, 3.61))
            hand = (1 - grip) * rest + grip * jaw
            s.scene.avatar.pose(s.m, s.d, t, {side: hand}, {side: grip * 0.82})
            if 0.62 < t <= 3.02:
                # Human hand guides this free body through its flight, while other
                # books retain their ordinary contact dynamics.
                for _ in range(5):
                    s.d.qpos[addr : addr + 7] = [*p, 1, 0, 0, 0]
                    s.d.qvel[vel : vel + 6] = 0
                    s.advance(10)
            else:
                s.advance(50)
            if i in (19, 32):
                n += 1
                images.append(snap(s, folder / f"{n:03}.jpg"))

    # Make room on a full shelf with one temporary tabletop placement. The marked
    # book travels directly to its destination and uninvolved titles stay put.
    for displaced, marked in exchanges:
        target_x = s.d.body(displaced).xpos[0]
        origin_x = s.d.body(marked).xpos[0]
        move_one(displaced, [target_x, -0.115, TABLE + 0.0002])
        move_one(marked, [target_x, SHELF_Y, SHELF_TOP + 0.0002])
        move_one(displaced, [origin_x, SHELF_Y, SHELF_TOP + 0.0002])
    return images


def trial(kind, seed, arm, resume=False, detail=False):
    folder = OUT / ("title-detail-diagnostic" if detail else "trials") / f"{kind}-{seed}-{arm}"
    folder.mkdir(parents=True, exist_ok=resume)
    if (folder / "score.json").exists():
        raise FileExistsError("Completed controller trial already recorded")
    s = ShelfTable(kind, seed, detail=detail)
    exp = Experiment(folder, 1)
    try:
        s.record(folder)
        pre = s.prelude(folder / "playback") if kind != "books" else []
        current = s.observe(folder / "before")
        note_path = OUT / "trials/books-203-teach/learned-note.md"
        context = dict(
            command=s.command,
            calibration=dict(
                front_registration_x_mm=np.round(s.scene.slots * 1000).astype(int).tolist(),
                front_registration_y_mm=-174,
                shelf_registration_x_mm=np.round(s.scene.slots * 1000).astype(int).tolist(),
                shelf_registration_y_mm=50,
                shelf_rise_mm=19,
                grasp_reference=(
                    "Upright narrow spines: clamp across thickness at 70 mm, yaw 90."
                    if kind == "books"
                    else "Upright face-out jackets: clamp across thickness at 56 mm, yaw zero."
                ),
            ),
            proprioception=s.state().round(1).tolist(),
        )
        if arm == "matched":
            context["personal_note"] = note_path.read_text()
        extra = []
        instruction = LEARNER
        if detail:
            instruction += " Immediately before the final two overviews are three simultaneous front-camera closeups, presented in increasing world x. In those views horizontal image-right is increasing x, which is the person's left along the shelf."
            for i in range(3):
                s.renderer.update_scene(s.d, camera=f"detail{i}")
                path = folder / "before" / f"detail{i}.jpg"
                Image.fromarray(s.renderer.render()).save(path, quality=95)
                extra.append(path)
        agent = exp.ask(folder / "controller", instruction, context, [*pre, *extra, *current])
        code = agent["program"]
        (folder / "generated.py").write_text(code + "\n")
        tree = ast.parse(code)
        hidden = {"move", "state", "surface"}
        # A local loop variable may share a name with the underlying VM API.
        # Rename these before mapping the single public primitive into that API.
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in hidden
            ):
                raise ValueError("Controller called an unadvertised primitive.")
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        replacements = {}
        for name in hidden:
            replacement = "local_" + name
            while replacement in names:
                replacement = "local_" + replacement
            replacements[name] = replacement
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in hidden:
                node.id = replacements[node.id]
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "transfer"
            ):
                node.func.id = "move"
        motion = []

        def transfer(x, y, u, v, h, angle, rise):
            values = [x, y, u, v, h, angle, rise]
            if (
                not np.isfinite(values).all()
                or not all(-330 <= a <= 330 for a in [x, y, u, v])
                or not 35 <= h <= 125
                or abs(angle) > 180
                or abs(rise) > 40
            ):
                raise ValueError("Requested transfer is outside the apparatus working range")
            carry(s, *values)
            motion.append(values)
            save(folder / "motion.json", motion)
            return s.state().tolist()

        try:
            result = execute(
                ast.unparse(tree), move=transfer, state=lambda: None, surface=lambda *args: None
            )
        except (TypeError, ValueError, ArithmeticError) as exc:
            result = {"error": str(exc)}
        s.advance(150)
        score = s.metrics()
        save(
            folder / "score.json",
            dict(**score, execution=result, transfers=len(motion), time_s=s.d.time),
        )
        views = s.observe(folder / "after")
        if arm == "teach" and score["task_complete"] and not score["preference_match"]:
            pictures = actor(s, folder / "response")
            final = s.metrics()
            save(
                folder / "correction.json",
                dict(metrics=final, frames=len(pictures), end_time_s=s.d.time),
            )
            if not final["preference_match"]:
                raise RuntimeError("Human correction failed its own physical endpoint test")
            if len(pictures) > 17:
                indices = np.linspace(0, len(pictures) - 1, 17).round().astype(int)
                pictures = [pictures[j] for j in indices]
            audit = exp.ask(
                folder / "visual-review",
                AUDIT,
                dict(previous_command=s.command),
                [current[1], views[1], *pictures],
            )
            (folder / "learned-note.md").write_text(audit["note"] + "\n")
    finally:
        s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["books", "records", "shared"])
    p.add_argument("seed", type=int)
    p.add_argument("arm", choices=["teach", "empty", "matched"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--detail", action="store_true", help="Separate front-camera diagnostic.")
    a = p.parse_args()
    trial(a.kind, a.seed, a.arm, a.resume, a.detail)
