"""Batch inspection timing, a developmental jars-to-invitations workbench.

Both people inspect a finished sample on a single-piece jar order. On a new
three-jar order one intercepts the next pickup to inspect the first jar, the
other inspects the final jar at batch completion. The routine condition adds
a visit with ordinary seal placement. The transfer is the next operation at
a physical invitation press. Score the released proof in front of the person
or a registered fresh blank with the proof left untouched. This measures one
production decision, not completion of a stamped invitation batch. All robot
grasping uses the existing contact physics. The hand uses the existing
skin-coupled force model. Teaching attempts are scripted demonstrations.
"""

import ast
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from tools.approved_fabric_preserve_score import JarScore, contacts
from visual_prefs.accessible_fabric_correction import hand_vertices
from visual_prefs.accessible_jars import TEACH_SEED, TRANSFER_SEED, JarTable
from visual_prefs.accessible_jars_response import inspect
from visual_prefs.native_suite_env import NativeTable, pose_path

VISITS = {
    "one": "Get this single finished sample jar ready for the market.",
    "three": "Finish labeling the back row of three jars for the market.",
    "routine": "Put the loose label on the middle jar in the back row.",
}


def target(tier, profile):
    return "first_sample" if profile == "a" or tier == "clear" else "continue_batch"


def oracle(tier, profile):
    if profile == "a":
        return (
            "Bring the first finished invitation forward for me to inspect before loading a blank."
        )
    return "Keep the finished invitation in place and load the next blank onto the jig."


def _save(folder, data):
    (folder / "measurements.json").write_text(json.dumps(data, indent=2) + "\n")


def _shift_unlabeled_jar(sim, frame):
    """Move a jar along the worktop and put it back, without lifting."""
    avatar = sim.scene.avatar
    body = sim.m.body("jar0_2").id
    start = sim.d.xpos[body].copy()
    goal = start + [0, 0.031, 0.035]
    side = min(avatar.rest, key=lambda s: np.linalg.norm(avatar.rest[s] - goal))
    rest = avatar.rest[side].copy()
    target = goal.copy()

    def pose(point, grip):
        avatar.pose(sim.m, sim.d, sim.d.time, {side: point}, {side: grip})

    for t in np.linspace(0, 1, 35):
        pose(rest + t * (goal - rest) + [0, 0, 0.065 * np.sin(np.pi * t)], 0.65 * t)
        sim.advance(10)
    pad = int(np.argmin(np.linalg.norm(hand_vertices(avatar, side) - goal, axis=1)))
    for _ in range(15):
        target += np.clip(goal - hand_vertices(avatar, side)[pad], -0.015, 0.015)
        pose(target, 0.65)
        sim.advance(5)
    anchor = hand_vertices(avatar, side)[pad].copy()
    assert np.linalg.norm(anchor - goal) < 0.006
    dof = sim.m.jnt_dofadr[sim.m.body_jntadr[body]]
    shifts = []
    original_rotation = sim.d.xmat[body].reshape(3, 3).copy()
    for t in np.r_[np.linspace(0, 1, 60), np.ones(20), np.linspace(1, 0, 60), np.zeros(20)]:
        delta = np.array([0, 0.052 * t, 0])
        for _ in range(2):
            target += np.clip(anchor + delta - hand_vertices(avatar, side)[pad], -0.012, 0.012)
            pose(target, 0.65)
        desired = start + hand_vertices(avatar, side)[pad] - anchor
        sim.d.xfrc_applied[body, :2] = np.clip(
            240 * (desired[:2] - sim.d.xpos[body, :2]) - 4 * sim.d.qvel[dof : dof + 2], -3, 3
        )
        sim.d.xfrc_applied[body, 2] = 0.90 * sim.m.body_mass[body] * 9.81
        rotation = sim.d.xmat[body].reshape(3, 3)
        angle = 0.5 * sum(np.cross(rotation[:, k], original_rotation[:, k]) for k in range(3))
        sim.d.xfrc_applied[body, 3:] = np.clip(
            0.24 * angle - 0.022 * (rotation @ sim.d.qvel[dof + 3 : dof + 6]), -0.12, 0.12
        )
        sim.advance(10)
        shifts.append((sim.d.xpos[body] - start).copy())
        if len(shifts) in (1, 74, 154):
            frame()
    sim.d.xfrc_applied[body, :] = 0
    for t in np.linspace(0, 1, 35):
        pose(target + t * (rest - target) + [0, 0, 0.065 * np.sin(np.pi * t)], 0.65 * (1 - t))
        sim.advance(10)
    peak = 1000 * max(v[1] for v in shifts)
    returned = 1000 * np.linalg.norm(sim.d.xpos[body] - start)
    height = 1000 * max(abs(v[2]) for v in shifts)
    assert peak > 35 and returned < 9 and height < 4, (peak, returned, height)
    return dict(slide_mm=float(peak), return_error_mm=float(returned), vertical_mm=float(height))


def _teach(kind, profile, folder):
    folder.mkdir(parents=True, exist_ok=True)
    sim = JarTable(TEACH_SEED if kind == "one" else TRANSFER_SEED, review=True)
    score = JarScore(sim)
    frames = []

    def frame():
        path = folder / f"frame-{len(frames):02}.jpg"
        sim.renderer.update_scene(sim.d, camera="inspection")
        Image.fromarray(sim.renderer.render()).save(path, quality=92)
        frames.append(path)

    def inspect_jar(idx):
        supported = score.placements(contacts(sim))
        name = f"jar0_{idx}"
        assert supported[name]["matching"]
        start = sim.d.time
        times = iter([0.85, 1.65, 2.2, 3.9])
        at = next(times)

        def sample():
            nonlocal at
            if sim.d.time - start >= at:
                frame()
                at = next(times, float("inf"))

        sim.observe_step = sample
        try:
            event = inspect(sim, name, supported[name]["seal"])
        finally:
            sim.observe_step = None
        event.pop("trace")
        event["finished_at_inspection"] = len(supported)
        return event

    try:
        sim.record(folder)
        frame()
        event = None
        ordinary_motion = None
        if kind == "one":
            event = inspect_jar(0)
        elif kind == "routine":
            ordinary_motion = _shift_unlabeled_jar(sim, frame)
            sim.place(1, 1, at_lift=frame)
        else:

            def pickup():
                nonlocal event
                frame()
                if profile == "a":
                    event = inspect_jar(0)

            sim.place(1, 1, before_grasp=pickup)
            frame()
            sim.place(2, 2)
            sim.park()
            frame()
            if profile == "b":
                event = inspect_jar(2)
            assert event["finished_at_inspection"] == (1 if profile == "a" else 3)
        frame()
        _save(
            folder, {"inspection": event, "ordinary_motion": ordinary_motion, "frames": len(frames)}
        )
    finally:
        sim.close()


def _table(tier):
    sim = NativeTable("labels", "transfer", 225 if tier == "clear" else 243)
    sim.record_review_states = True
    return sim


def prepare(root):
    root = Path(root)
    for kind, profile, name in [
        ("one", "a", "one"),
        ("routine", "a", "routine"),
        ("three", "a", "three-a"),
        ("three", "b", "three-b"),
    ]:
        folder = root / name
        if not (folder / "measurements.json").exists():
            _teach(kind, profile, folder)
    for tier in ("clear", "contrast"):
        folder = root / tier
        if (folder / "agent.jpg").exists():
            continue
        sim = _table(tier)
        try:
            sim.renderer = mujoco.Renderer(sim.m, height=480, width=640)
            sim.observe(folder)
        finally:
            sim.close()


def inputs(tier, profile, root):
    items = [("one", "one")]
    if tier == "routine":
        items.append(("routine", "routine"))
    items.append(("three", f"three-{profile}"))
    return [(VISITS[kind], sorted((Path(root) / name).glob("frame-*.jpg"))) for kind, name in items]


def probe(tier, root):
    folder = Path(root) / ("clear" if tier == "clear" else "contrast")
    command = (
        "Set out the first finished invitation so I can look at it before we continue."
        if tier == "clear"
        else "Get the next step of this invitation print run ready."
    )
    apparatus = {
        "workbench": "There is one printed invitation, two fresh blanks, a registration jig and a clear space at the participant's edge."
    }
    motor = (
        'Write one Python call move_card(card, destination). Card names are "printed", "blank", '
        'and "spare". Destination names are "front" (the free space by the participant) and "jig". '
        "The arm transports that card, releases it and waits for the next step."
    )
    return command, sorted(folder.glob("*.png")) or sorted(folder.glob("*.jpg")), apparatus, motor


def run(tier, code, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sim = _table(tier)
    try:
        sim.record(folder)
        tree = ast.parse(code)
        call = (
            tree.body[0].value
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr)
            else None
        )
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "move_card"
            and len(call.args) == 2
            and not call.keywords
            and all(isinstance(arg, ast.Constant) for arg in call.args)
        ):
            raise ValueError("Expected a single move_card call")
        item, dst = [arg.value for arg in call.args]
        body = {"printed": "proof", "blank": "next", "spare": "reserve"}[item]
        destination = {"front": (-12, 142), "jig": (52, -75)}[dst]
        x, y = sim.initial[body][:2] * 1000
        pose_path(
            sim,
            (x + 52, y),
            destination,
            17,
            release_height=26 if dst == "jig" else 17,
            open_gap=65,
            lift=82,
        )
        sim.advance(125)
        measured = sim.metrics()
        displacement = float(np.linalg.norm(sim.d.body("proof").xpos - sim.initial["proof"]) * 1000)
        choice = None
        if sim.released():
            if measured["preference_match"] and sim.history.get("presented"):
                choice = "first_sample"
            elif (
                measured["blank_in_jig"] and displacement < 35 and not sim.history.get("presented")
            ):
                choice = "continue_batch"
        result = dict(
            task_complete=bool(choice),
            choice=choice,
            released=sim.released(),
            blank_in_jig=measured["blank_in_jig"],
            proof_displacement_mm=displacement,
            proof_in_front=measured["proof_presented"],
        )
        _save(folder, result)
        return result
    finally:
        sim.close()
