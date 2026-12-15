"""Six-card comparison tray with physically staged, repeated visual feedback."""

from itertools import permutations
from pathlib import Path

import mujoco
import numpy as np

from tools.accessible_fabric import COMMAND as COMMANDS
from tools.accessible_fabric import INSTRUCTION, parse, score
from tools.repeated_fabric_game import ask, camera
from visual_prefs.accessible_fabric import POSITIONS, SampleTable
from visual_prefs.accessible_fabric_correction import slide
from visual_prefs.interaction_study import save

COMMAND = COMMANDS["teach"]
SOURCE = Path("runs/accessible_fabric/trials/teach-empty")
TRACK = SOURCE / "poses.npz"
NOTE = SOURCE.parents[1] / "teaching-note.md"
SCORING = "Three separately pinched fabric boards on different counter slots with visible faces. All three printed identifiers at most 70 pixels in Matt's camera."
POSITIONS = np.asarray(POSITIONS)


def opening():
    return SampleTable(203)


def layout(sim, seed):
    # Props already in the pickup rows stay put. Permute the remaining cards
    # across vacant slots; the three previews use three distinct cyclic orders.
    order = [None] * 6
    for i in range(6):
        p = sim.d.body(f"sample{i}").xpos[:2]
        distances = np.linalg.norm(POSITIONS - p, axis=1)
        if min(distances) < 0.032:
            order[int(np.argmin(distances))] = i
    free = [i for i, n in enumerate(order) if n is None]
    absent = [i for i in range(6) if i not in order]
    if len(absent) < 2:
        return list(np.random.default_rng(seed).permutation(6).astype(int).tolist())
    perms = list(permutations(absent))
    choice = perms[seed % len(perms)]
    for slot, card in zip(free, choice, strict=True):
        order[slot] = card
    return order


def spawn(target):
    sim = opening()
    for slot, i in enumerate(target):
        joint = sim.m.body(f"sample{i}").jntadr[0]
        adr = sim.m.jnt_qposadr[joint]
        sim.d.qpos[adr : adr + 2] = POSITIONS[slot]
    sim.d.qvel[:] = 0
    mujoco.mj_forward(sim.m, sim.d)
    sim.advance(150)
    return sim


def probe(seed):
    return SampleTable(seed)


def move_card(sim, i, target):
    b = sim.d.body(f"sample{i}")
    # Regrasp the tab and withdraw toward the robot before lifting past a rail.
    x, y, z = 1000 * (sim.d.geom(f"handle{i}").xpos - [0, 0, 0.75])
    angle = 90 + float(np.rad2deg(np.arctan2(b.xmat[3], b.xmat[0])))
    for zz, gap in ((125, 60), (z, 60), (z, 0)):
        sim.move([x, y, zz, 0, 0, angle, gap])
    if b.xpos[1] > 0.069:
        y -= 70
        sim.move([x, y, z + 1, 0, 0, angle, 0])
    sim.move([x, y, 120, 0, 0, angle, 0])
    centre = sim.state()[:2] + target * 1000 - b.xpos[:2] * 1000
    # From the terminal lift measure the vertical offset left by the pinch.
    release_h = sim.state()[2] - (b.xpos[2] - 0.7508) * 1000
    for zz, gap in ((120, 0), (release_h, 0), (release_h, 60), (120, 60)):
        sim.move([*centre, zz, 0, 0, angle, gap])


def stage(sim, target, folder):
    pending = list(enumerate(target))
    moves = []
    # Every transfer is a Franka pinch, including the temporary clear spot
    # used only when a complete cycle of occupied destinations is encountered.
    for _ in range(16):
        positions = [sim.d.body(f"sample{i}").xpos[:2].copy() for i in range(6)]
        pending = [
            (j, i) for j, i in pending if np.linalg.norm(positions[i] - POSITIONS[j]) > 0.012
        ]
        if not pending:
            break
        todo = next(
            (
                (j, i)
                for j, i in pending
                if all(
                    k == i or np.linalg.norm(p - POSITIONS[j]) > 0.070
                    for k, p in enumerate(positions)
                )
            ),
            None,
        )
        if todo:
            j, i = todo
            xy = POSITIONS[j]
        else:
            _, i = pending[0]
            xy = np.array([0.270, -0.16])
        move_card(sim, i, xy)
        moves.append(dict(card=i, goal=xy.tolist(), actual=sim.d.body(f"sample{i}").xpos.tolist()))
    sim.park()
    sim.advance(150)
    save(folder / "motion.json", moves)


def measure_setup(sim, target):
    errors = [
        float(np.linalg.norm(sim.d.body(f"sample{i}").xpos - np.r_[POSITIONS[j], 0.750]) * 1000)
        for j, i in enumerate(target)
    ]
    upright = all(
        sim.d.body(f"sample{i}").xmat[8] > 0.97 and sim.d.body(f"sample{i}").xmat[4] > 0.97
        for i in target
    )
    return dict(complete=bool(max(errors) < 12 and upright), error_mm=errors, upright=bool(upright))


def attempt(sim, folder, note):
    sim.command = COMMAND
    order = sorted(
        range(6),
        key=lambda i: np.argmin(
            np.linalg.norm(POSITIONS - sim.d.body(f"sample{i}").xpos[:2], axis=1)
        ),
    )
    sim.bilateral.clear()
    history = []
    for t in range(4):
        path = folder / f"turn-{t + 1:02}"
        imgs = sim.observe(path / "before")
        reply = ask(
            path / "policy",
            INSTRUCTION,
            dict(command=COMMAND, personal_note=note, previous_turns=history),
            imgs,
        )
        if reply.get("done") is True:
            break
        src = reply.get("program", "")
        (path / "program.py").write_text(src)
        try:
            acts = parse(src)
        except (SyntaxError, ValueError, TypeError) as exc:
            history.append(dict(program=src, feedback=str(exc)))
            continue
        moves = [sim.place_sample(order[i], j, depth) for i, j, depth in acts]
        save(path / "motion.json", moves)
        history.append(dict(program=src, feedback=f"Executed {len(acts)} transport calls."))
    return score(sim.evaluate(folder), "teach")


def correct(sim, initial, folder):
    frames = [camera(sim, folder, "start", "matt")]
    events = []
    for r in initial["rows"]:
        if not r["on_counter"] or r["label_px"] <= 70:
            continue
        marker = sim.d.time

        def watch():
            nonlocal marker
            if sim.d.time - marker >= 0.48:
                frames.append(camera(sim, folder, f"gesture-{len(frames):02}", "matt"))
                marker = sim.d.time

        sim.observe_step = watch
        events.append(slide(sim, r["sample"]))
        sim.observe_step = None
    final = score(sim.evaluate(folder), "teach")
    save(folder / "hand.json", events)
    save(folder / "feedback.json", final)
    frames.append(camera(sim, folder, "end", "matt"))
    if len(frames) > 18:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 18).round().astype(int)]
    return frames if events and any(event["trace"] for event in events) else []
