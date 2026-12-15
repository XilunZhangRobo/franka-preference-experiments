"""Harbor Run mechanics for repeated within-game teaching encounters."""

from pathlib import Path
from random import Random

import mujoco
import numpy as np

from tools.accessible_game_code import PREFIX, PROMPT
from tools.repeated_fabric_game import ask, camera
from visual_prefs.accessible_game import BOARD, OBJECTS, SHIPS, Game
from visual_prefs.cartesian_camera import DepthView
from visual_prefs.cartesian_pilot import START
from visual_prefs.cartesian_program import execute
from visual_prefs.interaction_study import save
from visual_prefs.native_suite_env import pose_path
from visual_prefs.program_study import pixel_ruler

COMMAND = "Put the game away."
SOURCE = Path("runs/accessible-game/code/teach-83-empty")
NOTE = SOURCE.parent / "note.txt"
TRACK = SOURCE / "feedback" / "poses.npz"
SCORING = "board on the green mat, with both boats carried in their initial configuration (12 mm final and 20 mm throughout); compartment packing is a physical completion when both boats are on the two pads"


def opening():
    return Game(83, COMMAND)


def layout(sim, seed):
    rng = Random(seed)
    return dict(
        board=list(BOARD),
        coral=[BOARD[0] - rng.uniform(0.040, 0.054), BOARD[1] + rng.choice([-0.028, 0.028])],
        teal=[BOARD[0] + rng.uniform(0.040, 0.054), BOARD[1] + rng.choice([-0.028, 0.028])],
    )


def pos(target):
    return dict(zip(OBJECTS, [target[k] for k in ("board", "coral", "teal")], strict=True))


def spawn(target):
    sim = opening()
    for n, xy in pos(target).items():
        adr = sim.m.body(n).jntadr[0]
        sim.d.qpos[sim.m.jnt_qposadr[adr] : sim.m.jnt_qposadr[adr] + 2] = xy
    sim.d.qvel[:] = 0
    mujoco.mj_forward(sim.m, sim.d)
    sim.advance(150)
    return sim


def probe(seed):
    sim = spawn(layout(None, seed))
    return sim


def stage(sim, target, folder):
    dest = pos(target)
    log = []
    # Transport the handled board from the previous endpoint and reposition
    # the vessels to their selected stations. The arm uses ordinary contacts.
    sim.carry("board", dest["board"])
    for n in SHIPS:
        b = sim.d.body(n)
        pose_path(
            sim,
            b.xpos[:2] * 1000,
            np.asarray(dest[n]) * 1000,
            (b.xpos[2] - sim.scene.table_z) * 1000 + 14,
            release_height=24,
            open_gap=55,
            lift=115,
        )
        sim.advance(150)
        log.append(dict(object=n, achieved=sim.d.body(n).xpos.tolist()))
    sim.move(START)
    sim.advance(150)
    save(folder / "motion.json", log)


def measure_setup(sim, target):
    err = {
        n: round(float(1000 * np.linalg.norm(sim.d.body(n).xpos[:2] - xy)), 2)
        for n, xy in pos(target).items()
    }
    z = {
        n: round(float(1000 * (sim.d.body(n).xpos[2] - sim.d.body("board").xpos[2])), 2)
        for n in SHIPS
    }
    return dict(
        complete=max(err.values()) < 12 and all(3 <= v <= 15 for v in z.values()),
        error_mm=err,
        boat_above_board_mm=z,
    )


def attempt(sim, folder, note):
    sim.initial_offsets = {n: (sim.d.body(n).xpos - sim.d.body("board").xpos).copy() for n in SHIPS}
    sim.peak_error = 0
    images = sim.observe(folder / "before")
    pixel_ruler(images)
    depth = DepthView(sim)
    for name in ("metric", "agent"):
        depth.sample(name, 0, 0)
    reply = ask(folder / "policy", PROMPT, dict(task=COMMAND, personal_note=note), images)
    log = []

    def move(x, y, z, a, b, c, pad):
        if (
            not all(-250 <= v <= 250 for v in (x, y, a, b))
            or not 16 <= z <= 78
            or not -5 <= c <= 65
            or pad != 0
        ):
            raise ValueError("Outside tabletop carry limits")
        log.append([x, y, z, a, b, c])
        pose_path(sim, (x, y), (a, b), z - 15, release_height=max(3, c + 19), open_gap=55, lift=105)
        return sim.state().tolist()

    source = reply.get("program", "")
    (folder / "program.py").write_text(source)
    try:
        execution = execute(
            PREFIX + source,
            move=move,
            surface=depth.sample,
            state=lambda: sim.state().tolist(),
            max_moves=8,
        )
    except (ValueError, SyntaxError, TypeError, ArithmeticError) as exc:
        execution = {"error": str(exc)}
    sim.advance(150)
    sim.observe(folder / "end")
    s = sim.score()
    # A boat left on the game at its new position still clears the table; a
    # boat stranded on the dinner surface does not.
    board = sim.d.body("board").xpos
    both_clear = all(
        (np.all(np.abs(sim.d.body(n).xpos[:2] - board[:2]) < [0.084, 0.064]))
        or any(
            np.linalg.norm(sim.d.body(n).xpos[:2] - xy) < 0.020
            for xy in ((0.078, 0.085), (0.156, 0.085))
        )
        for n in SHIPS
    )
    return dict(
        **s,
        completed=bool(s["board_on_mat"] and both_clear),
        preference_match=bool(s["board_on_mat"] and s["arrangement_preserved"]),
        moves=log,
        execution=execution,
    )


def correct(sim, score, folder):
    sim.move(START)
    frames = [camera(sim, folder, "before", "agent")]
    board = sim.d.body("board").xpos.copy()
    touched = []
    for n in SHIPS:
        goal = board + sim.initial_offsets[n]
        initial = sim.d.body(n).xpos.copy()
        if np.linalg.norm(goal - initial) < 0.012:
            continue
        side = "left" if initial[0] > 0 else "right"
        rest = sim.scene.avatar.rest[side]
        grip = np.array([0, 0, 0.020])
        joint = sim.m.body(n).jntadr[0]
        adr = sim.m.jnt_qposadr[joint]
        vel = sim.m.jnt_dofadr[joint]
        for a, b, holding in (
            (rest, initial + grip, False),
            (initial + grip, initial + grip + [0, 0, 0.075], True),
            (initial + grip + [0, 0, 0.075], goal + grip + [0, 0, 0.075], True),
            (goal + grip + [0, 0, 0.075], goal + grip, True),
            (goal + grip, rest, False),
        ):
            for u in np.linspace(0, 1, 12):
                hand = a + (b - a) * u * u * (3 - 2 * u)
                sim.scene.avatar.pose(
                    sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.76 if holding else 0.0}
                )
                if holding:
                    sim.d.qpos[adr : adr + 3] = hand - grip
                    sim.d.qvel[vel : vel + 6] = 0
                sim.advance(20)
            frames.append(camera(sim, folder, f"response-{len(frames):02}", "agent"))
        touched.append(n)
    sim.advance(150)
    end = sim.score()
    save(folder / "feedback.json", dict(objects=touched, end=end))
    return frames if touched and max(end["final_errors_mm"]) < 12 else []
