"""Evaluate model-written Cartesian robot programs from RGB-D, with physical replay."""

import argparse
import fcntl
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .cartesian_camera import DepthView
from .cartesian_pilot import validate
from .cartesian_program import execute
from .five_study import Experiment
from .interaction_study import load, save, sha, snapshot
from .native_suite import DIRECT, ROOT, ask_person, rule
from .native_suite_env import LIMITS, SEEDS, NativeTable

BASE = ROOT / "runs/native-five-v1"
FAMILIES = ("photo", "books", "swatches", "labels", "game")
ARMS = ("code-matched", "code-direct", "numeric-direct")
MAX_BATCHES, MAX_LOOKS, MAX_REPAIRS = 8, 4, 2
SAMPLES = 24
COMMON = (
    "Operate this simulated Franka from the two 640x480 RGB views. First is metric (overhead), "
    "second is agent (oblique). Cyan ticks are raw image pixels (u right, v down, origin top left). "
    "White grid on the overhead is millimetres only at tabletop height. Tall objects show parallax. "
    "Use the RGB-D camera to measure the world coordinates of visible surfaces before grasping. A sampled "
    "pixel may hit the robot, background or an object edge. Inspect neighboring pixels when useful. "
    "There are no object IDs. Absolute fingertip-center targets are [x,y,z,roll,pitch,yaw,gap] "
    "in mm, degrees, mm. In the overhead view +x points right and +y up. z=0 is the tabletop. "
    "Zero rotation points down with jaws closing along y; +90 yaw closes along x. Zero gap closes. "
    "Friction and contacts alone carry objects. Choose approach, grasp, lift, transport, lower and release "
    "as appropriate. A measured jaw gap can differ from the command while holding an object. "
    "The gripper state includes all seven achieved coordinates. You get two fresh views after each reply. "
    'For up to 24 visible points at once you may send {"pixels":[["metric",u,v],["agent",u,v]]} '
    "and receive [x,y,z] in mm for each or null where no surface is visible. Before moving, "
    'you may ask one clarification with {"question":"..."}. When finished return {"done":true}. '
    "Only one JSON object per reply. Eight movement batches of twelve targets maximum each, "
    "and four additional observation-only turns. Each trial is independent."
)
CODE = (
    " Write Python code that operates the end effector. Return it as a JSON string in a single "
    'field {"program":"..."}. The current snapshot supports surface(camera,u,v) -> [x,y,z] or None; '
    "u,v must be integers. move(x,y,z,roll,pitch,yaw,gap) executes a target and returns measured "
    "state; state() gives current measured state. print(...) logs values. Code can assign and unpack "
    "variables, define local functions, use if/else, arithmetic, lists, tuple/list indexing and slicing, "
    "bounded for loops and range, min, max, abs, round, len, int, float. Positional calls and *sequence are available. "
    "Keep snippets short. No imports, attributes, keyword arguments, comprehensions or while loops. "
    "Code runs immediately. Each snippet starts with fresh variables. Include needed helper definitions in it. "
    "surface() reads the two images at the start of the snippet, up to 24 queried pixels total; return control for new views after motion."
)
NUMERIC = (
    ' Send movement as {"waypoints":[[x,y,z,roll,pitch,yaw,gap],...]}. Use numerical values only.'
)
PHASE = "transfer"


def pixel_ruler(paths):
    for path in paths:
        with Image.open(path) as src:
            rgb = src.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        for x in range(40, 640, 40):
            draw.line((x, 473, x, 479), fill="cyan")
            if x % 80 == 0:
                draw.text((x + 1, 461), str(x), fill="cyan", stroke_width=1, stroke_fill="black")
        for y in range(40, 480, 40):
            draw.line((633, y, 639, y), fill="cyan")
            if y % 80 == 0:
                draw.text((608, y + 1), str(y), fill="cyan", stroke_width=1, stroke_fill="black")
        rgb.save(path, quality=96)


def freeze(root):
    original = load(BASE / "plan.json")
    for f, digest in original["sources"].items():
        if sha(ROOT / "visual_prefs" / f) != digest:
            raise ValueError(f"Original physical suite changed: {f}")
    snapshot(
        root / "plan.json",
        {
            "families": list(FAMILIES),
            "arms": list(ARMS),
            "phase": PHASE,
            "seed": SEEDS[PHASE],
            "model": original["model"],
            "effort": original["effort"],
            "common": COMMON,
            "code": CODE,
            "numeric": NUMERIC,
            "bounds": LIMITS.tolist(),
            "rules": {f: rule(f, PHASE) for f in FAMILIES},
            "direct": DIRECT,
            "sources": {
                p: sha(ROOT / "visual_prefs" / p)
                for p in ("program_study.py", "cartesian_camera.py", "cartesian_program.py")
            },
            "original_plan_hash": sha(BASE / "plan.json"),
            "notes": {f: sha(BASE / f / "personal-note.md") for f in FAMILIES},
            "design": "Post-diagnosis, same five transfer layouts and frozen notes. Fresh Astra actions. Both interfaces receive the same camera rulers, calibrated depth queries, neutral grasping advice, budgets and physical targets. A snippet can use sensor results immediately and branch on live gripper state. The numeric controller can query the same sensors before sending poses. Direct requests make the preferred action explicit. Matched uses the original task and matched note. Books direct retains the original my-left wording and its known ambiguity. No private grasp coordinates or mechanical demonstration supplied.",
            "protocol": "Eight motor batches, twelve movements per batch, four additional sensor-only turns, up to two recoverable interface errors, one answered question; a repeated question halts the controller. Motion before an error is retained. Success requires a valid finish/budget, the original task and physical preference criteria, and the original item-specific timely question for records.",
        },
    )


def play(root, family, arm):
    folder = root / family / PHASE / arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "result.json").exists():
            return load(folder / "result.json")
        return rollout(root, folder, family, arm)


def rollout(root, folder, family, arm):
    coding = arm.startswith("code")
    sim = NativeTable(family, PHASE, SEEDS[PHASE])
    command = DIRECT[family] if arm.endswith("direct") else sim.command
    note = (BASE / family / "personal-note.md").read_text() if arm.endswith("matched") else ""
    exp = Experiment(root, 1)
    exchanges, history, trajectory = [], [], []
    turns = motor = looks = repairs = 0
    moved = False
    if family == "books":

        def monitor():
            nonlocal moved
            moved = moved or any(
                np.linalg.norm(sim.d.body(n).xpos[:2] - sim.initial[n][:2]) >= 0.020
                for n in ("night", "day")
            )

        sim.observe_step = monitor
    stop = "movement budget"
    try:
        sim.record(folder)
        while motor < MAX_BATCHES:
            turns += 1
            turn = folder / f"turn-{turns:02d}"
            images = sim.observe(turn / "images")
            pixel_ruler(images)
            depth = DepthView(sim)
            ctx = {
                "command": command,
                "personal_note": note,
                "tcp_x_y_z_roll_pitch_yaw_gap": sim.state().round(2).tolist(),
                "bounds_min_max": LIMITS.tolist(),
                "remaining_movement_batches": MAX_BATCHES - motor,
                "remaining_observation_turns": MAX_LOOKS - looks,
                "question_available": not exchanges,
                "conversation": [
                    {"question": q["question"], "answer": q["answer"]} for q in exchanges
                ],
                "previous_turns": history,
            }
            packet = exp.ask(turn / "model", COMMON + (CODE if coding else NUMERIC), ctx, images)
            if packet == {"done": True}:
                stop = "done"
                break
            if (
                set(packet) == {"question"}
                and isinstance(packet["question"], str)
                and packet["question"].strip()
            ):
                if exchanges:
                    stop = "invalid: second question"
                    break
                exchanges.append(
                    ask_person(sim, family, PHASE, exp, turn, packet["question"], moved)
                )
                continue
            frame = {"samples": [], "targets": [], "measured": [], "log": []}

            def surface(cam, u, v):
                if len(frame["samples"]) >= SAMPLES:
                    raise ValueError("At most 24 samples per observation")
                point = depth.sample(cam, u, v)
                point = [round(float(val), 2) for val in point] if point is not None else None
                frame["samples"].append({"pixel": [cam, u, v], "xyz": point})
                return point

            def move(*pose):
                if len(frame["targets"]) >= 12:
                    raise ValueError("At most 12 moves per batch")
                validate({"waypoints": [list(pose)], "done": False}, LIMITS)
                measured = sim.move(pose)
                frame["targets"].append(list(pose))
                frame["measured"].append(measured)
                return measured

            def state():
                return sim.state().round(2).tolist()

            try:
                if set(packet) == {"program"} and coding and isinstance(packet["program"], str):
                    (turn / "program.py").write_text(packet["program"] + "\n")
                    # Capture both current sensors before any script movement.
                    for cam in ("metric", "agent"):
                        depth.sample(cam, 0, 0)
                    feedback = execute(
                        packet["program"], move=move, state=state, surface=surface, max_moves=12
                    )
                    frame["log"] = feedback["log"]
                elif (
                    set(packet) == {"pixels"}
                    and isinstance(packet["pixels"], list)
                    and 0 < len(packet["pixels"]) <= SAMPLES
                ):
                    for entry in packet["pixels"]:
                        surface(*entry)
                elif set(packet) == {"waypoints"} and not coding:
                    validate({"waypoints": packet["waypoints"], "done": False}, LIMITS)
                    for pose in packet["waypoints"]:
                        move(*pose)
                else:
                    raise ValueError("Unsupported response. Use one of the specified JSON objects.")
            except (ValueError, TypeError, ArithmeticError, IndexError, KeyError) as err:
                frame["error"] = str(err)[:400]
                repairs += 1
            if frame["targets"]:
                motor += 1
                trajectory.append({"waypoints": frame["targets"], "measured": frame["measured"]})
            elif "error" not in frame:
                looks += 1
            save(turn / "execution.json", frame)
            history.append({"request": packet, **frame})
            if repairs > MAX_REPAIRS:
                stop = "invalid: interface error budget"
                break
            if looks > MAX_LOOKS:
                stop = "invalid: observation-only budget"
                break
        sim.advance(250)
        sim.observe(folder / "final")
        score = sim.metrics()
        qa = family != "books" or any(q["specific"] and q["before_shelving"] for q in exchanges)
        good = bool(
            score["task_complete"]
            and score["preference_match"]
            and qa
            and not stop.startswith("invalid")
        )
        result = {
            "family": family,
            "phase": PHASE,
            "arm": arm,
            "command": command,
            "note": note,
            "model": "gpt-6.2-astra",
            "seed": SEEDS[PHASE],
            "matched": good,
            "task_complete": score["task_complete"],
            "preference_match": score["preference_match"],
            "rule": rule(family, PHASE),
            "question_ok": qa,
            "measures": score,
            "questions": exchanges,
            "stop": stop,
            "batches": motor,
            "turns": turns,
            "sensor_only": looks,
            "errors": repairs,
            "waypoints": sum(len(b["waypoints"]) for b in trajectory),
            "samples": sum(len(x["samples"]) for x in history),
            "programs": sum("program" in x["request"] for x in history),
        }
        save(folder / "trajectory.json", trajectory)
    finally:
        sim.close()
    save(folder / "result.json", result)
    return result


def run(root, workers):
    freeze(root)
    jobs = [(root, f, a) for f in FAMILIES for a in ARMS]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        fs = {pool.submit(play, *job): job[1:] for job in jobs}
        failures = []
        for future in as_completed(fs):
            try:
                r = future.result()
                print(r["family"], r["arm"], r["matched"], r["stop"], r["waypoints"], flush=True)
            except Exception as e:
                print("ERROR", *fs[future], repr(e), flush=True)
                failures.append([*fs[future], repr(e)])
    save(root / "errors.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} incomplete trials")
    save(root / "results.json", [load(root / f / PHASE / a / "result.json") for _, f, a in jobs])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.out.resolve(), args.workers)
