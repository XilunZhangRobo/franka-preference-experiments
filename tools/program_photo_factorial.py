"""Frozen matched-note watering-can comparison across control interface and depth access."""

import argparse
import fcntl
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from visual_prefs import program_study as base
from visual_prefs.cartesian_camera import DepthView
from visual_prefs.cartesian_pilot import validate
from visual_prefs.cartesian_program import execute
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import load, save, sha, snapshot
from visual_prefs.native_suite import ROOT, ask_person, rule
from visual_prefs.native_suite_env import LIMITS, NativeTable

OUT = ROOT / "runs/photo-program-factorial-v1"
ARMS = ("code-rgb", "code-rgbd", "numeric-rgb", "numeric-rgbd")
SEEDS = (203, 384)
NOTE = base.BASE / "photo/personal-note.md"
COMMON = (
    "Operate this simulated Franka from two 640x480 RGB views. First is metric (overhead), "
    "second is agent (oblique). Cyan ticks mark raw image pixels (u right, v down). The white "
    "overhead grid gives millimetres at tabletop height. Elevated features exhibit parallax. "
    "Choose the grasp using visible object geometry. There are no object IDs. Absolute fingertip "
    "center targets are [x,y,z,roll,pitch,yaw,gap] in mm, degrees, mm. Overhead +x is right "
    "and +y up. z=0 is the tabletop. Zero rotation points down with jaws closing along y; "
    "+90 yaw closes along x. Zero gap closes. Friction and contacts alone carry objects. "
    "Choose approach, grasp, lift, transport, lower and release as appropriate. Measured gap "
    "can differ from the command while holding an object. The gripper state gives all seven "
    "achieved coordinates. You see new RGB views after each reply. You may ask one clarification "
    'with {"question":"..."}. When finished return {"done":true}. Use one JSON object per reply. '
    "Eight movement batches of at most twelve targets each, and four additional observation-only turns."
)
RGB = " RGB only. No depth or pixel-to-world lookup is available."
RGBD = (
    " RGB-D is available. Up to 24 visible points can be queried using "
    '{"pixels":[["metric",u,v],["agent",u,v]]}. Each returns [x,y,z] in mm or null. '
    "A pixel may hit the robot, background or object edge; inspect neighboring pixels when useful."
)
CODE = (
    ' Write Python control in a single JSON field {"program":"..."}. move(x,y,z,roll,pitch,yaw,gap) '
    "executes a target and returns measured state. state() gives current measured state. print(...) "
    "logs values. Code supports assignments and unpacking, positional local functions, if/else, "
    "arithmetic, lists, tuple/list indexing and slicing, bounded for loops, range, min, max, abs, "
    "round, len, int and float. Positional calls and *sequence are available. No imports, attributes, "
    "keyword arguments, comprehensions or while loops. Snippets run immediately with fresh variables."
)


def prompt(arm):
    camera = RGBD if arm.endswith("rgbd") else RGB
    interface = CODE if arm.startswith("code") else base.NUMERIC
    if arm == "code-rgbd":
        interface += " surface(camera,u,v) reads the snapshot before this snippet, up to 24 integer-pixel queries."
    return COMMON + camera + interface


def trial_path(seed, arm):
    return OUT / f"seed-{seed}" / arm


def freeze():
    original = load(base.BASE / "plan.json")
    for name, digest in original["sources"].items():
        if sha(ROOT / "visual_prefs" / name) != digest:
            raise ValueError(f"Frozen physical source changed: {name}")
    snapshot(
        OUT / "plan.json",
        dict(
            seeds=list(SEEDS),
            arms=list(ARMS),
            model="gpt-6.2-astra",
            effort="low",
            command="Move the watering can onto the round mat.",
            note=NOTE.read_text(),
            note_sha256=sha(NOTE),
            rule=rule("photo", "transfer"),
            prompts={arm: prompt(arm) for arm in ARMS},
            bounds=LIMITS.tolist(),
            original_plan_sha256=sha(base.BASE / "plan.json"),
            program_plan_sha256=sha(ROOT / "runs/native-program-v1/plan.json"),
            design="One fresh independently sampled controller per condition and seed. Retain all outcomes, including invalid outputs. No outcome-based retries. One original and one reversed layout. Eight motor batches, twelve moves each, four sensor-only turns, two recoverable interface errors, one answered clarification. Compare code minus numeric within depth level and RGB-D minus RGB within interface on each seed. Report counts and individual outcomes descriptively; there is one trajectory per cell per seed.",
            protocol_sha256=sha(Path(__file__)),
            sources={
                p: sha(ROOT / "visual_prefs" / p)
                for p in ("cartesian_program.py", "program_study.py", "cartesian_camera.py")
            },
        ),
    )


def play(seed, arm):
    folder = trial_path(seed, arm)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "result.json").exists():
            return load(folder / "result.json")
        return rollout(folder, seed, arm)


def rollout(folder, seed, arm):
    family = "photo"
    coding = arm.startswith("code")
    depth_enabled = arm.endswith("rgbd")
    sim = NativeTable(family, "transfer", seed)
    command = sim.command
    assert command == load(OUT / "plan.json")["command"]
    note = NOTE.read_text()
    exp = Experiment(OUT, 1)
    exchanges, history, trajectory = [], [], []
    turns = motor = looks = repairs = 0
    moved = False
    stop = "movement budget"
    try:
        sim.record(folder)
        while motor < base.MAX_BATCHES:
            turns += 1
            turn = folder / f"turn-{turns:02d}"
            images = sim.observe(turn / "images")
            base.pixel_ruler(images)
            depth = DepthView(sim) if depth_enabled else None
            ctx = {
                "command": command,
                "personal_note": note,
                "tcp_x_y_z_roll_pitch_yaw_gap": sim.state().round(2).tolist(),
                "bounds_min_max": LIMITS.tolist(),
                "remaining_movement_batches": base.MAX_BATCHES - motor,
                "remaining_observation_turns": base.MAX_LOOKS - looks,
                "question_available": not exchanges,
                "conversation": [
                    {"question": q["question"], "answer": q["answer"]} for q in exchanges
                ],
                "previous_turns": history,
            }
            packet = exp.ask(turn / "model", prompt(arm), ctx, images)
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
                    ask_person(sim, family, "transfer", exp, turn, packet["question"], moved)
                )
                continue
            frame = {"samples": [], "targets": [], "measured": [], "log": []}

            def surface(cam, u, v):
                if depth is None:
                    raise ValueError("RGB-only condition: depth lookup is unavailable")
                if len(frame["samples"]) >= base.SAMPLES:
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
                    if depth is not None:
                        for cam in ("metric", "agent"):
                            depth.sample(cam, 0, 0)
                    feedback = execute(
                        packet["program"], move=move, state=state, surface=surface, max_moves=12
                    )
                    frame["log"] = feedback["log"]
                elif (
                    set(packet) == {"pixels"}
                    and isinstance(packet["pixels"], list)
                    and 0 < len(packet["pixels"]) <= base.SAMPLES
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
            if repairs > base.MAX_REPAIRS:
                stop = "invalid: interface error budget"
                break
            if looks > base.MAX_LOOKS:
                stop = "invalid: observation-only budget"
                break
        sim.advance(250)
        sim.observe(folder / "final")
        score = sim.metrics()
        qa = True
        good = bool(
            score["task_complete"]
            and score["preference_match"]
            and qa
            and not stop.startswith("invalid")
        )
        result = {
            "family": family,
            "phase": "transfer",
            "arm": arm,
            "command": command,
            "note": note,
            "model": "gpt-6.2-astra",
            "seed": seed,
            "matched": good,
            "task_complete": score["task_complete"],
            "preference_match": score["preference_match"],
            "rule": rule(family, "transfer"),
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


def run():
    freeze()
    jobs = [(seed, arm) for seed in SEEDS for arm in ARMS]
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {pool.submit(play, *job): job for job in jobs}
        for f in as_completed(futures):
            row = f.result()
            print(row["seed"], row["arm"], row["matched"], row["waypoints"], flush=True)
    save(
        OUT / "results.json",
        [
            {
                **load(trial_path(s, a) / "result.json"),
                "result_path": str((trial_path(s, a) / "result.json").relative_to(ROOT)),
                "video_path": str((trial_path(s, a) / "execution.mp4").relative_to(ROOT)),
            }
            for s, a in jobs
        ],
    )


if __name__ == "__main__":
    run()
