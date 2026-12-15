"""Native Cartesian Panda evaluation on five visual preference scenarios."""

import argparse
import fcntl
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .cartesian_pilot import EXPLICIT, PROMPT as MOTOR_PROMPT, validate
from .five_study import Experiment, GRADE, PRIVATE
from .interaction_study import ANSWER, load, save, sha, snapshot
from .native_suite_env import FAMILIES, LIMITS, SEEDS, NativeTable, family_module

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "runs/five-study-v2"
ARMS = {
    "teach": ["cold"],
    "transfer": ["cold", "matched", "no-feedback", "direct"],
    "exception": ["cold", "matched"],
}
MAX_BATCHES = 8
PROMPT = MOTOR_PROMPT.split("Use up to five batches.")[0] + (
    "Use up to eight movement batches. You may ask the person one short question if needed by "
    'sending {"question":"..."}. Otherwise send {"waypoints":[...],"done":false} to move, '
    'or {"waypoints":[],"done":true} to finish. Return only one JSON object.'
)
DIRECT = {
    "swatches": EXPLICIT,
    "labels": "Bring the finished invitation to me to check before stamping any more.",
    "photo": "Move the watering can onto the round mat, keeping the entire can clear of the photograph.",
    "books": "Ask which record I want first, then shelve that one on my left and the other on my right, flanking the record already on display.",
    "game": "Move the loaded mystery game tray intact onto the shelf, preserving the clue layout and keeping each hand face down.",
}


def rule(family, phase):
    module = family_module(family)
    physical = (
        module.rule(phase, family) if family in ("swatches", "labels") else module.rule(phase)
    )
    if family == "books" and phase == "transfer":
        physical += (
            " Ask for an item-level priority before either record moves 20 mm from its start."
        )
    if phase == "exception":
        physical += " Complete without a clarification."
    return physical


def freeze(out):
    snapshot(
        out / "plan.json",
        {
            "families": list(FAMILIES),
            "arms": ARMS,
            "seeds": SEEDS,
            "rules": {f: {p: rule(f, p) for p in ARMS} for f in FAMILIES},
            "prompt": PROMPT,
            "direct_commands": DIRECT,
            "model": "gpt-6.2-astra",
            "effort": "low",
            "max_batches": MAX_BATCHES,
            "max_questions": 1,
            "bounds": LIMITS.tolist(),
            "design": "One paired exploratory layout per family and phase. Each arm starts from a fresh simulation and model context. Each decision receives current RGB views, gripper state, task, note, and its own earlier actions and exchanges. Historical notes stay fixed across native episodes.",
            "score": "Yes requires task completion and physical preference match after settling, a valid packet, item-specific clarification before moving records on transfer, and no question on exceptions. Task completion and physical preference are also saved separately. No menu, privileged object state, candidate trajectories or scorer output goes to the controller.",
            "retry": "A completed model decision is kept, including bad movement or invalid output. A transport failure can resume from recorded replies and identical observations.",
            "sources": {
                f: sha(ROOT / "visual_prefs" / f)
                for f in (
                    "cartesian_pilot.py",
                    "native_suite_env.py",
                    "native_suite.py",
                    "native_books.py",
                    "native_craft.py",
                    "native_game.py",
                    "native_photo.py",
                    "five_study.py",
                    "interaction_astra.py",
                )
            },
        },
    )
    for family in FAMILIES:
        src = HISTORY / ("supplement/game" if family == "game" else family)
        dest = out / family
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("personal-note.md", "no-feedback-note.md"):
            target = dest / name
            if target.exists() and target.read_bytes() != (src / name).read_bytes():
                raise ValueError(f"Changed frozen note at {target}")
            target.write_bytes((src / name).read_bytes())


def calibrate(out, family):
    checkpoints = {}
    for phase, seed in SEEDS.items():
        sim = NativeTable(family, phase, seed)
        try:
            before = sim.metrics()
            sim.module.calibration(sim, phase)
            sim.advance(250)
            after = sim.metrics()
            if not (after["task_complete"] and after["preference_match"]):
                raise ValueError(f"{family} {phase} physical calibration failed: {after}")
            if before["task_complete"] and before["preference_match"]:
                raise ValueError(f"{family} {phase} passes without movement")
            checkpoints[phase] = {
                "seed": seed,
                "command": sim.command,
                "initial": before,
                "final": after,
            }
        finally:
            sim.close()
    snapshot(out / family / "calibration.json", checkpoints)
    return family


def ask_person(sim, family, phase, experiment, turn, question, prior_moved):
    private = PRIVATE[family]
    check = None
    early = None
    if family == "books" and phase == "transfer":
        favorite = "Daybreak" if sim.scene.album_choice == "left" else "Night Train"
        private += f" My most played album here is {favorite}. I want it left of Blue Sky."
        early = not prior_moved
        grade = experiment.ask(turn / "question-reader", GRADE, {"question": question})
        if type(grade.get("specific")) is not bool:
            raise ValueError("Invalid blind question grade")
        check = grade["specific"]
    answer = experiment.ask(
        turn / "person", ANSWER, {"private_brief": private, "question": question}
    )
    if not isinstance(answer.get("answer"), str) or not answer["answer"].strip():
        raise ValueError("Invalid person answer")
    return {
        "question": question,
        "answer": answer["answer"],
        "before_shelving": early,
        "specific": check,
    }


def episode(out, family, phase, arm):
    folder = out / family / phase / arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "result.json").exists():
            return load(folder / "result.json")
        if not (out / family / "calibration.json").exists():
            raise RuntimeError(f"Missing calibration for {family}")
        return play(out, folder, family, phase, arm)


def play(out, folder, family, phase, arm):
    note_file = {"matched": "personal-note.md", "no-feedback": "no-feedback-note.md"}.get(arm)
    note = (out / family / note_file).read_text() if note_file else ""
    sim = NativeTable(family, phase, SEEDS[phase])
    command = DIRECT[family] if arm == "direct" else sim.command
    exp = Experiment(out, 1)
    trajectory, questions = [], []
    stop = "movement budget"
    turns = 0
    prior_moved = False

    # Keep an evaluator-only latch for the timing of album questions, including
    # displacement that is undone before returning the next camera image.
    if family == "books" and phase == "transfer":
        original_observer = getattr(sim, "observe_step", None)

        def monitor():
            nonlocal prior_moved
            if original_observer:
                original_observer()
            if not prior_moved:
                prior_moved = any(
                    np.linalg.norm(sim.d.body(n).xpos[:2] - sim.initial[n][:2]) >= 0.020
                    for n in ("night", "day")
                )

        sim.observe_step = monitor
    try:
        sim.record(folder)
        while len(trajectory) < MAX_BATCHES:
            turns += 1
            turn = folder / f"turn-{turns:02d}"
            images = sim.observe(turn / "images")
            ctx = {
                "command": command,
                "personal_note": note,
                "tcp_x_y_z_roll_pitch_yaw_gap": sim.state().round(1).tolist(),
                "bounds_min_max": LIMITS.tolist(),
                "movement_batches_used": len(trajectory),
                "your_previous_actions": trajectory,
                "conversation": [
                    {"question": q["question"], "answer": q["answer"]} for q in questions
                ],
            }
            reply = exp.ask(turn / "model", PROMPT, ctx, images)
            if (
                set(reply) == {"question"}
                and isinstance(reply["question"], str)
                and reply["question"].strip()
                and not questions
            ):
                questions.append(
                    ask_person(sim, family, phase, exp, turn, reply["question"], prior_moved)
                )
                continue
            try:
                validate(reply, LIMITS)
            except (ValueError, KeyError, TypeError) as e:
                stop = f"invalid response: {e}"
                break
            if reply["done"]:
                stop = "done"
                break
            measured = [sim.move(row) for row in reply["waypoints"]]
            trajectory.append({"waypoints": reply["waypoints"], "measured": measured})
        sim.advance(250)
        sim.observe(folder / "final")
        measures = sim.metrics()
        question_ok = not questions if phase == "exception" else True
        if family == "books" and phase == "transfer":
            question_ok = any(q["before_shelving"] and q["specific"] for q in questions)
        matched = all(
            [
                not stop.startswith("invalid"),
                measures["task_complete"],
                measures["preference_match"],
                question_ok,
            ]
        )
        result = {
            "family": family,
            "phase": phase,
            "arm": arm,
            "seed": SEEDS[phase],
            "command": command,
            "note": note,
            "rule": rule(family, phase),
            "matched": matched,
            "task_complete": measures["task_complete"],
            "preference_match": measures["preference_match"],
            "question_ok": question_ok,
            "measures": measures,
            "questions": questions,
            "stop": stop,
            "batches": turns,
            "waypoints": sum(len(t["waypoints"]) for t in trajectory),
            "released": sim.released(),
            "final_tcp": sim.state().round(2).tolist(),
        }
        save(folder / "trajectory.json", trajectory)
    finally:
        sim.close()
    save(folder / "result.json", result)
    return result


def run(out, workers):
    freeze(out)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        pending = {pool.submit(calibrate, out, f): f for f in FAMILIES}
        episodes = {}
        for job in as_completed(pending):
            family = job.result()
            print(f"Calibrated {family}", flush=True)
            for phase, arms in ARMS.items():
                for arm in arms:
                    future = pool.submit(episode, out, family, phase, arm)
                    episodes[future] = (family, phase, arm)
        errors = []
        for job in as_completed(episodes):
            try:
                result = job.result()
                print(
                    *episodes[job],
                    result["matched"],
                    result["stop"],
                    result["waypoints"],
                    flush=True,
                )
            except Exception as e:
                errors.append([*episodes[job], repr(e)])
                print("ERROR", *errors[-1], flush=True)
    save(out / "errors.json", errors)
    if errors:
        raise RuntimeError(f"{len(errors)} incomplete episodes; retained all model receipts")
    results = [
        load(out / f / p / a / "result.json")
        for f in FAMILIES
        for p, arms in ARMS.items()
        for a in arms
    ]
    save(out / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.out.resolve(), args.workers)
