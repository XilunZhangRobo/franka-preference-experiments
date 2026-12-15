"""Verify native Cartesian trial receipts, paired inputs, video decodes and mechanical replay."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco

from visual_prefs.five_study import GRADE, PRIVATE
from visual_prefs.interaction_study import ANSWER
from visual_prefs.native_suite import DIRECT, PROMPT, rule
from visual_prefs.native_suite_env import FAMILIES, LIMITS, SEEDS, NativeTable


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def verify_receipt(turn, threads):
    source = read(turn / "input.json")
    reply = read(turn / "reply.json")
    matches = []
    for manifest in sorted((turn / "session").glob("*/request.json")):
        req = read(manifest)
        require(
            req["context"] == source["context"] and req["instruction"] == source["instruction"],
            manifest,
        )
        require(
            req["model"] == "gpt-6.2-astra"
            and req["persistent"] is False
            and req["previous_thread_id"] is None,
            manifest,
        )
        prompt = (
            "Use only the supplied images, conversation, and text. Do not use tools. "
            "Reply only with the requested JSON object.\n"
            + req["instruction"]
            + "\n"
            + json.dumps(req["context"], ensure_ascii=False)
        )
        require((manifest.parent / "prompt.txt").read_text() == prompt, manifest)
        recorded = [rec["sha256"] for rec in req["images"]]
        actual = [digest(manifest.parent / rec["file"]) for rec in req["images"]]
        require(actual == recorded == source["hashes"], manifest)
        for result in sorted(manifest.parent.glob("attempt-*/result.json")):
            rec = read(result)
            raw = (result.parent / "reply.txt").read_text().strip()
            parsed = json.loads(raw.removeprefix("```json").removesuffix("```").strip())
            events = [
                json.loads(line)
                for line in (result.parent / "events.jsonl").read_text().splitlines()
                if line.strip()
            ]
            event_threads = [e["thread_id"] for e in events if e.get("type") == "thread.started"]
            messages = [
                e["item"]["text"]
                for e in events
                if e.get("type") == "item.completed"
                and e.get("item", {}).get("type") == "agent_message"
            ]
            require(
                event_threads == [rec["thread_id"]] and messages and messages[-1].strip() == raw,
                result,
            )
            inv = read(result.parent / "argv.json")
            require(
                "--ephemeral" in inv
                and inv[inv.index("-m") + 1] == req["model"]
                and "resume" not in inv,
                result,
            )
            require(
                [inv[i + 1] for i, arg in enumerate(inv) if arg == "-i"]
                == [x["file"] for x in req["images"]],
                result,
            )
            require(rec["reply"] == parsed, result)
            tid = rec["thread_id"]
            require(tid and tid not in threads, f"Thread reused: {tid}")
            threads.add(tid)
            if parsed == reply:
                matches.append(tid)
    require(matches, f"No matching model response: {turn}")
    return source, reply


def decode(path):
    proc = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-threads",
            "1",
            "-f",
            "null",
            "-",
            "-progress",
            "pipe:1",
        ],
        capture_output=True,
        text=True,
    )
    require(proc.returncode == 0, f"{path}: {proc.stderr}")
    frames = [int(line[6:]) for line in proc.stdout.splitlines() if line.startswith("frame=")]
    require(frames and frames[-1] > 0 and "progress=end" in proc.stdout, path)
    return frames[-1]


def valid_waypoints(points):
    require(isinstance(points, list) and len(points) <= 12, "Invalid waypoint count")
    for pose in points:
        require(
            isinstance(pose, list)
            and len(pose) == 7
            and all(type(n) in (int, float) for n in pose),
            "Non-numeric pose",
        )
        v = np.asarray(pose)
        require(
            np.all(np.isfinite(v)) and np.all((LIMITS[:, 0] <= v) & (v <= LIMITS[:, 1])),
            "Out-of-bounds target",
        )


def compare(observed, saved, where):
    """Compare JSON-compatible observations recursively with tight arithmetic tolerance."""
    if isinstance(saved, dict):
        require(isinstance(observed, dict) and set(observed) == set(saved), where)
        for key in saved:
            compare(observed[key], saved[key], f"{where}/{key}")
    elif isinstance(saved, list):
        require(
            isinstance(observed, (tuple, list, np.ndarray)) and len(observed) == len(saved), where
        )
        for i, (a, b) in enumerate(zip(observed, saved)):
            compare(a, b, f"{where}/{i}")
    elif type(saved) in (float, int):
        require(
            np.isclose(observed, saved, atol=1e-6, rtol=1e-8), f"{where}: {observed} versus {saved}"
        )
    else:
        require(observed == saved, f"{where}: {observed!r} versus {saved!r}")


def replay_batch(sim, waypoints, measured, where):
    valid_waypoints(waypoints)
    require(len(waypoints) == len(measured), where)
    for i, (pose, expected_state) in enumerate(zip(waypoints, measured)):
        compare(sim.move(pose), expected_state, f"{where}/target-{i}")


ARMS = {
    "teach": ("cold",),
    "transfer": ("cold", "matched", "no-feedback", "direct"),
    "exception": ("cold", "matched"),
}


def verify_suite(root, families):
    plan = read(root / "plan.json")
    require(
        plan["prompt"] == PROMPT and plan["seeds"] == SEEDS and plan["bounds"] == LIMITS.tolist(),
        "Plan differs from controller",
    )
    require(
        plan["direct_commands"] == DIRECT
        and plan["max_questions"] == 1
        and plan["max_batches"] == 8,
        "Plan differs from intended controls",
    )
    require(
        plan["arms"] == {p: list(a) for p, a in ARMS.items()}
        and plan["families"] == list(FAMILIES),
        "Unexpected trial allocation",
    )
    require(
        plan["rules"] == {f: {p: rule(f, p) for p in ARMS} for f in FAMILIES},
        "Plan scoring criteria differ",
    )
    require(
        set(plan["sources"])
        == {
            "cartesian_pilot.py",
            "native_suite_env.py",
            "native_suite.py",
            "native_books.py",
            "native_craft.py",
            "native_game.py",
            "native_photo.py",
            "five_study.py",
            "interaction_astra.py",
        },
        "Missing frozen source hashes",
    )
    for name, expected in plan["sources"].items():
        require(
            digest(Path(__file__).resolve().parents[1] / "visual_prefs" / name) == expected,
            f"Source changed: {name}",
        )
    threads = set()
    pairs = {}
    calls = trials = total_targets = total_questions = regenerated = 0
    expected_frames = {}
    raster_differences = {}
    notes_dir = Path(__file__).resolve().parents[1] / "runs" / "five-study-v2"
    for family in families:
        folder = root / family
        old = notes_dir / ("supplement/game" if family == "game" else family)
        notes = {}
        for arm, name in (("matched", "personal-note.md"), ("no-feedback", "no-feedback-note.md")):
            require(digest(folder / name) == digest(old / name), folder / name)
            notes[arm] = (folder / name).read_text()
        for phase, arms in ARMS.items():
            for arm in arms:
                trial = folder / phase / arm
                try:
                    n, k, q, images, frames, differences = verify_trial(
                        trial, family, phase, arm, notes.get(arm, ""), threads, pairs
                    )
                except Exception as exc:
                    raise ValueError(f"{trial}: {exc}") from exc
                trials += 1
                calls += n
                total_targets += k
                total_questions += q
                regenerated += images
                raster_differences.update(
                    {str(path.relative_to(root)): stats for path, stats in differences.items()}
                )
                expected_frames[str((trial / "execution.mp4").relative_to(root))] = frames
        cal = read(folder / "calibration.json")
        for phase, seed in SEEDS.items():
            require(
                cal[phase]["seed"] == seed
                and all(cal[phase]["final"][key] for key in ("task_complete", "preference_match"))
                and not all(
                    cal[phase]["initial"][key] for key in ("task_complete", "preference_match")
                ),
                f"Invalid calibration: {family}/{phase}",
            )
        expected = {
            folder / phase / arm / "result.json" for phase, arms in ARMS.items() for arm in arms
        }
        require(set(folder.glob("*/*/result.json")) == expected, f"Unexpected trial: {folder}")
    videos = sorted({v for family in families for v in (root / family).rglob("*.mp4")})
    if len(families) == len(FAMILIES):
        require(read(root / "errors.json") == [], "Reported incomplete episodes")
        expected_results = [
            read(root / f / p / a / "result.json")
            for f in FAMILIES
            for p, arms in ARMS.items()
            for a in arms
        ]
        require(
            expected_results == read(root / "results.json"), "Aggregate differs from trial results"
        )
        videos = sorted(root.rglob("*.mp4"))
    frame_counts = {str(v.relative_to(root)): decode(v) for v in videos}
    for clip, frames in expected_frames.items():
        require(frame_counts[clip] == frames, f"Unexpected execution length: {clip}")
    return dict(
        plan_sha256=digest(root / "plan.json"),
        verifier_sha256=digest(Path(__file__)),
        verified_trials=trials,
        verified_model_turns=calls,
        unique_receipt_threads=len(threads),
        compared_layouts=len(pairs),
        replayed_waypoints=total_targets,
        verified_questions=total_questions,
        regenerated_camera_images=regenerated,
        byte_identical_regenerations=regenerated - len(raster_differences),
        raster_differences=raster_differences,
        decoded_videos=len(videos),
        decoded_frames=sum(frame_counts.values()),
        video_frames=frame_counts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--family",
        choices=FAMILIES,
        help="Check one completed family without writing the suite verdict",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    report = verify_suite(root, [args.family] if args.family else FAMILIES)
    if not args.family:
        require(report["verified_trials"] == 35, "Missing planned trials")
        tmp = root / ".verification.tmp"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(root / "verification.json")
    print(json.dumps(report, indent=2))


def check_camera_replay(sim, directory):
    """Record tiny EGL/JPEG rounding differences separately from exact delivered hashes."""
    differences = {}
    with TemporaryDirectory() as tmp:
        for rec in sim.observe(Path(tmp)):
            expected = directory / rec.name
            if digest(rec) == digest(expected):
                continue
            with Image.open(expected) as left, Image.open(rec) as right:
                delta = np.abs(np.array(left, dtype=np.int16) - np.array(right, dtype=np.int16))
            avg, peak = float(delta.mean()), int(delta.max())
            rms = float(np.sqrt(np.mean(delta.astype(float) ** 2)))
            require(
                avg <= 0.01 and rms <= 0.1,
                f"Replay camera mismatch at {expected}: MAE {avg}, maximum {peak}",
            )
            differences[expected] = {
                "mean_absolute_difference_8bit": avg,
                "maximum_difference_8bit": peak,
                "rms_difference_8bit": rms,
            }
    return differences


def verify_trial(folder, family, phase, arm, note, threads, pairs):
    result = read(folder / "result.json")
    trace = read(folder / "trajectory.json")
    require(result["seed"] == SEEDS[phase] and result["note"] == note, "Wrong seed or note")
    turns = sorted(folder.glob("turn-*/model/input.json"))
    require(len(turns) == result["batches"] and turns, "Wrong batch count")
    require((folder / "execution.mp4").is_file(), "Missing execution")
    require(
        all((folder / "final" / (cam + ".jpg")).is_file() for cam in ("agent", "metric")),
        "Missing final images",
    )
    sim = NativeTable(family, phase, result["seed"])
    try:
        differences = {}
        sim.renderer = mujoco.Renderer(sim.m, height=480, width=640)
        expected_command = DIRECT[family] if arm == "direct" else sim.command
        require(
            result["command"] == expected_command and result["rule"] == rule(family, phase),
            "Incorrect task command or rule",
        )
        require(
            (result["family"], result["phase"], result["arm"]) == (family, phase, arm),
            "Trial identity mismatch",
        )
        record_trial = family == "books" and phase == "transfer"
        crossed = False
        if record_trial:
            observer = getattr(sim, "observe_step", None)

            def latch():
                nonlocal crossed
                if observer:
                    observer()
                crossed |= any(
                    np.linalg.norm(sim.d.body(n).xpos[:2] - sim.initial[n][:2]) >= 0.020
                    for n in ("day", "night")
                )

            sim.observe_step = latch
        stop = "movement budget"
        turn_receipts = set()
        prior = []
        questions = []
        calls = 0
        for i, path in enumerate(turns, 1):
            turn = path.parent.parent
            require(turn.name == f"turn-{i:02}", turn)
            source, reply = verify_receipt(path.parent, threads)
            calls += 1
            turn_receipts.add(path)
            ctx = source["context"]
            keys = {
                "command",
                "personal_note",
                "tcp_x_y_z_roll_pitch_yaw_gap",
                "bounds_min_max",
                "movement_batches_used",
                "your_previous_actions",
                "conversation",
            }
            require(
                set(ctx) == keys and source["instruction"] == PROMPT,
                "Unexpected policy-visible information",
            )
            require(
                ctx["movement_batches_used"] == len(prior) < 8
                and ctx["conversation"]
                == [{"question": q["question"], "answer": q["answer"]} for q in questions],
                "Incorrect conversation or movement budget",
            )
            require(ctx["personal_note"] == note and ctx["command"] == result["command"], path)
            compare(sim.state().round(1).tolist(), ctx["tcp_x_y_z_roll_pitch_yaw_gap"], path)
            require(
                source["hashes"]
                == [digest(turn / "images" / (cam + ".jpg")) for cam in ("metric", "agent")],
                path,
            )
            differences.update(check_camera_replay(sim, turn / "images"))
            if i == 1:
                invariant = (
                    sim.d.qpos.tolist(),
                    sim.d.qvel.tolist(),
                    source["hashes"],
                    ctx["tcp_x_y_z_roll_pitch_yaw_gap"],
                    source["instruction"],
                    ctx["bounds_min_max"],
                )
                require(
                    pairs.setdefault((family, phase), invariant) == invariant, "Unpaired first turn"
                )
            require(
                ctx["bounds_min_max"] == LIMITS.tolist() and ctx["your_previous_actions"] == prior,
                path,
            )
            if (
                set(reply) == {"question"}
                and isinstance(reply["question"], str)
                and reply["question"].strip()
                and not questions
            ):
                asked = reply["question"]
                answer_input, answer = verify_receipt(turn / "person", threads)
                turn_receipts.add(turn / "person/input.json")
                calls += 1
                private = PRIVATE[family]
                question = {
                    "question": asked,
                    "answer": answer["answer"],
                    "before_shelving": None,
                    "specific": None,
                }
                if record_trial:
                    favorite = "Daybreak" if sim.scene.album_choice == "left" else "Night Train"
                    private += (
                        f" My most played album here is {favorite}. I want it left of Blue Sky."
                    )
                    grade_input, grade = verify_receipt(turn / "question-reader", threads)
                    turn_receipts.add(turn / "question-reader/input.json")
                    calls += 1
                    require(
                        grade_input
                        == {"context": {"question": asked}, "instruction": GRADE, "hashes": []}
                        and type(grade["specific"]) is bool,
                        "Blind grading discrepancy",
                    )
                    question.update(before_shelving=not crossed, specific=grade["specific"])
                require(
                    isinstance(answer["answer"], str)
                    and answer["answer"].strip()
                    and answer_input
                    == {
                        "instruction": ANSWER,
                        "context": {"private_brief": private, "question": asked},
                        "hashes": [],
                    },
                    "Invalid person receipt",
                )
                questions.append(question)
                continue
            try:
                require(
                    set(reply) == {"waypoints", "done"} and type(reply["done"]) is bool,
                    "Invalid decision",
                )
                valid_waypoints(reply["waypoints"])
                require(bool(reply["waypoints"]) != reply["done"], "Invalid stop/move pair")
            except ValueError:
                require(
                    i == len(turns) and result["stop"].startswith("invalid response:"),
                    "Invalid decision incorrectly accepted",
                )
                stop = result["stop"]
                break
            if reply["done"]:
                require(i == len(turns), "Execution after stop")
                stop = "done"
                break
            points = reply["waypoints"]
            batch = trace[len(prior)]
            require(points == batch["waypoints"], "Model movements differ from executed movements")
            replay_batch(sim, points, batch["measured"], turn)
            prior.append(batch)
        if stop == "movement budget":
            require(len(prior) == 8, "Stopped before reaching budget")
        require(
            stop == result["stop"] and turn_receipts == set(folder.glob("turn-*/*/input.json")),
            "Stop or extra receipt mismatch",
        )
        require(
            prior == trace and questions == result["questions"],
            "Unaccounted movements or questions",
        )
        n = sum(len(item["waypoints"]) for item in prior)
        require(n == result["waypoints"], "Incorrect waypoint count")
        sim.advance(250)
        differences.update(check_camera_replay(sim, folder / "final"))
        measures = sim.metrics()
        compare(measures, result["measures"], "settled metrics")
        require(
            measures["task_complete"] == result["task_complete"]
            and measures["preference_match"] == result["preference_match"],
            "Mismatched subtotals",
        )
        ok = not questions if phase == "exception" else True
        if record_trial:
            ok = any(q["before_shelving"] and q["specific"] for q in questions)
        matched = all(
            (
                not stop.startswith("invalid"),
                measures["task_complete"],
                measures["preference_match"],
                ok,
            )
        )
        require(
            ok == result["question_ok"]
            and matched == result["matched"]
            and result["released"] == sim.released(),
            "Question, release, or final grade differs",
        )
        compare(sim.state().round(2), result["final_tcp"], "final TCP")
        return calls, n, len(questions), 2 * (len(turns) + 1), 1 + sim.ticks // 50, differences
    finally:
        sim.close()


if __name__ == "__main__":
    main()
