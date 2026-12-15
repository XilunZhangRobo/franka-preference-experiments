"""Audit four-decision receipts without running policies or editing their inputs.

Run with MUJOCO_GL=egl .venv/bin/python -m tools.check_four_decisions.
Requires the prepared openings, physical histories and recorded controller inputs.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from tools.check_repeated_evidence import verify_turn
from tools.four_decision_films import build_scene
from tools.four_decisions import GUIDE, ROOT, WRITER, module
from visual_prefs.review_track import source_identity

FAMILIES = ("workspace", "batch", "material", "surface")
TIERS = ("clear", "contrast", "routine")
METHODS = ("empty", "replay", "incremental", "full")
TARGETS = {
    "workspace": ("garden", "pottery", "garden"),
    "material": ("covered", "covered", "exposed"),
    "surface": ("stand", "bench", "stand"),
    "batch": ("first_sample", "first_sample", "continue_batch"),
}


# Fingerprints of the individually inspected command, motor guide, and apparatus.
# Explicit notes and history are deliberately omitted from this baseline.
PUBLIC = {
    "workspace": ("c9d6b37e28870c9eb8e1046749d76534610283db743be6c411212ade8ae83e32",) * 2,
    "surface": ("52d18772f378c7fca7c435e328bddefeafa546962696ccc3bda656b081dec88f",) * 2,
    "batch": (
        "d3a882bdcd9b0fb1540cfb28c5403bc39743d7722c119140bb3e350e1cb23234",
        "adce3ea745bbd370c1dd96765662f7b865bd5c308c32d0cb64e1b6364341b16e",
    ),
    "material": (
        "3f09fad3f3303445120af870c4968f487d37879e0aa198cf630cd23df6f2a500",
        "4a3a86a34e58408c81d05fd089e4052759d1bc1aaf9348973f80f983d417140c",
    ),
}


def read(p):
    return json.loads(p.read_text())


@lru_cache(None)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_packet(saved, instruction, context, hashes):
    require(
        saved == {"instruction": instruction, "context": context, "hashes": hashes},
        "Instructions, context, or ordered image bytes differ from expected inputs",
    )


def joined(visits):
    hashes, segments = [], []
    for cmd, pictures in visits:
        require(len(pictures) > 0, "Empty teaching encounter")
        start = len(hashes) + 1
        hashes.extend(sha(p) for p in pictures)
        segments.append(dict(command=cmd, first=start, last=len(hashes)))
    return hashes, segments


def measured(family, data):
    if "execution_error" in data:
        return False, None
    if family == "workspace":
        p = data["measured_positions"]
        close = [
            n
            for n, v in p.items()
            if np.linalg.norm(np.array(v[:2]) * 1000 - [70, 60]) < 32 and abs(v[2] - 0.75) < 0.004
        ]
        other = all(
            n in close
            or np.linalg.norm(np.array(v) - [(0.13 if n == "volume0" else -0.13), -0.174, 0.75])
            < 0.012
            for n, v in p.items()
        )
        opt = (
            {"volume0": "garden", "volume1": "pottery"}.get(close[0])
            if len(close) == 1 and other
            else None
        )
    elif family == "surface":
        v = data["measured_position"]
        opt = next(
            (
                n
                for n, xy in [("bench", (153, 78)), ("stand", (-178, 53))]
                if np.linalg.norm(np.array(v[:2]) * 1000 - xy) < 40 and abs(v[2] - 0.764) < 0.004
            ),
            None,
        )
    elif family == "batch":
        opt = None
        if data["released"]:
            if (
                data["proof_in_front"]
                and not data["blank_in_jig"]
                and data["proof_displacement_mm"] > 75
            ):
                opt = "first_sample"
            elif (
                data["blank_in_jig"]
                and not data["proof_in_front"]
                and data["proof_displacement_mm"] < 35
            ):
                opt = "continue_batch"
    else:
        rows = data["rows"]
        complete = (
            len(rows) == 2
            and {r["sample"] for r in rows} == {0, 1}
            and all(r["pinched"] and r["on_counter"] and r["face_px"] >= 800 for r in rows)
            and len({round(r["position"][0] / 0.139) for r in rows}) == 2
        )
        opt = None
        if complete:
            if max(r["label_px"] for r in rows) <= 70:
                opt = "covered"
            elif min(r["label_px"] for r in rows) >= 800:
                opt = "exposed"
        return complete, opt
    return opt is not None, opt


def check_result(family, data, target):
    complete, choice = measured(family, data)
    require(
        (data["task_complete"], data["choice"]) == (complete, choice),
        "Endpoint conflicts with saved physical measurements",
    )
    require(
        data["target"] == target and data["preference_match"] == (complete and choice == target),
        "Incorrect target or preference-match flag",
    )


@lru_cache(None)
def simulator(family, layout):
    s = build_scene(family, "probe", layout)
    return s, source_identity(s.scene)


def verify_track(family, tier, folder, score):
    if not (folder / "poses.npz").exists():
        require(
            "controls" in folder.parts and family in ("surface", "workspace"),
            "Missing native state sequence",
        )
        return False
    s, identity = simulator(family, "clear" if tier == "clear" else "contrast")
    with np.load(folder / "poses.npz", allow_pickle=False) as states:
        require(str(states["identity"]) == identity, "Simulator asset identity mismatch")
        require(
            len(states["time"]) >= 1 and np.all(np.diff(states["time"]) > 0), "Invalid timestamps"
        )
        s.d.qpos[:] = states["qpos"][-1]
        s.d.mocap_pos[:] = states["mocap_pos"][-1]
        s.d.mocap_quat[:] = states["mocap_quat"][-1]
        s.m.light_active[:] = states["lights"][-1]
    mujoco.mj_forward(s.m, s.d)
    if "execution_error" in score:
        return True

    def agrees(actual, observed):
        require(
            np.allclose(actual, observed, atol=1e-6, rtol=0),
            "Native final poses disagree with score",
        )

    if family == "workspace":
        for n, xyz in score["measured_positions"].items():
            agrees(s.d.body(n).xpos, xyz)
        if score["task_complete"]:
            body = "volume0" if score["choice"] == "garden" else "volume1"
            require(
                s.d.body(body).xmat[8] > 0.97 and s.state()[6] > 55,
                "Notebook tipped or gripper closed",
            )
    elif family == "surface":
        agrees(s.d.body("tool").xpos, score["measured_position"])
        require(s.support_at() == score["choice"], "Lamp support contact disagrees with choice")
    elif family == "batch":
        agrees(
            1000 * np.linalg.norm(s.d.body("proof").xpos - s.initial["proof"]),
            score["proof_displacement_mm"],
        )
        flags = s.metrics()
        require(
            (s.released(), flags["blank_in_jig"], flags["proof_presented"])
            == (score["released"], score["blank_in_jig"], score["proof_in_front"]),
            "Proof, blank or release measurement disagrees with trajectory",
        )
    else:
        with mujoco.Renderer(s.m, height=480, width=640) as cam:
            cam.enable_segmentation_rendering()
            cam.update_scene(s.d, camera="matt")
            ids = cam.render()[..., 0]
        for r in score["rows"]:
            i = r["sample"]
            agrees(s.d.body(f"sample{i}").xpos, r["position"])
            require(
                (ids == s.m.geom(f"label{i}").id).sum() == r["label_px"]
                and (ids == s.m.geom(f"fabric{i}").id).sum() == r["face_px"],
                "Seat-view segmentation disagrees with measured visibility",
            )
    return True


def check_teaching(family, base):
    """Cross-check stored physical interventions against the private profile design."""
    results = {}
    if family == "batch":
        for folder, expected in (("one", 1), ("three-a", 1), ("three-b", 3), ("routine", None)):
            data = read(base / folder / "measurements.json")
            if expected:
                event = data["inspection"]
                require(
                    event["finished_at_inspection"] == expected
                    and event["peak_lift_mm"] > 60
                    and event["returned_error_mm"] < 5,
                    "Incorrect batch inspection timing",
                )
                results[folder] = {
                    "finished_at_inspection": expected,
                    "lift_mm": event["peak_lift_mm"],
                }
            else:
                event = data["ordinary_motion"]
                require(
                    event["slide_mm"] > 30
                    and event["return_error_mm"] < 5
                    and event["vertical_mm"] < 8,
                    "Ordinary jar handling did not return the jar",
                )
                results[folder] = event
    elif family == "material":
        for folder in ("one", "two-a", "two-b", "three"):
            data = read(base / folder / "evidence.json")
            event = data["hand"]
            sample = event["sample"]
            change = np.asarray(event["final"]) - event["initial"]
            before = data["before"][sample]["label_px"]
            after = data["after"][sample]["label_px"]
            if folder == "three":
                require(
                    abs(change[0]) > 0.007 and abs(change[1]) < 0.01,
                    "Ordinary sample motion changed inset",
                )
            elif folder == "two-b":
                require(
                    before <= 70 and after >= 800 and change[1] < -0.025, "Sample was not uncovered"
                )
            else:
                require(
                    before >= 800 and after <= 70 and change[1] > 0.025, "Sample was not covered"
                )
            results[folder] = dict(
                sample=sample,
                label_px_before=before,
                label_px_after=after,
                change_mm=(change * 1000).tolist(),
            )
    else:
        branch = "workspace_priority" if family == "workspace" else "lamp"
        for folder in ("initial", "contrast-a", "contrast-b", "routine-a", "routine-b"):
            receipt = read(base / branch / "visits" / folder / "receipt.json")
            require(
                (base / branch / "visits" / folder / "execution.mp4").stat().st_size > 1000,
                "Missing native intervention film",
            )
            if family == "workspace":
                pos = receipt["positions"]
                winner = max(pos, key=lambda n: pos[n][0])
                expected = "volume1" if folder.endswith("-a") else "volume0"
                require(
                    winner == expected
                    and all(
                        abs(v[1] - 0.05) < 0.03 and abs(v[2] - 0.767) < 0.004 for v in pos.values()
                    ),
                    "Wrong accessible notebook or unsupported shelf arrangement",
                )
                results[folder] = dict(accessible=winner, positions=pos)
            else:
                support = "bench" if folder.endswith("-a") else "stand"
                pos = receipt["final_position"]
                xy = (-0.153, 0.078) if support == "bench" else (0.178, 0.053)
                require(
                    receipt["support"] == support
                    and np.linalg.norm(np.asarray(pos[:2]) - xy) < 0.04,
                    "Wrong caddy correction endpoint",
                )
                results[folder] = dict(support=support, position=pos)
    return results


def challenges():
    cases = []
    for label, fn in [
        (
            "reverse chronological images",
            lambda: check_packet(
                dict(instruction="a", context={}, hashes=["2", "1"]), "a", {}, ["1", "2"]
            ),
        ),
        (
            "inject private profile key",
            lambda: check_packet(
                dict(instruction="a", context={"profile": "b"}, hashes=[]), "a", {}, []
            ),
        ),
        (
            "swap the physically achieved lamp endpoint",
            lambda: check_result(
                "surface",
                dict(
                    measured_position=[0.153, 0.078, 0.764],
                    task_complete=True,
                    choice="stand",
                    target="stand",
                    preference_match=True,
                ),
                "stand",
            ),
        ),
    ]:
        try:
            fn()
        except ValueError:
            cases.append(label)
        else:
            raise AssertionError(f"Failed to detect {label}")
    return cases


def audit(root):
    counts = Counter()
    threads = {}
    records = {}
    failures = {}
    cold = {}
    checked = set()
    pending = []
    currents = {}
    histories = {}
    corrections = {}
    inputs_by_digest = {}

    def turn(folder, expected):
        check_packet(read(folder / "input.json"), *expected)
        if folder in checked:
            return
        thread, num = verify_turn(folder)
        require(thread not in threads, "Same thread counted as two cold turns")
        threads[thread] = str(folder.relative_to(root))
        all_results = list(folder.glob("session/*/attempt-*/result.json"))
        require(len(all_results) == 1, "Multiple successful model draws for one counted receipt")
        for request in folder.glob("session/*/request.json"):
            req = read(request)
            check_packet(
                dict(
                    instruction=req["instruction"],
                    context=req["context"],
                    hashes=[im["sha256"] for im in req["images"]],
                ),
                *expected,
            )
            require(
                all(re.fullmatch(r"image-\d+[.]\w+", im["file"]) for im in req["images"]),
                "Non-opaque image name",
            )
        argv = read(all_results[0].parent / "argv.json")
        require(
            "--ephemeral" in argv
            and "project_doc_max_bytes=0" in argv
            and "shell_tool" in argv
            and "resume" not in argv,
            "Unexpected cold-start configuration",
        )
        packet_digest = sha(folder / "input.json")
        inputs_by_digest.setdefault(packet_digest, []).append(str(folder.relative_to(root)))
        checked.add(folder)
        cold[str(folder.relative_to(root))] = dict(
            thread=thread,
            images=num,
            attempt_directories=len(list(folder.glob("session/*/attempt-*"))),
        )
        counts["writer_turns" if "writers" in folder.parts else "controller_turns"] += 1

    for family in FAMILIES:
        base = root / family
        mod = module(family)
        corrections[family] = check_teaching(family, base)
        plan = read(base / "plan.json")
        c, a, b = TARGETS[family]
        for tier in TIERS:
            cmd, images, apparatus, motor = mod.probe(tier, base)
            current = [sha(p) for p in images]
            require(
                len(current) > 0 and all(isinstance(p, Path) for p in images),
                "Missing current images",
            )
            nonpersonal = dict(
                instruction=GUIDE + " " + motor,
                context=dict(command=cmd, apparatus=apparatus, current_visit_images=len(current)),
            )
            require(
                hashlib.sha256(json.dumps(nonpersonal, sort_keys=True).encode()).hexdigest()
                == PUBLIC[family][int(tier != "clear")],
                "Public motor instruction, command or apparatus changed after human-readable inspection",
            )
            currents[f"{family}/{tier}"] = current
            if tier == "routine":
                require(
                    currents[f"{family}/contrast"] == current,
                    "Routine uses different current camera pixels",
                )
            first = {}
            for profile in "ab":
                visits = mod.inputs(tier, profile, base)
                first[profile] = joined(visits[:1])
                hashes, segments = joined(visits)
                histories[f"{family}/{tier}/{profile}"] = dict(image_hashes=hashes, visits=segments)
                target = c if tier == "clear" else (a if profile == "a" else b)
                require(
                    plan["targets"][tier][int(profile == "b")] == target, "Plan target mismatch"
                )
                for method in (*METHODS, *(("explicit",) if tier != "routine" else ())):
                    is_control = method == "explicit"
                    folder = (
                        base / ("controls" if is_control else "trials") / tier / profile / method
                    )
                    key = str(folder.relative_to(root))
                    if not (folder / "score.json").is_file():
                        pending.append(key)
                        continue
                    try:
                        score = read(folder / "score.json")
                        expected_target = target
                        ctx = dict(
                            command=cmd, apparatus=apparatus, current_visit_images=len(current)
                        )
                        history = []
                        if is_control:
                            ctx["personal_note"] = mod.oracle(tier, profile)
                            if family == "workspace" and tier == "clear":
                                options = ("garden", "pottery")
                            else:
                                options = (a, b)
                            expected_target = options[int(profile == "b")]
                        elif method == "replay":
                            history, ctx["earlier_visits"] = joined(visits)
                        elif method != "empty":
                            chain = read(base / "chains" / tier / profile / (method + ".json"))
                            require(
                                len(chain) == len(visits),
                                "Writer chronology has missing or extra visits",
                            )
                            previous = ""
                            for n, digest in enumerate(chain):
                                hashes, segments = joined(
                                    visits[n : n + 1]
                                    if method == "incremental"
                                    else visits[: n + 1]
                                )
                                context = dict(previous_note=previous, visits=segments)
                                expected = hashlib.sha256(
                                    json.dumps([WRITER, context, hashes], sort_keys=True).encode()
                                ).hexdigest()
                                require(digest == expected, "Wrong writer or previous-note chain")
                                writer = base / "writers" / digest
                                turn(writer, (WRITER, context, hashes))
                                previous = read(writer / "reply.json")["note"].strip()
                                require(
                                    previous == (writer / "note.md").read_text().strip(),
                                    "Modified personal note",
                                )
                            ctx["personal_note"] = previous
                        ctrl = folder / "controller"
                        turn(ctrl, (GUIDE + " " + motor, ctx, history + current))
                        require(
                            score["thread"] in threads
                            and threads[score["thread"]] == str(ctrl.relative_to(root)),
                            "Score assigned to another model turn",
                        )
                        require(
                            (folder / "generated.py").read_text()
                            == read(ctrl / "reply.json")["program"] + "\n",
                            "Program differs from original policy",
                        )
                        check_result(family, score, expected_target)
                        tracked = verify_track(family, tier, folder, score)
                        counts["reconstructed_final_states"] += int(tracked)
                        records[key] = dict(
                            thread=score["thread"],
                            target=expected_target,
                            choice=score["choice"],
                            complete=score["task_complete"],
                            matched=score["preference_match"],
                            reconstructed=tracked,
                        )
                        counts["controls" if is_control else "primary"] += 1
                    except (
                        AssertionError,
                        KeyError,
                        IndexError,
                        ValueError,
                        FileNotFoundError,
                        TypeError,
                    ) as err:
                        failures[key] = str(err)
            require(first["a"] == first["b"], "Different initial encounter between profiles")
            if tier != "clear":
                require(
                    histories[f"{family}/{tier}/a"] != histories[f"{family}/{tier}/b"],
                    "Opposite personal history uses identical evidence",
                )
    expected = set(records) | set(pending) | set(failures)
    saved = {
        str(p.parent.relative_to(root))
        for part in ("controls", "trials")
        for p in root.glob(f"*/{part}/**/score.json")
    }
    for path in sorted(saved - expected):
        failures[path] = "Unplanned extra scored cell"
    if not pending:
        actual = {str(p.parent.relative_to(root)) for p in root.glob("*/writers/*/reply.json")}
        missing = actual - set(cold)
        if missing:
            failures["unreferenced_writers"] = sorted(missing)
    return dict(
        expected_primary=96,
        expected_controls=16,
        counts=dict(counts),
        pending=pending,
        failures=failures,
        passed=not pending
        and not failures
        and counts["primary"] == 96
        and counts["controls"] == 16,
        synthetic_corruptions_detected=challenges(),
        current_image_hashes=currents,
        teaching_histories=histories,
        physical_teaching_measurements=corrections,
        identical_inputs_with_separate_draws={
            k: v for k, v in inputs_by_digest.items() if len(v) > 1
        },
        controls_and_trials=records,
        unique_model_turns=cold,
        interpretation=[
            "Clear batch b explicitly requests the first sample in the command and continuation in the control note. These instructions conflict.",
            "Empty has independent cold draws even when input bytes repeat. Identical note-writer inputs share one archived turn.",
            "The material motor guide describes both ticket-visibility endpoints, and the clear batch command specifies the requested behavior. These clues are common to all methods.",
            "State reconstruction uses the final saved pose. Logged grasp history is not a continuous contact trace. Early workspace/surface controls may have native movies and measurements only.",
        ],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = audit(args.root)
    out = args.output or args.root / "final-audit.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(out)
    print(result["counts"], len(result["pending"]), "pending", result["failures"])


if __name__ == "__main__":
    main()
