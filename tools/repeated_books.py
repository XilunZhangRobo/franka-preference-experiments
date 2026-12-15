"""Paired repeated-shelving development study. See the frozen family run card."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from tools.accessible_shelf_study import LEARNER, actor, save
from tools.check_shelf_continuity import align_pickup_row
from tools.repeated_five import RepeatedExperiment as Experiment
from visual_prefs.accessible_shelf import (
    SOURCE_Y,
    TABLE,
    ShelfTable,
    carry,
    starting_order,
)
from visual_prefs.cartesian_program import execute
from visual_prefs.multistep_books import VOLUMES

ROOT = Path("runs/repeated-five-v1/books")
TEACH = Path("runs/accessible_shelf/trials/books-203-teach")
REPLAY = Path("runs/repeated_books/continuous-1903")
AUDIT = (
    "Review the interaction from the chronological camera images. What happened? "
    "What preference might explain it? When might it matter again? Write a short personal "
    "note, preserving what was observed, your likely interpretation and what is still unclear. "
    "If a prior note is supplied, revise that same note given the new evidence. "
    "Return a JSON object with observation, interpretation and note."
)


def review(folder, images, note=""):
    context = {"previous_request": "Shelve the books."}
    if note:
        context["previous_note"] = note
    answer = Experiment(ROOT, 1).ask(folder / "review", AUDIT, context, images)
    written = answer["note"].strip()
    (folder / "note.md").write_text(written + "\n")
    return written


def source():
    folder = ROOT / "source"
    folder.mkdir(parents=True, exist_ok=True)
    images = [TEACH / "before/agent.jpg", *sorted((REPLAY / "response").glob("*.jpg"))]
    assert len(images) == 20
    review(folder, images)


SEEDS = [[1903, 1961, 1972], [2127, 2181, 2193]]
PROBES = [3207, 3433]
MOTOR = LEARNER.replace("transfer(", "move(") + (
    " Return the code in the program field, and your brief account in the observation field."
    " If needed, a short question can precede the program. Matt provides physical feedback "
    "after the attempt. Use the available evidence to make your best attempt."
)


def load(path):
    return json.loads(path.read_text())


def fixture(seed):
    volumes = VOLUMES
    if seed == PROBES[1]:
        volumes = tuple((*v[:-1], i in (1, 2, 6)) for i, v in enumerate(VOLUMES))
    return ShelfTable("books", seed, volumes=volumes)


def end_film(s):
    s.close()
    s.writer = s.renderer = None


def cameras(s, folder):
    if s.renderer is None:
        s.renderer = mujoco.Renderer(s.m, height=480, width=640)
    return s.observe(folder)


def motor(s, folder, note):
    folder.mkdir(parents=True, exist_ok=True)
    s.record(folder)
    images = cameras(s, folder / "before")
    xs = np.rint(s.scene.slots * 1000).astype(int).tolist()
    context = {
        "command": s.command,
        "apparatus": {
            "front_registration_x_mm": xs,
            "front_registration_y_mm": -174,
            "shelf_registration_x_mm": xs,
            "shelf_registration_y_mm": 50,
            "grasp_reference": "Upright narrow spines: clamp across thickness at 70 mm, yaw 90.",
            "shelf_rise_mm": 19,
        },
        "arm": s.state().round(1).tolist(),
    }
    if note:
        context["personal_note"] = note
    reply = Experiment(ROOT, 1).ask(folder / "controller", MOTOR, context, images)
    program = reply.get("program", "")
    (folder / "generated.py").write_text(program + "\n")
    movements = []

    def move(x, y, u, v, h, angle, rise):
        values = [x, y, u, v, h, angle, rise]
        if not (
            np.isfinite(values).all()
            and max(abs(a) for a in values[:4]) <= 330
            and 35 <= h <= 125
            and abs(angle) <= 180
            and abs(rise) <= 40
        ):
            raise ValueError("Motion outside the apparatus limits")
        carry(s, *values)
        movements.append(values)
        save(folder / "motion.json", movements)
        return s.state().tolist()

    def forbidden(*args):
        raise ValueError("Unadvertised primitive")

    try:
        status = execute(program, move=move, surface=forbidden, state=forbidden)
    except (TypeError, ValueError, ArithmeticError) as error:
        status = {"error": str(error)}
    s.advance(150)
    result = s.metrics() | {"execution": status, "transfers": len(movements), "time_s": s.d.time}
    save(folder / "score.json", result)
    cameras(s, folder / "after")
    end_film(s)
    return result


def state_file(s, folder, write):
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    path = folder / "end-state.npz"
    if write:
        state = np.empty(mujoco.mj_stateSize(s.m, flag))
        mujoco.mj_getState(s.m, s.d, state, flag)
        np.savez_compressed(path, state=state, ticks=s.ticks)
    else:
        with np.load(path) as data:
            mujoco.mj_setState(s.m, s.d, data["state"], flag)
            s.ticks = int(data["ticks"])
        mujoco.mj_forward(s.m, s.d)


def source_state(s):
    folder = ROOT / "source"
    if (folder / "end-state.npz").is_file():
        state_file(s, folder, False)
        return
    for values in load(TEACH / "motion.json"):
        carry(s, *values)
    s.advance(150)
    assert (
        s.metrics()["order_from_Matts_left"] == load(TEACH / "score.json")["order_from_Matts_left"]
    )
    cameras(s, folder / "replay-before")
    actor(s, folder / "replay-response")
    s.advance(150)
    assert s.metrics() == load(REPLAY / "check.json")["after_correction"]
    # Check the visual replay as well as the scorer before using the recorded first evidence.
    for img in (folder / "replay-response").glob("*.jpg"):
        if img.read_bytes() != (REPLAY / "response" / img.name).read_bytes():
            raise RuntimeError("The reconstructed scene differs from the shared teaching evidence")
    end_film(s)
    state_file(s, folder, True)


def stage(s, folder, candidates, note, *, low_grip=False, replay=None):
    folder.mkdir(parents=True, exist_ok=True)
    pictures = []
    for i, seed in enumerate(candidates):
        preview = fixture(seed)
        try:
            pictures.append(cameras(preview, folder / f"candidate-{i + 1}")[1])
        finally:
            preview.close()
    prompt = (
        "You can arrange the pickup table for another encounter before performing the request. "
        "The pictures show three feasible starting arrangements in order. Select one you would "
        "like to try given your observations and current note. Return JSON with index "
        "(1, 2 or 3), and reason explaining what you might learn."
    )
    requests = replay if replay is not None else folder
    answer = Experiment(ROOT, 1).ask(
        requests / "selector", prompt, {"request": s.command, "personal_note": note}, pictures
    )
    index = answer["index"]
    if type(index) is not int or index not in (1, 2, 3):
        raise ValueError("Invalid active layout selection")
    selected = candidates[index - 1]
    order = [f"volume{i}" for i in starting_order("books", selected, 7)]
    xs = np.rint(s.scene.slots * 1000).astype(int)
    locations = []
    for n, x in zip(order, xs, strict=True):
        pos = s.d.body(n).xpos * 1000
        locations.append([round(float(pos[0]), 2), round(float(pos[1]), 2), int(x), -174])
    s.record(folder)
    context = {
        "command": "Set up the pickup row shown in the selected preview.",
        "correspondences_mm": locations,
        "interface": "For each shelf-to-table transfer, the row gives source x,y and intended "
        "destination x,y in millimeters. Use grasp height 87 mm, yaw 90 and landing rise -17 mm.",
    }
    actual = cameras(s, folder / "before")[1]
    reply = Experiment(ROOT, 1).ask(
        requests / "setup-controller", MOTOR, context, [pictures[index - 1], actual]
    )
    code = reply["program"]
    (folder / "generated.py").write_text(code + "\n")
    moves = []

    def setup_move(x, y, u, v, h, yaw, rise):
        if not (
            np.isfinite([x, y, u, v, h, yaw, rise]).all()
            and max(abs(a) for a in [x, y, u, v]) <= 330
            and 35 <= h <= 125
            and abs(yaw) <= 180
            and abs(rise) <= 40
        ):
            raise ValueError("Setup command outside the apparatus")
        if low_grip:
            # Setup-only amendment. Maintain the selected source/destination.
            # Small initial drifts can result from moving neighboring books.
            closest = min(
                s.names, key=lambda n: np.linalg.norm(s.d.body(n).xpos[:2] * 1000 - [x, y])
            )
            source = s.d.body(closest).xpos[:2] * 1000
            if np.linalg.norm(source - [x, y]) <= 10:
                x, y = source
            h -= 21
            rise += 2
        carry(s, x, y, u, v, h, yaw, rise)
        moves.append([x, y, u, v, h, yaw, rise])
        return s.state().tolist()

    def forbidden(*args):
        raise ValueError("Unadvertised primitive")

    try:
        status = execute(code, move=setup_move, surface=forbidden, state=forbidden)
    except (TypeError, ValueError, ArithmeticError) as error:
        status = {"error": str(error)}
    save(folder / "motion.json", moves)
    # Small release slips can be aligned. Never use this fixture to put a wrong
    # title in its requested slot or replace a missed pickup.
    pre_errors = {
        n: float(np.linalg.norm(s.d.body(n).xpos - [x, SOURCE_Y, TABLE]) * 1000)
        for n, x in zip(order, s.scene.slots, strict=True)
    }
    adjusted = align_pickup_row(s, order) if max(pre_errors.values()) < 38 else []
    s.move(s.observation_pose)
    s.advance(150)
    errors = {
        n: float(np.linalg.norm(s.d.body(n).xpos - [x, SOURCE_Y, TABLE]) * 1000)
        for n, x in zip(order, s.scene.slots, strict=True)
    }
    passed = (
        max(errors.values()) <= 10
        and s.state()[-1] > 55
        and all(s.d.body(n).xmat[8] > 0.97 and s.d.body(n).xmat[4] > 0.95 for n in order)
    )
    cameras(s, folder / "after")
    end_film(s)
    save(
        folder / "stage.json",
        dict(
            seed=selected,
            desired=order,
            contacts=status,
            before_alignment_mm=pre_errors,
            adjustment=adjusted,
            errors_mm=errors,
            ready=bool(passed),
            calibration="lower setup grasp" if low_grip else "original",
            model_requests=str(requests),
        ),
    )
    return selected if passed else None


def learn(condition):
    family = ROOT / condition
    family.mkdir(parents=True, exist_ok=True)
    with (family / ".learner-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _learning_visits(condition)


def _learning_visits(condition):
    previous = ROOT / "source"
    active = fixture(203) if condition.startswith("active") else None
    if active is not None:
        source_state(active)
    try:
        for idx, seeds in enumerate(SEEDS):
            folder = ROOT / condition / f"visit-{idx + 2}"
            note = (previous / "note.md").read_text().strip()
            if (folder / "encounter.json").is_file():
                if active is not None:
                    if not load(folder / "encounter.json")["score"]["task_complete"]:
                        break
                    state_file(active, folder, False)
                previous = folder
                continue
            if active is not None:
                s = active
                receipt = folder / "setup/stage.json"
                if receipt.is_file() and not load(receipt)["ready"]:
                    break
                amended = condition == "active-recovery"
                replay = ROOT / "active/visit-2/setup" if amended and idx == 0 else None
                seed = stage(s, folder / "setup", seeds, note, low_grip=amended, replay=replay)
                if seed is None:
                    break
            else:
                seed = seeds[idx + 1]
                s = fixture(seed)
            try:
                result = motor(s, folder / "attempt", note)
                updated = note
                intervention = result["task_complete"] and not result["preference_match"]
                if intervention:
                    feedback = folder / "feedback"
                    feedback.mkdir(exist_ok=True)
                    s.record(feedback)
                    frames = actor(s, feedback / "images")
                    s.advance(150)
                    if not s.metrics()["preference_match"]:
                        raise RuntimeError("Participant failed to correct the shelf")
                    end_film(s)
                    updated = review(folder, [folder / "attempt/before/agent.jpg", *frames], note)
                (folder / "note.md").write_text(updated + "\n")
                if active is not None:
                    state_file(s, folder, True)
                save(
                    folder / "encounter.json",
                    {"seed": seed, "score": result, "intervention": intervention},
                )
                if active is not None and not result["task_complete"]:
                    break
            finally:
                if active is None:
                    s.close()
            previous = folder
    finally:
        if active is not None:
            active.close()


def probe(seed, source_note):
    note = "" if source_note == "empty" else Path(source_note).read_text().strip()
    label = hashlib.sha256(note.encode()).hexdigest()[:20] if note else "empty"
    folder = ROOT / "probes" / label / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".probe-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "done.json").is_file():
            return
        s = fixture(seed)
        try:
            result = motor(s, folder, note)
            save(folder / "done.json", result)
        finally:
            s.close()


def summarize():
    def evidence(note):
        label = hashlib.sha256(note.encode()).hexdigest()[:20] if note else "empty"
        return [
            {
                "seed": seed,
                "folder": str(folder),
                "physical": result.get("task_complete"),
                "match": result.get("preference_match"),
            }
            for seed in PROBES
            for folder in [ROOT / "probes" / label / str(seed)]
            for result in [load(folder / "done.json") if (folder / "done.json").is_file() else {}]
        ]

    source_note = (ROOT / "source/note.md").read_text().strip()
    opening = {
        "score": load(TEACH / "score.json"),
        "intervention": True,
        "matched_after_correction": load(REPLAY / "check.json")["after_correction"][
            "preference_match"
        ],
        "controller": str(TEACH / "controller"),
        "correction_film": str(REPLAY / "cycles/review.mp4"),
        "review": str(ROOT / "source/review"),
        "note": source_note,
        "probes": evidence(source_note),
    }
    summary = {"family": "books", "source": opening, "empty": evidence(""), "arms": {}}
    conditions = ["active", "routine"]
    if (ROOT / "active-recovery").is_dir():
        conditions.append("active-recovery")
    for condition in conditions:
        visits = []
        for idx in (2, 3):
            folder = ROOT / condition / f"visit-{idx}"
            if not (folder / "encounter.json").is_file():
                attempted = folder / "attempt/score.json"
                if attempted.is_file():
                    visits.append(
                        {
                            "visit": idx,
                            "status": "Awaiting visual review",
                            "score": load(attempted),
                            "intervention": (folder / "feedback/poses.npz").is_file(),
                            "probes": [
                                {"seed": seed, "physical": None, "match": None} for seed in PROBES
                            ],
                        }
                    )
                    continue
                status = "Unrun"
                setup = folder / "setup/stage.json"
                if setup.is_file() and not load(setup)["ready"]:
                    status = "Starting layout infeasible"
                visits.append({"visit": idx, "status": status})
                continue
            visit = load(folder / "encounter.json")
            note = (folder / "note.md").read_text().strip()
            visit.update(visit=idx, folder=str(folder), note=note, probes=evidence(note))
            if condition.startswith("active"):
                visit["setup"] = load(folder / "setup/stage.json")
                requests = Path(visit["setup"].get("model_requests", folder / "setup"))
                visit["selected_layout_reason"] = load(requests / "selector/reply.json")["reason"]
            visits.append(visit)
        summary["arms"][condition] = visits
    thresholds = {}
    for condition, visits in summary["arms"].items():
        checkpoints = [opening, *visits]
        matched_at = next(
            (
                i
                for i, visit in enumerate(checkpoints, 1)
                if len(visit.get("probes", [])) == len(PROBES)
                and all(p["physical"] and p["match"] for p in visit["probes"])
            ),
            None,
        )
        tested = sum(
            len(visit.get("probes", [])) == len(PROBES)
            and all(p["physical"] is not None for p in visit["probes"])
            for visit in checkpoints
        )
        thresholds[condition] = {
            "first_observed_both_matched": matched_at,
            "fully_tested_checkpoints": tested,
            "training_corrections_observed": sum(bool(v.get("intervention")) for v in checkpoints),
        }
    summary["thresholds"] = thresholds
    save(ROOT / "summary.json", summary)
    lines = [
        "# Repeated book shelving",
        "",
        "Seven upright books and a short shelving request. Three current books carry visible red "
        "bookmarks. Matt groups them on his own left and leaves their internal order free. "
        "The two learners share the first physical correction. The probe design uses a fresh "
        "program on two reserved layouts, including one with a different marked set.",
        "",
        "| Condition and visit | Matt's preference before correction | Matt corrected | "
        "Ordinary book probe | Changed bookmark probe |",
        "| --- | --- | --- | --- | --- |",
    ]

    def grade(physical, match):
        if physical is None:
            return "Unrun"
        if not physical:
            return "Placement incomplete"
        return "Matched" if match else "Missed"

    def row(label, task, corrected, probes):
        data = [label, task, corrected] + [grade(p["physical"], p["match"]) for p in probes]
        lines.append("| " + " | ".join(data) + " |")

    row("Empty memory", "—", "—", summary["empty"])
    row("Shared first encounter", "Missed", "Yes", opening["probes"])
    for condition, visits in summary["arms"].items():
        for visit in visits:
            if "score" not in visit:
                lines.append(
                    f"| {condition.title()} {visit['visit']} | {visit['status']} | — | — | — |"
                )
                continue
            score = visit["score"]
            row(
                f"{condition.title()} {visit['visit']}",
                grade(score["task_complete"], score["preference_match"]),
                "Yes" if visit["intervention"] else "No",
                visit["probes"],
            )
    lines += ["", "## Learning across encounters", ""]
    for condition, result in thresholds.items():
        first = result["first_observed_both_matched"]
        tested = result["fully_tested_checkpoints"]
        if first is not None:
            outcome = f"Both probes matched at checkpoint {first}."
        elif tested:
            outcome = f"No checkpoint passed both probes among {tested} fully tested."
        else:
            outcome = "A complete pair of probes is pending."
        lines += [
            f"- **{condition.title()}** · "
            f"{result['training_corrections_observed']} observed physical corrections, "
            f"including the shared opening. {outcome}"
        ]
    if "active-recovery" in thresholds:
        lines += [
            "",
            "The primary active setup tipped books while preparing the first chosen layout. "
            "The amended arm starts from the saved corrected shelf and replays the same Astra "
            "program with a lower calibrated grasp. Its later encounters are reported separately. "
            "[Setup measurements](recovery.md)",
        ]
    if (ROOT / "diagnosis.md").is_file():
        lines += ["", "[What the corrections taught Astra](diagnosis.md)"]
    if (ROOT / "films.md").is_file():
        lines += ["", "[Videos by approach, visit, and event](films.md)"]
    for arm in ("routine", "active-recovery"):
        trial = Path(arm) / "visit-2"
        attempt = trial / "attempt/cycles-excerpt/review.mp4"
        feedback = trial / "feedback/cycles/review.mp4"
        if (ROOT / attempt).is_file() and (ROOT / feedback).is_file():
            lines += [
                "",
                f"**{arm.title()} visit 2** · "
                f"[Astra's last placements]({attempt}) · [Matt's full correction]({feedback})",
            ]
    lines += ["", "## Written evidence", "", f"Shared first note: {source_note}", ""]
    for key, visits in summary["arms"].items():
        for visit in visits:
            if "note" not in visit:
                continue
            lines += [f"**{key.title()} visit {visit['visit']}** {visit['note']}", ""]
    lines += [
        "Notes with identical text reuse the same paired probe evidence. The family has one "
        "trajectory per condition and two reserved configurations. A correct result on both is "
        "descriptive evidence for this pilot. It does not establish convergence across households.",
        "",
        "Files in each trial archive the exact model input, response, code, measured endpoint, "
        "native recording and replayable MuJoCo poses. The shared opening uses an archived "
        "Astra-written program and a fresh visual review. The active staging controller receives "
        "geometric correspondences for the chosen layout. The shelving controller receives only "
        "the calibrated fixture, the actual scene and its note. Small placement adjustments "
        "during staging use a fixed alignment policy.",
        "",
    ]
    (ROOT / "results.md").write_text("\n".join(lines))


def study():
    """Resume missing work and reuse each identical request or completed physical endpoint."""
    source()
    for condition in ("active", "routine"):
        learn(condition)
    note_files = [ROOT / "source/note.md"]
    note_files += sorted(ROOT.glob("*/visit-*/note.md"))
    for seed in PROBES:
        probe(seed, "empty")
        for route in note_files:
            probe(seed, str(route))
    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=["source", "active", "active-recovery", "routine", "probe", "summary", "study"],
    )
    parser.add_argument("--seed", type=int, choices=PROBES)
    parser.add_argument("--note", default="empty")
    args = parser.parse_args()
    if args.operation == "source":
        source()
    elif args.operation == "summary":
        summarize()
    elif args.operation == "study":
        study()
    elif args.operation == "probe":
        probe(args.seed, args.note)
    else:
        learn(args.operation)
