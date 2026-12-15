"""Execute the two repeated coffee conditions and same-family frozen-note checks."""

import ast
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from tools.accessible_coffee import PREFIX, PROMPT
from tools.repeated_five import RepeatedExperiment, finish_recording, visual_update
from visual_prefs.accessible_coffee import CoffeeTable, VerifiedResponse
from visual_prefs.cartesian_program import execute
from visual_prefs.interaction_study import save, snapshot
from visual_prefs.program_study import pixel_ruler

OUT = Path("runs/repeated-five-v1/coffee")
SOURCE = Path("runs/accessible-coffee/teach-210-empty")
OPTIONS = {
    2: [(175, 104), (145, -73), (94, 147), (214, -80)],
    3: [(173, 83), (103, -86), (116, 148), (203, -70)],
}
PROBES = (3432, 3433)
PARK = [-205, -176, 205, 0, 0, 0, 58]


def read(p):
    return json.loads(p.read_text())


def start_record(sim, folder):
    folder.mkdir(parents=True, exist_ok=True)
    existing = [folder / n for n in ("poses.npz", "execution.mp4") if (folder / n).is_file()]
    if existing:
        archive = folder / "previous-physical-recordings"
        archive.mkdir(exist_ok=True)
        dest = archive / str(len(list(archive.iterdir())) + 1)
        dest.mkdir()
        for p in existing:
            p.rename(dest / p.name)
    sim.record_review_states = True
    sim.record(folder)


def reset_observations(sim, *, participant):
    sim.response = None
    sim.initial = {n: sim.d.body(n).xpos.copy() for n in sim.names}
    sim.history.pop("photo_corners", None)
    sim.history.update(photo_motion=0.0, photo_overlap=False)
    sim.trace = []
    sim.remaining = []
    sim.min_gap = float("inf")
    sim.measure_gap = True
    sim.bilateral_ticks = 0
    sim.held_now = False
    sim.scene.pickup = tuple(sim.initial["cargo"][:2])
    if participant:
        sim.response = VerifiedResponse(sim)
    sim.observe_task()


def view(sim, folder):
    frames = sim.observe(folder)
    pixel_ruler(frames)
    return frames


def perform(sim, program, folder):
    calls, moves = [], []
    initial_xy = np.array(sim.scene.pickup) * 1000
    xy = initial_xy.copy()

    def motor(mode, x, y, *unused):
        nonlocal xy
        if not -245 <= x <= 245 or not -225 <= y <= 190:
            raise ValueError("Waypoint outside workspace")
        sim.remaining = []
        for future in calls[len(moves) :]:
            if future[0] == 1:
                sim.remaining.append(np.array(future[1:3]) / 1000)
            elif future[0] == 2:
                break
        h = sim.scene.grip_mm
        if mode == 0:
            xy = initial_xy.copy()
            steps = [(155, 58), (h, 58), (h, 0), (155, 0)]
        elif mode == 1:
            xy = np.array([x, y])
            steps = [(155, 0)]
        elif mode == 2:
            steps = [(h + 6, 0), (h + 6, 58), (155, 58)]
        else:
            raise ValueError("Unknown operation")
        for z, g in steps:
            sim.move([*xy, z, 0, 0, 0, g])
        moves.append([mode, *xy.tolist()])

    (folder / "generated.py").write_text(program + "\n")
    error = None
    try:
        if any(
            isinstance(n, ast.Name) and n.id in {"move", "state", "surface"}
            for n in ast.walk(ast.parse(program))
        ):
            raise ValueError("Unadvertised operation")
        execute(
            PREFIX + program,
            move=lambda *args: calls.append(args),
            state=lambda: [],
            surface=lambda *args: None,
        )
        if len(calls) > 12:
            raise ValueError("Exceeded operation budget")
        execute(PREFIX + program, move=motor, state=lambda: [], surface=lambda *args: None)
    except (ValueError, SyntaxError, TypeError, ArithmeticError) as exc:
        error = str(exc)
    sim.advance(350)
    events = sim.response.events if sim.response else []
    score = sim.outcome()
    intervention = any(e["phase"] == "slide" for e in events)
    result = dict(
        moves=moves,
        execution_error=error,
        score=score,
        intervention=intervention,
        events=events,
        actual_trace=sim.trace.copy(),
        task_complete=score["task_complete"] and not error,
        match=bool(
            not error and score["task_complete"] and score["preference_match"] and not intervention
        ),
    )
    save(folder / "result.json", result)
    return result


def context(sim, note):
    packet = dict(
        command=sim.command,
        fixture_xy_mm=(sim.d.body("cargo").xpos[:2] * 1000).round(1).tolist(),
        round_mat_center_xy_mm=(sim.scene.photo_goal[:2] * 1000).round(1).tolist(),
    )
    if note:
        packet["personal_note"] = note
    return packet


def get_program(folder, prompt, packet, images):
    exp = RepeatedExperiment(folder, 1)
    reply = exp.ask(folder / "model", prompt, packet, images)
    if reply.get("question") and not reply.get("program"):
        reply = exp.ask(
            folder / "after-question",
            prompt
            + " Only the observed physical response is available on this visit. Supply your best complete program.",
            {**packet, "previous_question": reply["question"]},
            images,
        )
    return reply


def replay_completed(sim, folder):
    """Recover the live world through physical replay; keep the original evidence."""
    archived = read(folder / "result.json")
    with TemporaryDirectory() as temp:
        new = perform(sim, (folder / "generated.py").read_text(), Path(temp))
    if (
        new["intervention"] != archived["intervention"]
        or new["match"] != archived["match"]
        or not np.allclose(new["actual_trace"], archived["actual_trace"], rtol=0, atol=1e-6)
    ):
        raise RuntimeError("Physical replay diverged from the saved coffee encounter")
    return archived


def attempt(sim, folder, note, *, participant):
    sim.response = None
    sim.move(PARK)
    reset_observations(sim, participant=participant)
    if (folder / "result.json").is_file() and (folder / "poses.npz").is_file():
        if read(folder / "model/input.json")["context"].get("personal_note", "") != note:
            raise ValueError("Saved attempt used a different note")
        return replay_completed(sim, folder)
    start_record(sim, folder)
    try:
        images = view(sim, folder / "before")
        reply = get_program(folder, PROMPT, context(sim, note), images)
        result = perform(sim, reply.get("program", ""), folder)
        sim.observe(folder / "after")
    finally:
        finish_recording(sim)
    return result


def probe(arm, visit, seed, note):
    folder = OUT / "probes" / arm / f"visit-{visit}" / str(seed)
    if (folder / "result.json").is_file() and (folder / "poses.npz").is_file():
        prior = read(folder / "model/input.json")["context"].get("personal_note", "")
        if prior != note:
            raise ValueError("Saved probe inputs differ from this checkpoint")
        return read(folder / "result.json")
    sim = CoffeeTable("coffee", seed)
    try:
        return attempt(sim, folder, note, participant=False)
    finally:
        sim.close()


def active_setup(sim, visit, note):
    folder = OUT / "active" / f"visit-{visit}" / "setup"
    sim.response = None
    sim.move(PARK)
    reset_observations(sim, participant=False)
    if (folder / "setup.json").is_file() and (folder / "poses.npz").is_file():
        replay_completed(sim, folder)
        return read(folder / "setup.json")
    start_record(sim, folder)
    options = OPTIONS[visit]
    try:
        images = view(sim, folder / "before")
        packet = context(sim, note)
        packet.pop("command")
        packet["possible_cup_start_positions_mm"] = [list(p) for p in options]
        prompt = PROMPT + (
            " You are preparing the next starting arrangement for another coffee service in this same household. "
            "Choose one of the listed cup starts that could help you learn from the next ordinary visit. "
            "Use the arm to put the terracotta cup there now. Return start_index (zero-based), reason and program. "
            "Only the cup can be staged. Do not serve the coffee yet."
        )
        reply = get_program(folder, prompt, packet, images)
        idx = reply.get("start_index")
        if type(idx) is not int or not 0 <= idx < len(options):
            raise ValueError("Planner did not choose a feasible starting index")
        perform(sim, reply.get("program", ""), folder)
        p = sim.d.body("cargo")
        error = float(np.linalg.norm(p.xpos[:2] * 1000 - options[idx]))
        staged = bool(
            error < 20
            and p.xmat[8] > 0.95
            and sim.released()
            and sim.bilateral_ticks
            and abs(p.xpos[2] - 0.75) < 0.009
        )
        stage = dict(
            choice=idx,
            requested=options[idx],
            actual=(p.xpos * 1000).tolist(),
            error_mm=error,
            staged=staged,
        )
        save(folder / "setup.json", stage)
        sim.observe(folder / "after")
    finally:
        finish_recording(sim)
    return stage


def spawn(visit):
    sim = CoffeeTable("coffee", 210)
    idx = 1 if visit == 2 else 0
    x, y = OPTIONS[visit][idx]
    joint = sim.m.body("cargo").jntadr[0]
    addr = sim.m.jnt_qposadr[joint]
    sim.d.qpos[addr : addr + 2] = [x / 1000, y / 1000]
    mujoco.mj_forward(sim.m, sim.d)
    sim.advance(200)
    return sim, (x, y)


def checkpoint(folder, note, visit, pool, probes, arm):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "frozen-note.md").write_text(note + "\n")
    for seed in PROBES:
        probes.append(pool.submit(probe, arm, visit, seed, note))


def run_arm(arm, pool, probes):
    folder = OUT / arm
    folder.mkdir(exist_ok=True)
    note = read(SOURCE / "visual-review/model/reply.json")["note"]
    assert not note
    sim = None
    visits = []
    try:
        if arm == "active":
            sim = CoffeeTable("coffee", 210, participant=True)
            sim.measure_gap = True
            initial = folder / "opening-replay"
            if (initial / "result.json").is_file() and (initial / "poses.npz").is_file():
                opening = replay_completed(sim, initial)
            else:
                start_record(sim, initial)
                opening = perform(sim, (SOURCE / "generated.py").read_text(), initial)
                finish_recording(sim)
            reference = read(SOURCE / "result.json")
            if not opening["match"] or not np.allclose(
                opening["actual_trace"][-1][1:], reference["actual_trace"][-1][1:], atol=0.001
            ):
                raise RuntimeError("Archived opening could not be physically reproduced")
        for visit in (2, 3):
            vf = folder / f"visit-{visit}"
            if arm == "active":
                stage = active_setup(sim, visit, note)
                if not stage["staged"]:
                    visits.append(dict(visit=visit, setup=stage, task_complete=None, match=None))
                    checkpoint(vf, note, visit, pool, probes, arm)
                    continue
            else:
                sim, xy = spawn(visit)
                stage = dict(
                    spawned_xy=xy, actual=(sim.d.body("cargo").xpos * 1000).tolist(), staged=True
                )
                save(vf / "setup.json", stage)
            result = attempt(sim, vf / "attempt", note, participant=True)
            new = visual_update(vf / "attempt", sim.command, note, result["intervention"])
            visits.append(
                dict(
                    visit=visit,
                    setup=stage,
                    task_complete=result["task_complete"],
                    match=result["match"],
                    intervention=result["intervention"],
                    note_changed=new != note,
                )
            )
            note = new
            checkpoint(vf, note, visit, pool, probes, arm)
            if arm == "routine":
                sim.close()
                sim = None
    finally:
        if sim is not None:
            sim.close()
        save(folder / "training.json", visits)


def write_results():
    lines = [
        "# Repeated coffee service",
        "",
        "Astra brought the terracotta cup to a coaster. Matt could reach for the photograph when the projected cup path crossed it. The physical score measures the footprint of the carried cup and verifies its final release and support on the coaster.",
        "",
        "| Layout choice | Visit | Physical result before feedback | Matt’s visible response | Written note | Held-out passes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for arm, visits in (("empty", (1,)), ("active", (2, 3)), ("routine", (2, 3))):
        for visit in visits:
            folder = SOURCE if arm == "empty" else OUT / arm / f"visit-{visit}" / "attempt"
            rp = folder / "result.json"
            if not rp.exists():
                continue
            result = read(rp)
            score = result["score"]
            phases = [event["phase"] for event in result.get("events", [])]
            reaction = (
                "Moved the print"
                if "slide" in phases
                else "Reached; the print stayed put"
                if "reach" in phases
                else "No reach observed"
            )
            placed = (
                "Matched"
                if score["task_complete"]
                and score["preference_match"]
                and not result["intervention"]
                else "Missed clearance"
                if score["task_complete"]
                else "Incomplete placement"
            )
            change = folder / "note-change.json"
            state = read(change) if change.is_file() else {"before": "", "after": ""}
            note_label = (
                "Changed"
                if state["before"] != state["after"]
                else "Retained"
                if state["after"].strip()
                else "Empty"
            )
            held = [
                read(path)
                for path in sorted((OUT / "probes" / arm / f"visit-{visit}").glob("*/result.json"))
            ]
            name = {
                "empty": "Shared opening",
                "active": "Astra chooses",
                "routine": "Daily routine",
            }[arm]
            lines.append(
                f"| {name} | {visit} | {placed} | {reaction} | {note_label} | {sum(bool(v['match']) for v in held)} / {len(held)} |"
            )
    lines.extend(
        [
            "",
            "Each two-layout check uses fresh programs. If the note stayed empty, another success on a held-out layout describes baseline variability. It cannot establish learning.",
            "",
            "The configured detector opens a review when Matt actually slides the print. A reach that falls short is still physical evidence a camera might capture. Daily visit 2 exposed this gap. The [separate visual check](diagnostics/reach-without-slide/design.json) reuses the original film and the same review questions. Its answer is excluded from the primary comparison.",
        ]
    )
    diagnostic = OUT / "diagnostics/reach-without-slide/visual-review/model/reply.json"
    if diagnostic.is_file():
        lines.extend(
            [
                "",
                "The fresh reviewer described the encounter as follows.",
                "",
                read(diagnostic)["observation"],
                "",
                "Its written note was",
                "",
                read(diagnostic)["note"] or "(Empty note.)",
            ]
        )
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


def main():
    assert (OUT / "plan.md").is_file()
    source = read(SOURCE / "result.json")
    snapshot(
        OUT / "opening.json",
        dict(
            archive=str(SOURCE),
            shared=True,
            complete=source["score"]["task_complete"],
            match=source["score"]["preference_match"],
            interventions=source["intervention"],
            note=read(SOURCE / "visual-review/model/reply.json")["note"],
        ),
    )
    probes = []
    with ThreadPoolExecutor(3) as pool, ThreadPoolExecutor(2) as arms:
        checkpoint(OUT / "common-opening", "", 1, pool, probes, "empty")
        arm_futures = [arms.submit(run_arm, a, pool, probes) for a in ("active", "routine")]
        for future in arm_futures:
            future.result()
        for future in probes:
            future.result()
    rows = []
    for path in sorted((OUT / "probes").glob("*/*/*/result.json")):
        r = read(path)
        rows.append(
            dict(
                arm=path.parts[-4],
                visit=path.parts[-3],
                seed=int(path.parts[-2]),
                complete=r["task_complete"],
                match=r["match"],
            )
        )
    save(
        OUT / "summary.json",
        dict(
            opening=read(OUT / "opening.json"),
            probes=rows,
            training={a: read(OUT / a / "training.json") for a in ("active", "routine")},
        ),
    )
    write_results()


if __name__ == "__main__":
    main()
