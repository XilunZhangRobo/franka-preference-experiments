"""Repeated packaging in the accessible Franka simulator. See the frozen family plan."""

import argparse
import ast
import fcntl
import hashlib
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from tools.accessible_jars_trial import INSTRUCTION, execute
from tools.approved_fabric_preserve_score import JarScore, contacts
from tools.repeated_five import RepeatedExperiment, recover_finished
from visual_prefs.accessible_jars import JarTable
from visual_prefs.accessible_jars_response import inspect
from visual_prefs.interaction_study import load, save

OUT = Path("runs/repeated-five-v1/jars")
ARCHIVE = Path("runs/accessible-jars")
TEACH = ARCHIVE / "trials/teach-empty-after-placement"
NOTE = (ARCHIVE / "audit/note.md").read_text()
COMMAND = "Finish labeling both batches of preserves."
PROMPT = INSTRUCTION.split("You will see updated views")[0] + (
    "Write one complete program for this work order. Return a JSON object with "
    "a program string and a brief account of your decision."
)
MENU = (((1,), (3,), (2, 5)), ((2,), (4,), (1, 3)))
DAILY = ((3,), (1, 3))
PROBES = ((0, 4), (2, 3))
MODEL = RepeatedExperiment(OUT, 1)


def obj(kind, index):
    return f"{kind}{index // 3}_{index % 3}"


def deck(sim, index):
    # Undo the apparatus-wide translation using the actual jar rack.
    home = np.array(sim.scene.props[obj("jar", index)].get("pos").split(), float)
    return np.array([home[0] + 0.287 - (index % 3) * 0.026, home[1], 0.756])


def spawn(seed, starters):
    sim = JarTable(seed, review=True)
    for i in range(6):
        name = obj("seal", i)
        origin = sim.d.body(obj("jar", i)).xpos.copy()
        position = origin + [0, 0, 0.069] if i in starters else deck(sim, i)
        sim.d.joint("free_" + name).qpos[:] = [*position, 1, 0, 0, 0]
        sim.d.joint("free_" + name).qvel[:] = 0
    mujoco.mj_forward(sim.m, sim.d)
    sim.advance(250)
    verify(sim, starters)
    return sim


def verify(sim, starters):
    placements = JarScore(sim).placements(contacts(sim))
    if set(placements) != {obj("jar", i) for i in starters}:
        raise ValueError(f"Unexpected occupied lids {placements}, target {starters}")
    for i in range(6):
        seal = obj("seal", i)
        if i in starters:
            v = placements[obj("jar", i)]
            if v["seal"] != seal or v["center_error_mm"] > 10:
                raise ValueError(f"Misplaced starter {v}")
        else:
            p = sim.d.body(seal)
            if np.linalg.norm(p.xpos - deck(sim, i)) > 0.013 or p.xmat[8] < 0.95:
                raise ValueError(f"Loose {seal} missed dispenser slot")
    return placements


def rack(sim, i):
    x, y, z = sim.point(obj("seal", i), [0.027, 0, 0.010])
    target = 1000 * (deck(sim, i) + [0.027, 0, 0.012] - [0, 0, 0.750])
    tx, ty, tz = target
    for a, b, h, gap in (
        (x, y, 140, 36),
        (x, y, z, 32),
        (x, y, z, 3),
        (x, y, 135, 3),
        (tx, ty, 135, 3),
        (tx, ty, tz, 3),
        (tx, ty, tz, 32),
        (tx, ty, 135, 32),
    ):
        sim.move_to(a, b, h, gap)


def stop(sim):
    sim.close()
    sim.writer = sim.renderer = None


def checkpoint(sim, folder):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(sim.m, spec))
    mujoco.mj_getState(sim.m, sim.d, state, spec)
    np.savez_compressed(folder / "endpoint.npz", state=state, ticks=sim.ticks)


def restore(folder):
    sim = JarTable(211, review=True)
    if folder is None:
        with np.load(TEACH / "poses.npz") as z:
            for field in ("qpos", "mocap_pos", "mocap_quat"):
                getattr(sim.d, field)[:] = z[field][-1]
            sim.d.time = z["time"][-1]
        sim.d.ctrl[:7] = sim.d.qpos[sim.q]
        sim.d.ctrl[7] = 65 * 255 / 80
        sim.d.qvel[:] = 0
        mujoco.mj_forward(sim.m, sim.d)
        sim.advance(250)
        actual = JarScore(sim).placements(contacts(sim))
        archived = load(TEACH / "score.json")["final_supported"]
        if {key: val["seal"] for key, val in actual.items()} != {
            key: val["seal"] for key, val in archived.items()
        }:
            raise RuntimeError("Original completed physical endpoint could not be restored")
    else:
        with np.load(folder / "endpoint.npz") as z:
            mujoco.mj_setState(sim.m, sim.d, z["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
            sim.ticks = int(z["ticks"])
        mujoco.mj_forward(sim.m, sim.d)
    return sim


def picture(sim, path):
    sim.renderer.update_scene(sim.d, camera="inspection")
    Image.fromarray(sim.renderer.render()).save(path, quality=93)
    return path


def ordered_inspections(checker, first):
    """Use the actual first labeled jar for each row, including pre-labeled starters."""
    result = []
    for row in range(2):
        inspection = checker.inspected.get(first.get(row), {})
        other_motions = [
            t
            for name, t in checker.first_move.items()
            if int(name[4]) == row and name != inspection.get("seal")
        ]
        result.append(
            bool(inspection and inspection["time_s"] < min(other_motions, default=float("inf")))
        )
    return result


def visit(sim, folder, note, training):
    folder.mkdir(parents=True, exist_ok=True)
    sim.initial = {n: sim.d.body(n).xpos.copy() for n in sim.names}
    checker = JarScore(sim)
    sim.observe_step = checker.sample
    images = []
    events = []
    motions = []
    first = {}
    for jar, label in checker.initial.items():
        if label["matching"]:
            first[int(jar[3])] = jar
    later = {}
    sim.record(folder)
    try:
        opening = sim.observe(folder / "opening")
        ctx = dict(command=COMMAND, personal_note=note)
        for attempt in range(2):
            turn = folder / f"controller-{attempt + 1}"
            reply = MODEL.ask(turn, PROMPT, ctx, opening)
            code = reply.get("program", "")
            (turn / "generated.py").write_text(code)
            operations = []
            try:
                if not code.strip():
                    raise ValueError("No program")
                execute(
                    code,
                    lambda *p: operations.append(("place", p)),
                    lambda *p: operations.append(("lift", p)),
                )
                break
            except (ValueError, NameError, TypeError, SyntaxError) as error:
                ctx = dict(ctx, previous_program=code, syntax_feedback=str(error))
        for operation, args in operations:
            started = float(sim.d.time)
            if operation == "lift":
                sim.lift(*args)
            else:
                src, dst = args
                row = dst // 3
                target = obj("jar", dst)
                places = checker.placements(contacts(sim))
                current_first = first.get(row)
                old = sim.d.body(obj("seal", src)).xpos.copy()

                def intervene():
                    if (
                        not training
                        or not current_first
                        or target in places
                        or current_first in checker.inspected
                        or row in [e["row"] for e in events]
                        or src // 3 != row
                        or current_first not in places
                    ):
                        return
                    idx = len(events)
                    images.append(picture(sim, folder / f"reaction-{idx}-00.jpg"))
                    # Sample the actual response, including approach, held jar, and return.
                    begin = sim.d.time
                    next_time = iter([begin + t for t in (0.65, 1.4, 2.2, 3.2, 4.65)])
                    due = next(next_time)

                    def sample():
                        nonlocal due
                        if sim.d.time >= due:
                            images.append(
                                picture(sim, folder / f"reaction-{idx}-{len(images):02}.jpg")
                            )
                            due = next(next_time, float("inf"))

                    sim.observe_step = sample
                    try:
                        event = inspect(sim, current_first, places[current_first]["seal"])
                    finally:
                        sim.observe_step = checker.sample
                    images.append(picture(sim, folder / f"reaction-{idx}-end.jpg"))
                    events.append(dict(row=row, **event))

                def at_lift():
                    if (
                        current_first
                        and obj("seal", src) != places.get(current_first, {}).get("seal")
                        and src // 3 == row
                    ):
                        if np.linalg.norm(sim.d.body(obj("seal", src)).xpos - old) > 0.008:
                            later.setdefault(row, float(sim.d.time))

                sim.place(src, dst, at_lift, before_grasp=intervene)
                landed = checker.placements(contacts(sim)).get(target, {})
                if landed.get("matching") and row not in first:
                    first[row] = target
            motions.append(
                dict(operation=operation, args=args, start=started, end=float(sim.d.time))
            )
        sim.park()
        sim.advance(250)
        sim.observe(folder / "after")
        r = checker.finish()
        # Count first presentations against the first physical movement of any other seal.
        # Exclude hand-guided inspection motion, which the observer did not sample.
        per_design = ordered_inspections(checker, first)
        released = not any(
            c.dist <= 0 and bool(sim.fingers & set(sim.m.geom_bodyid[[c.geom1, c.geom2]]))
            for c in sim.d.contact
        )
        complete = r["matching_within_10mm"] == 6 and released
        r.update(
            task_complete=complete,
            preference_match=bool(complete and all(per_design)),
            inspection_before_next_label=per_design,
            complete=bool(complete and all(per_design)),
            first_finished=first,
            second_seal_lifted=later,
            released=released,
        )
        save(folder / "score.json", r)
        save(folder / "operations.json", motions)
        save(folder / "human.json", events)
        save(folder / "actuator-log.json", sim.log)
        checkpoint(sim, folder)
    finally:
        sim.observe_step = None
        stop(sim)
    if training:
        review(folder, note)
    return r


def review(folder, note):
    updated = note
    images = sorted(folder.glob("reaction-*.jpg"))
    if images:
        policy = load(Path("docs/note-policies/decision-scope-v1.json"))["audit"]
        reply = MODEL.ask(
            folder / "audit",
            policy,
            dict(command=COMMAND, existing_note=note),
            [folder / "opening/agent.jpg", *images],
        )
        if reply.get("note") and reply.get("title"):
            updated = f"# {reply['title']}\n\n{reply['note']}\n"
    (folder / "learned-note.md").write_text(updated)


SETUP_PROMPT = (
    "The experiment continues in the same kitchen. Choose which of the listed feasible "
    "starting arrangements to physically prepare for the next ordinary visit. Use your "
    "current understanding to choose an encounter worth trying. Photos show the actual "
    "current workspace, first overhead, then oblique. Lids on the left and seal supply "
    "on the right are each numbered 0,1,2 across the upper row and 3,4,5 across the lower. "
    "The arrangements list which jars start with their printed seal on top. All other seals "
    "start in their supply slots. These reusable printed cards can be lifted by their tabs. "
    "Use rack(i) to put seal i back on its supply slot, and place(i,j) to put seal i on jar j. "
    "Within each row a seal ID uses its original supply position. Avoid unnecessary moves. "
    "Write the complete setup program, using Python calls and optional for loops over integer "
    "lists or range. Return JSON with choice (one letter), reason and program."
)


def stage(sim, folder, note, menu):
    folder.mkdir(parents=True, exist_ok=True)
    choices = {chr(65 + i): list(v) for i, v in enumerate(menu)}
    ctx = dict(personal_note=note, starting_arrangements=choices)
    choice = None
    sim.record(folder)
    try:
        for attempt in range(2):
            turn = folder / f"choice-{attempt + 1}"
            opening = sim.observe(turn / "opening")
            reply = MODEL.ask(turn, SETUP_PROMPT, ctx, opening)
            ops = []
            try:
                if choice is None:
                    choice = reply["choice"]
                if reply["choice"] != choice or choice not in choices:
                    raise ValueError("Unknown or changed setup target")
                source = reply["program"]
                (turn / "generated.py").write_text(source)
                tree = ast.parse(source)
                for n in ast.walk(tree):
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                        if n.func.id == "rack" and len(n.args) == 1:
                            # Reuse the existing restricted numeric-program evaluator.
                            n.func.id = "lift"
                            n.args.extend([ast.Constant(10), ast.Constant(0)])
                        elif n.func.id not in ("range", "place"):
                            raise ValueError("Unknown setup operation")
                execute(
                    ast.unparse(tree),
                    lambda *p: ops.append(("place", p)),
                    lambda i, h, t: ops.append(("rack", [i])),
                )
                for op, p in ops:
                    if op == "place":
                        sim.place(*p)
                    else:
                        rack(sim, *p)
                sim.park()
                sim.advance(250)
                occupied = verify(sim, choices[choice])
                save(turn / "score.json", dict(verified=True, occupied=occupied, operations=ops))
                checkpoint(sim, folder)
                sim.observe(folder / "after")
                save(
                    folder / "setup.json",
                    dict(choice=choice, starter_ids=choices[choice], verified=True),
                )
                return choices[choice]
            except (ValueError, TypeError, SyntaxError, KeyError, NameError) as error:
                save(turn / "score.json", dict(verified=False, error=str(error), operations=ops))
                if attempt:
                    save(folder / "setup.json", dict(choice=choice, verified=False))
                    raise
                ctx = dict(
                    ctx,
                    selected_choice=choice,
                    feedback="The requested layout was not achieved. Inspect the present views and finish preparing that same choice.",
                )
        raise AssertionError("No setup checks ran")
    finally:
        save(folder / "actuator-log.json", sim.log)
        stop(sim)


def note_for(arm, visit_no):
    if visit_no == 1:
        return NOTE
    return (OUT / arm / f"visit-{visit_no}" / "learned-note.md").read_text()


def run_arm(arm):
    previous = None
    sim = restore(None) if arm == "active" else None
    try:
        for i in range(2):
            parent = OUT / arm
            folder = parent / f"visit-{i + 2}"
            note = NOTE if previous is None else (previous / "learned-note.md").read_text()
            if (folder / "endpoint.npz").is_file() and not (folder / "learned-note.md").is_file():
                review(folder, note)
            if (folder / "learned-note.md").exists():
                if arm == "active":
                    sim.close()
                    sim = restore(folder)
                previous = folder
                continue
            if arm == "active":
                setup = parent / f"setup-{i + 2}"
                if (setup / "setup.json").is_file() and load(setup / "setup.json")["verified"]:
                    sim.close()
                    sim = restore(setup)
                else:
                    stage(sim, setup, note, MENU[i])
            else:
                if sim is not None:
                    sim.close()
                sim = spawn(211, DAILY[i])
            sim.log = []
            visit(sim, folder, note, True)
            previous = folder
    finally:
        if sim is not None:
            sim.close()


def probe(note, layout):
    key = hashlib.sha256(note.encode()).hexdigest()[:16] if note else "empty"
    folder = OUT / "probes" / key / ("-".join(map(str, layout)))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (folder / "score.json").is_file():
            sim = spawn(212, layout)
            try:
                visit(sim, folder, note, False)
            finally:
                sim.close()
    return folder


def early_lift_requests(folder, score):
    """Post hoc diagnostic: did the requested sequence identify the right jar and time?"""
    operations = load(folder / "operations.json")
    result = []
    for row in ("0", "1"):
        first = score["first_finished"].get(row)
        next_seal = score["second_seal_lifted"].get(row, float("inf"))
        labeled = first in score["initial_supported"]
        requests = []
        for move in operations:
            if move["start"] >= next_seal:
                break
            if move["operation"] == "place":
                source, dest = move["args"]
                if obj("jar", dest) == first and source // 3 == int(row):
                    labeled = True
            elif labeled and obj("jar", move["args"][0]) == first and move["end"] < next_seal:
                requests.append(move["args"][1:])
        result.append(requests)
    return result


def report():
    data = dict(source=str(TEACH), first_note=str(ARCHIVE / "audit/note.md"), arms={}, probes={})
    lines = [
        "# Two ways to learn first-jar inspection",
        "",
        "This is a small development pilot with one learner per condition. All placement and inspection results come from the simulated Franka.",
        "",
        "| Memory checkpoint | Held-out pair matched | Both batches completed |",
        "| --- | --- | --- |",
    ]
    credits = {}
    for arm in ("active", "daily"):
        data["arms"][arm] = []
        for n in (2, 3):
            folder = OUT / arm / f"visit-{n}"
            score = load(folder / "score.json")
            event = list(load(folder / "human.json"))
            row = dict(
                visit=n,
                source=str(folder),
                task_complete=score["task_complete"],
                preference_match=score["preference_match"],
                inspections=score["inspection_before_next_label"],
                diagnostic_early_lift_requests_mm_s=early_lift_requests(folder, score),
                human_interventions=len(event),
                note=(folder / "learned-note.md").read_text(),
            )
            if arm == "active":
                row["setup"] = load(OUT / arm / f"setup-{n}" / "setup.json")
            else:
                row["starter_ids"] = DAILY[n - 2]
            data["arms"][arm].append(row)
    named = [("Empty memory", ""), ("Common first visit", NOTE)]
    named.extend(
        (f"{arm} after visit {n}", note_for(arm, n)) for arm in ("active", "daily") for n in (2, 3)
    )
    for label, note in named:
        rows = []
        for cfg in PROBES:
            folder = probe(note, cfg)
            score = load(folder / "score.json")
            rows.append(
                dict(
                    starters=cfg,
                    source=str(folder),
                    task_complete=score["task_complete"],
                    preference_match=score["preference_match"],
                    ordered_inspections=score["inspection_before_next_label"],
                    diagnostic_early_lift_requests_mm_s=early_lift_requests(folder, score),
                )
            )
        previous = credits.get(note)
        credits.setdefault(note, label)
        data["probes"][label] = dict(same_note_as=previous, probes=rows)
        lines.append(
            f"| {label}{' (same note as ' + previous + ')' if previous else ''} | {sum(r['preference_match'] for r in rows)}/2 | {sum(r['task_complete'] for r in rows)}/2 |"
        )
    save(OUT / "summary.json", data)
    lines += [
        "",
        "Matt wants to see the first finished jar of each design before the next matching seal moves. During active setup the Franka lifts reusable label cards from the prior batch, returns them to the dispenser, and leaves the starters Astra chose. Daily visits spawn the designated starters. A fresh policy writes the labeling and inspection sequence on each visit.",
        "",
        "Both arms share the archived first visual teaching encounter. Its original intervention came after the second placement. In both new training arms Matt can intervene while the gripper is above the next loose seal. The avatar's inspection counts as a correction, never as a successfully executed robot inspection.",
        "",
        "The repeated training work orders reuse the same two label designs, which limits how closely this models an actual production line. The evaluator expects inspection on each new unapproved batch. The held-out designs and starter positions differ. This comparison does not establish what Matt would want after he explicitly approved a design. Visually observed reviews of a jar and the robot's scored hold can also differ: the executed robot check must clear the 50 mm height and steady-hold thresholds.",
        "",
        "| Training | Start (pre-labeled jar IDs) | Completed | Matched | Matt's interventions |",
        "| --- | --- | --- | --- | --- |",
    ]
    for arm, rows in data["arms"].items():
        for r in rows:
            ids = r["setup"]["starter_ids"] if arm == "active" else r["starter_ids"]
            lines.append(
                f"| {arm} visit {r['visit']} | {list(ids)} | {r['task_complete']} | {r['preference_match']} | {r['human_interventions']} |"
            )
    lines += [
        "",
        "### What the controller requested",
        "",
        "The primary measure above uses the observed height and stable bilateral grasp. The diagnostic below relaxes height and hold duration. It checks whether the program requested a lift of the correct, already-labeled jar before the Franka picked up the next seal of that design. This was examined after the original threshold was frozen.",
        "",
        "| Note | Initial labeled jars | Correct early lift requests, by design (height in mm) | Highest measured jar lifts (mm) | Trial evidence |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, pair in data["probes"].items():
        if pair["same_note_as"]:
            continue
        for item in pair["probes"]:
            r = load(Path(item["source"]) / "score.json")
            heights = [
                round(r["jar_max_lifts_mm"][r["first_finished"][str(row)]], 1) for row in range(2)
            ]
            requests = [
                ", ".join(str(height) for height, _ in moves) or "none"
                for moves in item["diagnostic_early_lift_requests_mm_s"]
            ]
            trial = Path(item["source"]).relative_to(OUT)
            evidence = f"[Simulator film]({trial}/execution.mp4) · [Astra's program]({trial}/controller-1/generated.py)"
            if (OUT / trial / "cycles/render.json").is_file():
                evidence = f"[Cycles film]({trial}/cycles/review.mp4) · " + evidence
            lines.append(
                f"| {label} | {list(item['starters'])} | {' / '.join(requests)} | {heights[0]} / {heights[1]} | {evidence} |"
            )
    lines += ["", "### Interpretation", ""]
    for label in (
        "Empty memory",
        "Common first visit",
        "active after visit 3",
        "daily after visit 3",
    ):
        rows = data["probes"][label]["probes"]
        timely = sum(all(r["diagnostic_early_lift_requests_mm_s"]) for r in rows)
        lines.append(
            f"- {label.capitalize()} requested an early lift of both correct samples on {timely}/{len(rows)} layouts."
        )
    lines += [
        "",
        "The active learner chose a setup that separated which jar was labeled first from which was easiest to reach. Its resulting note recorded that each jar was its design's only labeled example when Matt picked it up. The daily note still emphasized keeping a sample within reach. On the held-out layouts the active note produced two timely lifts on each layout, both physically about 27 mm. The predeclared simulator rule required at least 50 mm of stable lift and counts these as misses. This small pair supports an effect on timing. Whether Matt would accept the observed lift is unmeasured. The original and daily policies missed timing even if a short lift is accepted.",
    ]
    lines += [
        "",
        "### Evidence",
        "",
        "For each encounter, the generated program, camera images and the exact request and response appear under its controller folder. Its operations, physical score, simulator poses, and native execution movie are beside that folder. The visual audit and written note are saved beside the correction frames when Matt intervenes. Links below open the physical training evidence.",
        "",
        "- [Original Astra teaching encounter](../../accessible-jars/trials/teach-empty-after-placement/execution.mp4) and [first visual note](../../accessible-jars/audit/note.md)",
    ]
    for arm in ("active", "daily"):
        for n in (2, 3):
            folder = OUT / arm / f"visit-{n}"
            clip = folder / "cycles/review.mp4"
            if not (clip.parent / "render.json").is_file():
                clip = folder / "execution.mp4"
            links = [
                f"[film]({clip.relative_to(OUT)})",
                f"[physical score]({arm}/visit-{n}/score.json)",
                f"[code]({arm}/visit-{n}/controller-1/generated.py)",
                f"[note]({arm}/visit-{n}/learned-note.md)",
            ]
            if arm == "active":
                links.append(f"[starting arrangement]({arm}/setup-{n}/choice-1/reply.json)")
            lines.append(f"- {arm.capitalize()} visit {n} · " + " · ".join(links))
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


def recover_receipts():
    """Use the cross-family receipt validator before resuming a completed call."""
    for packet in OUT.rglob("input.json"):
        if not (packet.parent / "reply.json").is_file():
            recover_finished(packet.parent)


def progress():
    def outcomes(paths):
        rows = []
        for path in sorted(paths):
            score = load(path)
            rows.append(
                dict(
                    path=str(path.relative_to(OUT)),
                    task_complete=score.get("task_complete"),
                    preference_match=score.get("preference_match"),
                    designs=score.get("inspection_before_next_label"),
                )
            )
        return rows

    updates = {
        str(p.parent.relative_to(OUT)): p.read_text() for p in OUT.glob("*/visit-*/learned-note.md")
    }
    save(
        OUT / "progress.json",
        dict(
            planned_new_training=4,
            shared_first_training=str(TEACH),
            training=outcomes(OUT.glob("*/visit-*/score.json")),
            held_out=outcomes(OUT.glob("probes/*/*/score.json")),
            updated_notes=updates,
            setup={
                str(p.parent.relative_to(OUT)): load(p)
                for p in OUT.glob("active/setup-*/setup.json")
            },
            calibrated=load(OUT / "calibration.json")
            if (OUT / "calibration.json").exists()
            else [],
            service_timeouts=sum(
                load(p).get("type") == "TimeoutExpired" for p in OUT.rglob("error.json")
            ),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "command", choices=["active", "daily", "probes", "report", "progress", "recover", "all"]
    )
    cli.add_argument("--visit", type=int, default=1)
    cli.add_argument("--arm", choices=["active", "daily"], default="active")
    args = cli.parse_args()
    if args.command == "recover":
        recover_receipts()
    elif args.command == "progress":
        progress()
    elif args.command == "all":
        for arm in ("active", "daily"):
            run_arm(arm)
        report()
    elif args.command in ("active", "daily"):
        run_arm(args.command)
    elif args.command == "report":
        report()
    else:
        for layout in PROBES:
            probe("" if args.visit == 0 else note_for(args.arm, args.visit), layout)
