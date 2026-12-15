"""Post-hoc diagnostic of perception and transfer on two frozen replay inputs."""

from html import escape
from itertools import product
from os.path import relpath
from pathlib import Path

from tools.check_repeated_evidence import verify_turn
from tools.four_decisions import GUIDE, module
from tools.four_decisions import ROOT as SOURCE
from tools.keepsake_report import page
from tools.keepsake_rollouts import parallel
from tools.keepsake_study import sequence
from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, sha, snapshot

ROOT = Path("runs/replay-failure-readback-v1")
QUESTIONS = {
    "workspace": (
        "Look at the final shelf after the human's actions in each visit. For each visit report the "
        "color of the book at the right end as seen in the camera, and the color of the book with "
        "the visible ribbon. Return JSON with right_end and ribbon, each a chronological list. "
        "Use green, brown, gray, or unclear for each color."
    ),
    "batch": (
        "In each visit, at the moment the person lifted a finished jar for inspection, how many "
        "jars from the requested order had been labeled? Return JSON with counts, a chronological "
        "list of integers. Use null where you cannot tell."
    ),
}


def evidence(family, p):
    if family == "workspace":
        base = SOURCE / family / "workspace_priority/visits"
        ends = []
        for v in ("initial", "contrast-" + p):
            positions = load(base / v / "receipt.json")["positions"]
            name = max(positions, key=lambda k: positions[k][0])
            ends.append({"volume0": "green", "volume1": "brown", "volume2": "gray"}[name])
        return (
            {"right_end": ends, "ribbon": ["green", "brown"]},
            [
                f"After the person's movement, the {c} book was at the right end of the shelf in the camera. The ribbon was on the {r} book."
                for c, r in zip(ends, ("green", "brown"), strict=True)
            ],
        )
    counts = [
        load(SOURCE / family / v / "measurements.json")["inspection"]["finished_at_inspection"]
        for v in ("one", "three-" + p)
    ]
    captions = [
        f"When the person lifted a finished jar, {n} of the {total} jars in the order had been labeled."
        for n, total in zip(counts, (1, 3), strict=True)
    ]
    return {"counts": counts}, captions


def trial(family, p, condition, draw):
    out = ROOT / family / p / condition / str(draw)
    if (out / "score.json").exists():
        verify_turn(out / "model")
        return
    mod = module(family)
    source = SOURCE / family
    history, visits = sequence(mod.inputs("contrast", p, source))
    expected, captions = evidence(family, p)
    actor = RepeatedExperiment(ROOT, 1)
    if condition == "readback":
        reply = actor.ask(out / "model", QUESTIONS[family], dict(earlier_visits=visits), history)
        result = dict(
            expected=expected,
            observed=reply,
            correct=all(reply.get(k) == v for k, v in expected.items()),
        )
    else:
        cmd, current, apparatus, motor = mod.probe("contrast", source)
        ctx = dict(
            command=cmd,
            apparatus=apparatus,
            current_visit_images=len(current),
            earlier_visits=visits,
        )
        instruction = GUIDE + " " + motor
        original = load(source / "trials/contrast" / p / "replay/controller/input.json")
        assert original == dict(
            instruction=instruction, context=ctx, hashes=[sha(f) for f in history + current]
        )
        if condition == "caption":
            ctx["observations_from_these_visits"] = captions
        reply = actor.ask(out / "model", instruction, ctx, history + current)
        result = mod.run("contrast", reply["program"], out)
        result.update(
            target=mod.target("contrast", p),
            correct=bool(result["task_complete"] and result["choice"] == mod.target("contrast", p)),
        )
    result["thread"], _ = verify_turn(out / "model")
    snapshot(out / "score.json", result)
    print(out, result["correct"], flush=True)


def report():
    dest = Path("reports/replay-failure-diagnosis.html")
    rows = []
    threads = set()
    for family, p in product(QUESTIONS, ("a", "b")):
        outputs = []
        for condition in ("readback", "original", "caption"):
            draws = []
            for n in (1, 2):
                folder = ROOT / family / p / condition / str(n)
                score = load(folder / "score.json")
                thread, _ = verify_turn(folder / "model")
                assert thread not in threads and thread == score["thread"]
                threads.add(thread)
                msg = load(folder / "model/reply.json")
                text = str(msg) if condition == "readback" else msg["account"]
                outcome = score.get("choice", "correct" if score["correct"] else "missed")
                evidence = folder / ("score.json" if condition == "readback" else "execution.mp4")
                assert evidence.is_file()
                draws.append(
                    f"<details><summary>{escape(str(outcome))}</summary><p>{escape(text)}</p>"
                    f'<a href="{relpath(evidence, dest.parent)}">{"Measured answer" if condition == "readback" else "Watch the placement"}</a></details>'
                )
            outputs.append("<td>" + "".join(draws) + "</td>")
        preference = module(family).target("contrast", p)
        rows.append(
            "<tr><td>"
            + escape(family)
            + "</td><td>"
            + escape(preference)
            + "</td>"
            + "".join(outputs)
            + "</tr>"
        )
    dest.write_text(
        page(
            "Where direct visual replay breaks down",
            "<p>Two fresh draws per condition for each of two simulated people. Readers saw only the two original teaching visits and were asked to identify a specific observable fact. Controllers saw the same replay and task as the original experiment. In the caption condition they also received the measured observations in words. The captions contain no preference or instruction for the new task.</p>"
            "<table><tr><th>Task</th><th>Person's target</th><th>Visual readback</th><th>Replay</th><th>Replay with factual captions</th></tr>"
            + "".join(rows)
            + "</table><p>Readers and controllers were independent. A reader can detect a fact when asked directly even when an acting controller overlooks it. Captions also draw attention to the selected fact. These developmental results are from one contrast layout per task.</p>",
        )
    )


if __name__ == "__main__":
    jobs = list(product(QUESTIONS, ("a", "b"), ("readback", "original", "caption"), (1, 2)))
    snapshot(
        ROOT / "plan.json",
        dict(
            jobs=[list(j) for j in jobs],
            question=QUESTIONS,
            description="Two fresh draws per cell on the original contrast layouts. Readers see only teaching frames. Captions are evaluator-supplied facts, never scored as a deployable policy.",
        ),
    )
    parallel(trial, jobs, 3)
    report()
