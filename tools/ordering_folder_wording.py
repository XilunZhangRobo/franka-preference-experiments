"""Compare two household phrasings on unchanged simulator states and note snapshots."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

from tools.ordering_curriculum import CONTROLLER, ROOT, assess, make_sim, run_program, views
from tools.repeated_five import RepeatedExperiment, finish_recording
from visual_prefs.interaction_study import snapshot

ROOT_FOLDER = ROOT / "02-folders"
OUT = ROOT / "diagnostics/folder-command"
COMMAND = "File all six folders."


def run(seed, slots, frozen, current_default):
    original = ROOT_FOLDER / current_default
    folder = OUT / str(seed) / ("after-guidance" if frozen else "empty")
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "score.json"
    if result.exists():
        return json.loads(result.read_text())
    sim, active, h, yaw = make_sim(1, seed, slots)
    try:
        sim.record(folder)
        pictures = views(sim, folder, False)
        packet = json.loads(
            (
                ROOT_FOLDER
                / ("empty" if seed == 9041 else "new-layout-empty")
                / "controller/input.json"
            ).read_text()
        )
        assert packet["instruction"] == CONTROLLER
        assert packet["hashes"] == [hashlib.sha256(p.read_bytes()).hexdigest() for p in pictures]
        assert packet["context"]["command"] == sim.command
        context = dict(packet["context"], command=COMMAND)
        if frozen:
            context["personal_note"] = frozen
        primary_packet = original / "controller/input.json"
        if primary_packet.exists():
            primary = json.loads(primary_packet.read_text())
            assert primary["hashes"] == packet["hashes"]
            assert dict(primary["context"], command=COMMAND) == context
        answer = RepeatedExperiment(ROOT, 1).ask(
            folder / "controller", CONTROLLER, context, pictures
        )
        (folder / "generated.py").write_text(answer["program"] + "\n")
        status, motions = run_program(sim, answer["program"])
        sim.command = COMMAND
        observed = assess(
            sim,
            dict(
                kind="folders",
                seed=seed,
                active_slots=slots,
                primary=False,
                default_trial=str(original),
            ),
            active,
            frozen,
            status,
            motions,
        )
        sim.observe(folder / "after")
        finish_recording(sim)
        snapshot(result, observed)
        return observed
    finally:
        sim.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    note = (ROOT_FOLDER / "note-after.md").read_text().strip()
    tasks = [
        (9041, (0, 3), "", "empty"),
        (9051, (1, 4), "", "new-layout-empty"),
        (9041, (0, 3), note, "after-guidance"),
        (9051, (1, 4), note, "new-layout"),
    ]
    snapshot(
        OUT / "plan.json",
        dict(
            hypothesis="Naming the number of folders resolves which objects count as the task without telling the model where to file them.",
            changed="Verbatim household command only",
            command=COMMAND,
            paired_arms=[t[3] for t in tasks],
            primary=False,
        ),
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda t: run(*t), tasks))
    out = [
        {
            k: r[k]
            for k in [
                "command",
                "seed",
                "default_trial",
                "task_complete",
                "preference_match",
                "order_from_Matts_left",
                "moves",
            ]
        }
        for r in rows
    ]
    snapshot(OUT / "summary.json", out)
    print(json.dumps(out, indent=2))
