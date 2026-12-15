"""Development pilot on four different decisions, with paired profiles and fresh controls."""

import argparse
import hashlib
import json
from importlib import import_module
from itertools import product
from pathlib import Path

from tools.check_repeated_evidence import verify_turn
from tools.keepsake_rollouts import METHODS, TIERS, parallel
from tools.keepsake_study import WRITER, sequence
from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, sha, snapshot

ROOT = Path("runs/four-decisions-v1")
MODULES = {
    "workspace": "workspace_priority",
    "surface": "active_surface",
    "material": "material_identity",
    "batch": "batch_review",
}
PROFILES = ("a", "b")
GUIDE = (
    "Use the visible scene and any supplied history to carry out the current request. "
    "Return JSON with program (plain Python) and account (briefly identify the action, "
    "the observable clue or note you used, and anything still uncertain). "
    "Earlier visits, if present, are in chronological order. Current views follow."
)


def module(name):
    return import_module("tools.bench_" + MODULES[name])


def notes(mod, path, tier, profile, method):
    visits = mod.inputs(tier, profile, path)
    previous = ""
    chain = []
    for i in range(len(visits)):
        frames, segments = sequence(
            visits[i : i + 1] if method == "incremental" else visits[: i + 1]
        )
        ctx = dict(previous_note=previous, visits=segments)
        # Identical writer inputs share the frozen note, even across tiers.
        digest = hashlib.sha256(
            json.dumps([WRITER, ctx, [sha(f) for f in frames]], sort_keys=True).encode()
        ).hexdigest()
        folder = path / "writers" / digest
        reply = RepeatedExperiment(path, 1).ask(folder, WRITER, ctx, frames)
        verify_turn(folder)
        previous = reply["note"].strip()
        (folder / "note.md").write_text(previous + "\n")
        chain.append(digest)
    snapshot(path / "chains" / tier / profile / (method + ".json"), chain)
    return previous


def run_cell(mod, path, tier, profile, method):
    explicit = method == "explicit"
    folder = path / ("controls" if explicit else "trials") / tier / profile / method
    if (folder / "score.json").exists():
        verify_turn(folder / "controller")
        return
    cmd, current, apparatus, motor = mod.probe(tier, path)
    if not current or not all(f.is_file() for f in current):
        raise ValueError(f"Missing current images: {path} {tier}")
    ctx = dict(command=cmd, apparatus=apparatus, current_visit_images=len(current))
    history = []
    target = mod.target(tier, profile)
    if explicit:
        ctx["personal_note"] = mod.oracle(tier, profile)
        options = (
            mod.alternatives(tier)
            if hasattr(mod, "alternatives")
            else [mod.target("contrast", p) for p in PROFILES]
        )
        target = options[PROFILES.index(profile)]
    elif method == "replay":
        history, ctx["earlier_visits"] = sequence(mod.inputs(tier, profile, path))
    elif method != "empty":
        key = load(path / "chains" / tier / profile / (method + ".json"))[-1]
        ctx["personal_note"] = (path / "writers" / key / "note.md").read_text().strip()
    reply = RepeatedExperiment(path, 1).ask(
        folder / "controller", GUIDE + " " + motor, ctx, history + current
    )
    thread, n = verify_turn(folder / "controller")
    if n != len(history) + len(current):
        raise ValueError("Incomplete input")
    code = reply["program"]
    (folder / "generated.py").write_text(code + "\n")
    try:
        result = mod.run(tier, code, folder)
    except (ValueError, TypeError, KeyError, SyntaxError, IndexError, ArithmeticError) as e:
        # A malformed returned policy is a measured failure. Keep the original turn.
        result = dict(task_complete=False, choice=None, execution_error=repr(e))
    result.update(
        preference_match=bool(result["task_complete"] and result["choice"] == target),
        target=target,
        thread=thread,
    )
    snapshot(folder / "score.json", result)
    print(folder, result["task_complete"], result["choice"], flush=True)


def study(name, phase):
    path = ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    mod = module(name)
    snapshot(
        path / "plan.json",
        dict(
            design="One fixed held-out layout per tier. Both people see identical current scenes. One fresh controller per cell. Developmental data.",
            tiers=list(TIERS),
            methods=list(METHODS),
            targets={t: [mod.target(t, p) for p in PROFILES] for t in TIERS},
            controller=GUIDE,
            writer=WRITER,
        ),
    )
    if phase == "prepare":
        mod.prepare(path)
    elif phase == "controls":
        parallel(
            run_cell,
            [(mod, path, t, p, "explicit") for t, p in product(("clear", "contrast"), PROFILES)],
            2,
        )
    else:
        for t, p in product(("clear", "contrast"), PROFILES):
            control = load(path / "controls" / t / p / "explicit/score.json")
            if not control["task_complete"]:
                raise ValueError(f"Control failed to complete: {name} {t} {p}")
        for t, p, m in product(TIERS, PROFILES, ("incremental", "full")):
            notes(mod, path, t, p, m)
        parallel(
            run_cell, [(mod, path, t, p, m) for t, p, m in product(TIERS, PROFILES, METHODS)], 3
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=MODULES)
    parser.add_argument("phase", choices=("prepare", "controls", "main"))
    args = parser.parse_args()
    study(args.family, args.phase)
