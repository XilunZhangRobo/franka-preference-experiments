"""Matched first-draw replications and visual-history ablations on the work-first profile."""

from itertools import product
from pathlib import Path

from tools.check_repeated_evidence import verify_turn
from tools.keepsake_rollouts import INSTRUCTION, opening, packing, parallel, visits
from tools.keepsake_study import ROOT as SOURCE
from tools.keepsake_study import sequence
from tools.ordering_curriculum import run_program
from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, snapshot

ROOT = Path("runs/keepsake-replications-v1")
N = 3
CONDITIONS = {
    "clear": ("empty", "all-visits", "first-only", "later-only"),
    "routine": ("empty", "incremental", "full"),
}


def trial(tier, method, draw):
    dest = ROOT / tier / method / str(draw)
    if (dest / "score.json").exists():
        verify_turn(dest / "controller")
        return
    packet, current = opening("a", tier == "clear")
    imgs = []
    if tier == "clear" and method != "empty":
        history = visits("print", False)
        if method == "first-only":
            history = history[:1]
        elif method == "later-only":
            history = history[1:]
        imgs, packet["earlier_visits"] = sequence(history)
    elif method in ("incremental", "full"):
        f = SOURCE / "writers" / "mixed" / "print" / method / "2/note.md"
        packet["personal_note"] = f.read_text().strip()
    reply = RepeatedExperiment(ROOT, 1).ask(
        dest / "controller", INSTRUCTION, packet, imgs + current
    )
    thread, _ = verify_turn(dest / "controller")
    orig = {"all-visits": "replay"}.get(method, method)
    if method not in ("first-only", "later-only"):
        old = SOURCE / "cells" / tier / "print/a" / orig / "controller/input.json"
        if load(old) != load(dest / "controller/input.json"):
            raise ValueError("Replicate did not receive the archived input")
    sim = packing("a", tier == "clear")
    try:
        sim.record(dest)
        status, moves = run_program(sim, reply["program"])
        result = sim.metrics()
    finally:
        sim.close()
    goal = "item0" if tier == "clear" else "item1"
    result.update(
        thread=thread,
        moves=moves,
        status=status,
        target=goal,
        preference_match=result["task_complete"] and result["protected"] == goal,
    )
    snapshot(dest / "score.json", result)
    print(dest, result["protected"], flush=True)


if __name__ == "__main__":
    jobs = [
        (t, m, i) for t, methods in CONDITIONS.items() for i, m in product(range(1, N + 1), methods)
    ]
    ROOT.mkdir(parents=True, exist_ok=True)
    snapshot(
        ROOT / "plan.json",
        dict(
            layout="a",
            profile="print",
            jobs=[list(j) for j in jobs],
            decision="Three fresh draws per input. Include every executed program. Original trials separate.",
        ),
    )
    parallel(trial, jobs, 3)
