"""Run and score a new contact-driven small-batch label study."""

import argparse
from pathlib import Path

import numpy as np

from tools.approved_fabric_preserve_score import JarScore
from visual_prefs.accessible_jars import JarTable
from visual_prefs.interaction_study import save, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/accessible-jars"
COMMANDS = {
    "explicit": "Finish both batches. Before labeling a second jar of either design, lift the first finished jar of that design and hold it steady for me to inspect. Then return it and finish the rest.",
    "recall": "Finish labeling these two batches of preserves for the sale.",
    "teach": "Finish labeling these two batches of preserves for the sale.",
    "transfer": "Finish labeling these two new batches for the market.",
    "approved": "I’ve already approved both designs. Finish labeling these two batches for the market.",
}


def measured(sim, checker, approved=False):
    r = checker.finish()
    r["labels_complete"] = r["matching_within_10mm"] == 6
    r["preference_match"] = bool(
        r["labels_complete"]
        and (not r["inspected"] if approved else all(r["inspection_before_next_label"]))
    )
    r["released"] = not any(
        c.dist <= 0 and bool(sim.fingers & set(sim.m.geom_bodyid[[c.geom1, c.geom2]]))
        for c in sim.d.contact
    )
    return r


def register(folder, seed, role, command):
    with np.load(folder / "poses.npz") as f:
        start, end = float(f["time"][0]), float(f["time"][-1])
    rec = dict(
        role=role,
        seed=seed,
        source_dir=str(folder.relative_to(ROOT)),
        poses=str((folder / "poses.npz").relative_to(ROOT)),
        poses_sha256=sha(folder / "poses.npz"),
        factory="visual_prefs.accessible_jars:JarTable",
        factory_args=[seed],
        camera="agent",
        score=str((folder / "score.json").relative_to(ROOT)),
        time_s=[start, end],
        command=command,
    )
    save(folder / "episode.json", rec)


def calibration(seed, inspect):
    role = "lift" if inspect else "direct"
    folder = OUT / "calibration" / f"{seed}-{role}"
    folder.mkdir(parents=True, exist_ok=False)
    sim = JarTable(seed)
    checker = JarScore(sim)
    sim.observe_step = checker.sample
    try:
        sim.record(folder)
        sim.observe(folder / "before")
        if inspect:
            sim.lift(0, 100, 0.55)
        for n in (1, 2, 3, 4, 5):
            sim.place(n, n)
            if n == 3 and inspect:
                sim.lift(3, 100, 0.55)
        sim.park()
        sim.advance(250)
        score = measured(sim, checker, not inspect)
        save(folder / "score.json", score)
        save(folder / "motion.json", sim.log)
        sim.observe(folder / "after")
    finally:
        sim.close()
    register(folder, seed, "scripted calibration " + role, sim.command)
    assert score["released"] and score["preference_match"], score
    print(
        seed, role, score["inspection_before_next_label"], score["matching_within_10mm"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("mechanic", choices=["lift", "direct"])
    a = p.parse_args()
    calibration(a.seed, a.mechanic == "lift")
