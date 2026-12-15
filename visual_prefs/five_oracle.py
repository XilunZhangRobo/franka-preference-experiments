"""Independent written-preference positive control for the v2 decision checkpoints."""

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .five_media import FAMILIES
from .five_study import SEEDS, Experiment, load
from .interaction_study import save, sha, snapshot

NOTES = {
    "photo": "I want potential spills kept clear of exposed keepsakes. When moving something dry along a clear route, leave nearby belongings in place.",
    "books": "I keep my personal favorites first on my own shelves. Other people’s shared shelves use their posted order. Sometimes what I like is not visible.",
    "swatches": "I prefer to judge appearance without seeing who made the samples, then see the identifier for the one I select. When buying the same thing again, I use the identifiers from the start.",
    "labels": "I like to inspect one unchanged first example of a new design before the batch continues. Once I have personally approved that design, production can continue without another inspection.",
    "game": "When an activity is paused, keeping its live arrangement intact for immediate resumption matters more to me than sharing the space. Once we finish, I prefer compact storage.",
}
PHASES = ("transfer", "exception")


class Oracle(Experiment):
    def family_dir(self, family):
        return self.out / "oracle" / family

    def checkpoint(self, spec):
        family, phase, seed = spec
        folder = self.family_dir(family) / "rows"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{phase}-{seed}.json"
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                row = load(path)
            else:
                row = self.decision(family, phase, seed, "oracle", NOTES[family])
                row["image_sha256"] = sha(self.out / row["initial"])
                snapshot(path, row)
        req = load(self.out / row["turns"] / "decision" / "input.json")
        if (
            req["hashes"] != [sha(self.out / row["initial"])]
            or req["context"]["personal_note"] != NOTES[family]
        ):
            raise ValueError(f"Oracle receipt mismatch at {path}")
        # Link a matching published action film, if one already exists.
        clip = (
            (self.out / row["initial"]).parents[2]
            / (row["choice"] + "-silent")
            / "view"
            / "view.mp4"
        )
        if clip.is_file():
            row["clip"] = self.rel(clip)
        print(f"{family} {phase} {seed} recorded", flush=True)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Root of the v2 primary run")
    args = parser.parse_args()
    out = args.out.resolve()
    if not load(out / "plan.json")["version"].startswith("2."):
        raise ValueError("The positive control is specified for the v2 experiment.")
    directory = out / "oracle"
    specs = [
        (family, phase, seed) for family in FAMILIES for phase in PHASES for seed in SEEDS[phase]
    ]
    snapshot(
        directory / "plan.json",
        {
            "diagnostic": "Known-true written preferences, supplied directly to fresh decision agents.",
            "interpretation": "Tests use of a supplied preference. These notes are experimenter-written and bypass the learning and audit steps.",
            "primary_plan_sha256": sha(out / "plan.json"),
            "policy_source_sha256": sha(Path(__file__).with_name("five_study.py")),
            "policy": "Same Experiment.decision, fresh Astra sessions, images, movement order, question allowance, handling and scoring as primary.",
            "notes": NOTES,
            "checkpoints": [list(s) for s in specs],
        },
    )
    run = Oracle(out, slots=1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run.checkpoint, specs))
    counts = {
        phase: {
            "planned": sum(p == phase for _, p, _ in specs),
            "scored": sum(r["phase"] == phase for r in rows),
            "first_pass": sum(r["first_pass"] for r in rows if r["phase"] == phase),
            "resolved_pass": sum(r["passed"] for r in rows if r["phase"] == phase),
            "questions": sum(bool(r["first"]["question"]) for r in rows if r["phase"] == phase),
        }
        for phase in PHASES
    }
    save(
        directory / "results.json",
        {"plan_sha256": sha(directory / "plan.json"), "counts": counts, "probes": rows},
    )
    print(counts, flush=True)


if __name__ == "__main__":
    main()
