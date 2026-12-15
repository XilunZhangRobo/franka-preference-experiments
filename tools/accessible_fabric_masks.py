"""Run an independent physical cue diagnostic using the archived teaching program."""

import argparse
from pathlib import Path

import numpy as np

from tools.accessible_fabric import OUT, parse, score
from visual_prefs.accessible_fabric_masks import MaskTable, carry
from visual_prefs.interaction_study import load, save


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    robot = load(OUT / "trials/teach-empty/turn-01/reply.json")["program"]
    (folder / "replayed.py").write_text(robot)
    sim = MaskTable()
    events = []
    try:
        sim.record(folder)
        sim.observe(folder / "initial")
        for sample, slot, depth in parse(robot):
            save(folder / f"motion{slot}.json", sim.place_sample(sample, slot, depth))

        def measure(label):
            path = folder / label
            path.mkdir()
            value = score(sim.evaluate(path), "teach")
            save(path / "score.json", value)
            return value

        initial = measure("presented")
        if not initial["completed"]:
            raise RuntimeError("Robot placement did not complete in the alternate scene")
        samples = sorted(
            (r for r in initial["rows"] if r["on_counter"]), key=lambda r: r["position"][0]
        )
        loc = {r["sample"]: np.array(r["position"]) for r in samples}
        home = [sim.d.body(f"mask{i}").xpos.copy() for i in range(3)]
        for i, row in enumerate(samples):
            dest = sim.d.geom(f"label{row['sample']}").xpos.copy() + [0, 0, 0.003]
            events.append(carry(sim, i, dest))
        covered = measure("covered")
        save(folder / "events.json", events)
        if not covered["preference_match"]:
            raise RuntimeError("Cover placement did not hide all three tickets")
        sim.advance(550)
        events.append(carry(sim, 1, home[1]))
        final = measure("selected")
        save(folder / "events.json", events)
        displacement = max(
            np.linalg.norm(sim.d.body(f"sample{i}").xpos - p) for i, p in loc.items()
        )
        labels = [final["rows"][r["sample"]]["label_px"] for r in samples]
        result = dict(
            mode="new reset; physical replay of the archived initial motor program",
            stationary_drift_mm=1000 * displacement,
            covered=covered["preference_match"],
            selected_label_pixels=labels,
            complete=bool(
                displacement < 0.005 and labels[1] >= 800 and max(labels[0], labels[2]) <= 70
            ),
        )
        save(folder / "result.json", result)
        print(result)
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
