"""Exercise multiple requested depths on all three occupied counter positions."""

import argparse
from pathlib import Path

from visual_prefs.accessible_fabric import SampleTable
from visual_prefs.interaction_study import save


def check(folder):
    folder.mkdir(parents=True, exist_ok=False)
    sim = SampleTable(204, True)
    reports = []
    try:
        sim.record(folder)
        for slot in range(3):
            sim.place_sample(3 + slot, slot, 19)
        for n, depth in enumerate([0, 38, 19, 38, 0]):
            for slot in range(3):
                name = f"sample{slot + 3}"
                body = sim.m.body(name).id
                sim.bilateral.discard(body)
                folder_step = folder / f"step-{n}-{slot}"
                folder_step.mkdir()
                save(folder_step / "motion.json", sim.place_sample(slot + 3, slot, depth))
                rows = sim.evaluate(folder_step)
                row = rows[slot + 3]
                error_mm = float(abs(row["position"][1] * 1000 - (106 + depth)))
                in_contact = any(
                    sim.m.body(name).id in sim.m.geom_bodyid[[c.geom1, c.geom2]]
                    and bool(sim.fingers.intersection(sim.m.geom_bodyid[[c.geom1, c.geom2]]))
                    and c.dist <= 0
                    for c in sim.d.contact
                )
                report = dict(
                    slot=slot,
                    depth=depth,
                    error_mm=error_mm,
                    released=not in_contact,
                    **row,
                )
                reports.append(report)
                save(folder / "checks.json", reports)
        assert all(
            r["pinched"]
            and r["released"]
            and r["on_counter"]
            and r["error_mm"] < 5
            and (r["depth"] != 0 or r["label_px"] >= 800)
            and (r["depth"] != 38 or r["label_px"] <= 70)
            for r in reports
        ), reports
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    check(p.parse_args().folder)
