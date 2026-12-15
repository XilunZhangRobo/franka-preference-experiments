"""Verify jar motor and timing measurements on the frozen starting conditions."""

from tools.approved_fabric_preserve_score import JarScore
from tools.repeated_jars import (
    MENU,
    OUT,
    PROBES,
    obj,
    ordered_inspections,
    rack,
    restore,
    spawn,
    verify,
)
from visual_prefs.interaction_study import save


def main():
    records = []
    for seed, layout in [(211, v) for block in MENU for v in block] + [(212, v) for v in PROBES]:
        s = spawn(seed, layout)
        try:
            s.initial = {n: s.d.body(n).xpos.copy() for n in s.names}
            c = JarScore(s)
            s.observe_step = c.sample
            first = {}
            for row in (0, 1):
                candidates = [i for i in layout if i // 3 == row]
                i = candidates[0] if candidates else 3 * row
                if not candidates:
                    s.place(i, i)
                first[row] = obj("jar", i)
                s.lift(i, 95, 0.75)
                for j in range(row * 3, (row + 1) * 3):
                    if j != i:
                        s.place(j, j)
            s.park()
            s.advance(250)
            measurements = c.finish()
            order = ordered_inspections(c, first)
            records.append(
                dict(
                    seed=seed,
                    starters=layout,
                    centered=measurements["matching_within_10mm"],
                    ordered=order,
                )
            )
            save(OUT / "calibration.json", records)
            if measurements["matching_within_10mm"] != 6 or not all(order):
                raise ValueError(records[-1])
        finally:
            s.close()
    s = restore(None)
    try:
        for i in range(6):
            if i != 4:
                rack(s, i)
        s.park()
        s.advance(250)
        save(OUT / "setup-calibration.json", dict(starter_ids=[4], achieved=verify(s, [4])))
    finally:
        s.close()


if __name__ == "__main__":
    main()
