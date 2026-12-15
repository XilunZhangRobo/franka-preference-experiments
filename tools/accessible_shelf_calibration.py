"""Evaluator-only mechanical gate. No learned policy or preference evidence."""

import argparse
import json
from pathlib import Path

from visual_prefs.accessible_shelf import SHELF_Y, SOURCE_Y, ShelfTable, carry

OUT = Path("runs/accessible_shelf")


def run(kind, seed):
    p = OUT / "mechanical" / f"{kind}-{seed}"
    p.mkdir(parents=True, exist_ok=True)
    s = ShelfTable(kind, seed)
    try:
        rows = []
        for i, (x, n) in enumerate(zip(s.scene.slots, s.names)):
            carry(
                s,
                x * 1000,
                SOURCE_Y * 1000,
                x * 1000,
                SHELF_Y * 1000,
                70 if kind == "books" else 56,
                90 if kind == "books" else 0,
                19,
            )
            rows.append(dict(moved=n, supported=s.support(), end=s.d.body(n).xpos.copy().tolist()))
            (p / "result.json").write_text(
                json.dumps(dict(rows=rows, metrics=s.metrics()), indent=2)
            )
            print(kind, seed, i, n, rows[-1], flush=True)
    finally:
        s.close()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("kind")
    a.add_argument("seed", type=int)
    args = a.parse_args()
    run(args.kind, args.seed)
