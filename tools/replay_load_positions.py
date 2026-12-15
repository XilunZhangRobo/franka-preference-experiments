"""Reinsert the same relevant visit at prospectively randomized positions."""

import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from tools.replay_load import BLOCKS, ROOT, TASKS, trial
from visual_prefs.interaction_study import snapshot

DEST = ROOT / "random-position"
LEVELS = (8, 32, 100, 200, 420)
SEED = 7610441


def schedule():
    rng = random.Random(SEED)
    rows = []
    for t in TASKS:
        for n in LEVELS:
            blocks = list(BLOCKS)
            rng.shuffle(blocks)
            for band, block in enumerate(blocks):
                # Divide all n+1 possible positions, including both ends, into
                # three nearly equal, disjoint ranges, using one-based slots.
                lo = 1 + band * (n + 1) // 3
                hi = (band + 1) * (n + 1) // 3
                rows.append(
                    dict(
                        task=t,
                        added=n,
                        background_block=block,
                        band=band + 1,
                        admissible_slots=[lo, hi],
                        slot=rng.randint(lo, hi),
                    )
                )
    return rows


def run():
    rows = schedule()
    snapshot(
        DEST / "design.json",
        dict(
            seed=SEED,
            slots_are_one_based=True,
            assignments=rows,
            comparison="For every task and load, choose one uniformly random slot in each third, randomly assigning the thirds to the original three background orders. The two opposite profiles use the same slot. Keep every other image, historical task command, background order, current request, program interface and judge unchanged. Reuse the original one-visit and no-history endpoints.",
            outcome="Six fresh physical decisions per task/load. Compare to fixed positions on the identical background and to cold. Fresh draws introduce sampling variation.",
        ),
    )
    work = [(r, p) for r in rows for p in ("a", "b")]
    random.Random(SEED + 1).shuffle(work)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {}
        for r, p in work:
            j = (r["task"], p, r["background_block"], str(r["added"]))
            f = pool.submit(trial, j, DEST / "trials", position=r["slot"] - 1)
            futures[f] = j
        failures = []
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                failures.append(futures[f])
                print("Unscored randomized trial", futures[f], repr(exc)[:240], flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} randomized trials need an infrastructure check")


if __name__ == "__main__":
    run()
