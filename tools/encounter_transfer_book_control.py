"""Test the same held-out desks after exchanging only the binding colors."""

import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from tools import encounter_transfer as e
from visual_prefs.interaction_study import snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--third-visit", action="store_true")
    final = parser.parse_args().third_visit
    snapshot(
        e.ROOT / "book-control/registration.json",
        dict(
            question="Does transfer after two visits survive a binding-color swap?",
            fixture="For each original held-out desk, exchange the blue and terracotta covers. "
            "Keep both titles, pickup sites, handled identity, bookmark, mat, commands and "
            "person-specific target identical. Independent model draws per layout.",
            history="Same original first and distinguishing second demonstrations. No new teaching, "
            "no probe feedback. Fresh replay and structured-note controls at each of four "
            "recolored desks. Score both opposed people. An independently scored empty controller "
            "on each color variant tests the default under the new paints.",
            timing="Supplemental control added after inspecting the scene design and before the recolored runs.",
        ),
    )
    for layout in range(4, 8):
        e.s.opening("books", layout)
        e.controls("books", layout)
    if final:
        snapshot(
            e.ROOT / "book-final/registration.json",
            dict(
                motivation="Replay moved from zero to four paired passes on the four original desks "
                "when a third visit was supplied. This post-hoc falsification test asks "
                "whether this finding survives the same binding swap under both visit orders.",
                budget="4 desks x 2 profiles x 2 memory methods x 2 visit orders. Same frozen "
                "histories, original notes, tasks, physical scorer. Fresh controller per cell.",
            ),
        )
        tasks = list(product(range(4, 8), "ab", ("replay", "structured"), ("du", "ud")))
    else:
        tasks = list(product(range(4, 8), "ab", ("replay", "structured", "empty"), ["d"]))
    random.Random("desk-binding-control").shuffle(tasks)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(
            pool.map(
                lambda t: e.cell("books", *t, "book-color-final" if final else "book-color"), tasks
            )
        )


if __name__ == "__main__":
    main()
