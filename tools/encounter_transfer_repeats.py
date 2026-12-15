"""Repeat the distinguishing second visit with fresh writers and fresh controllers."""

import random
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from tools import encounter_transfer as e
from visual_prefs.interaction_study import snapshot


def main():
    snapshot(
        e.ROOT / "draws/registration.json",
        dict(
            question="How reproducible is transfer from the same two visits across fresh model calls?",
            design="All five families, layout zero each, both profiles, first then distinguishing visit. "
            "Two additional independent draws for replay and for the full note-writer/controller pipeline. "
            "The first draw is the corresponding original learning trial. No prompts or images change. "
            "Fresh notes and distinct controller sessions are required on each draw. No optional stopping.",
            timing="Supplemental diagnostic specified after inspecting the primary learning curves.",
            limitation="Three model draws on the same held-out scene share a person and history. "
            "They test sensitivity to sampling, without adding new independent participants.",
        ),
    )
    cells = list(product(e.CORE, "ab", ("structured", "replay"), ("repeat-1", "repeat-2")))
    random.Random("draw-robustness-informative-second").shuffle(cells)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda t: e.cell(t[0], 0, t[1], t[2], "d", t[3]), cells))


if __name__ == "__main__":
    main()
