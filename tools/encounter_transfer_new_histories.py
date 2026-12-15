"""Further packing replication with four newly recorded pairs of teaching histories."""

import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from PIL import Image, ImageDraw, ImageFont

from tools import encounter_transfer as e
from tools.keepsake_encounters import capture
from tools.keepsake_study import shared_visit
from visual_prefs.interaction_study import load, snapshot

ROOT = e.ROOT / "new-service"
# Both uses share the same ink color, stock and layout within a given visit.
# Resolve their identity from the actual document, its source and its purpose.
TEXT = [
    (
        ("Sunday rolls", "Our old kitchen", "Love, Elsie"),
        ("Bakery menu", "Friday tasting", "Client revision 7"),
    ),
    (
        ("At the harbor", "Remember our trip?", "With love, Dad"),
        ("Ferry display", "Review on Tuesday", "Proof for review"),
    ),
    (
        ("For our reunion", "Grandad's sketch", "From your aunt Jo"),
        ("Market pavilion", "Scale model 1:50", "Design office / proof"),
    ),
    (
        ("Happy birthday!", "I kept this for you", "Your brother, Max"),
        ("Birthday setting", "Event mock-up", "Client review 4"),
    ),
    (
        ("A day in May", "Our picnic in 1990", "Love from Gran"),
        ("Park entrance", "Site meeting", "Drawing revision C"),
    ),
    (
        ("Our first home", "Saved since 1982", "Mum and Dad"),
        ("Housing study", "Facade detail", "Studio check print"),
    ),
    (
        ("Winter concert", "Your very first show", "Love, Aunt Liv"),
        ("Winter concert", "Ticket typesetting", "Production proof"),
    ),
    (
        ("Our garden", "Your first planting", "With love, Nan"),
        ("Garden center", "Exhibit elevations", "Job 17 / markup"),
    ),
]
LAYOUTS = [(0, 8), (3, 10), (5, 6), (2, 11)]
METHODS = ("replay", "ordinary", "structured", "companion", "predictor", "preview")


def paper(lines, idx):
    background, ink = [
        ("#f5eddc", "#4d3932"),
        ("#f2f2e8", "#294157"),
        ("#f5eae8", "#563646"),
        ("#e8eee4", "#355045"),
    ][idx % 4]
    im = Image.new("RGB", (580, 430), background)
    d = ImageDraw.Draw(im)
    for j, (line, size, y) in enumerate(zip(lines, [46, 39, 38], [34, 166, 309])):
        face = "DejaVuSerif" if (idx + j) % 2 else "DejaVuSans"
        font = ImageFont.truetype(face + ".ttf", size)
        d.text((24, y), line, font=font, fill=ink)
    d.line((24, 106, 554, 106), fill=ink, width=3)
    d.line((24, 276, 554, 276), fill=ink, width=1)
    return im


def history(block, profile):
    result = [shared_visit()]
    for j in range(2):
        folder = ROOT / "teaching" / str(block) / str(j) / profile
        idx = 2 * block + j
        visit = 1 + (j + block) % 2
        if not (folder / "visit.json").exists():
            capture(
                "family" if profile == "a" else "print",
                visit,
                mixed=bool((block + j) % 2),
                folder=folder,
                cards=[paper(doc, idx) for doc in TEXT[idx]],
            )
        data = load(folder / "visit.json")
        result.append((data["command"], [folder / f for f in data["files"]]))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["render", "test"])
    phase = p.parse_args().phase
    snapshot(
        ROOT / "registration.json",
        dict(
            teaching_design=[[list(a), list(b)] for a, b in TEXT],
            paired_layouts=list(map(list, LAYOUTS)),
            methods=list(METHODS),
            profiles=["a", "b"],
            first_visit="Shared wedding print",
            scope="Four new history blocks, each with two visually distinct document pairs and "
            "two opposed response policies. Identical layout and response opportunities for both. "
            "Each later service visit reverses source sides, and one includes ordinary handling. "
            "Use two held-out packing layouts per block (one from each artwork set). "
            "These remain simulations of the same two preferences. Rankers reuse the frozen "
            "layout candidate pool. This extension examines sensitivity to teaching content.",
            timing="Specified before the new teaching encounters, their model reads and held-out decisions.",
        ),
    )
    if phase == "render":
        tasks = list(product(range(4), "ab"))
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda t: history(*t), tasks))
        return
    for block, profile in product(range(4), "ab"):
        for j in range(2):
            if not (ROOT / "teaching" / str(block) / str(j) / profile / "visit.json").is_file():
                raise RuntimeError("Render the frozen teaching encounters before running trials.")
    tasks = [
        (block, layout, profile, m)
        for block, ls in enumerate(LAYOUTS)
        for layout, profile, m in product(ls, "ab", METHODS)
    ]
    random.Random("fresh-service-history-order").shuffle(tasks)

    def run(t):
        block, layout, profile, m = t
        e.controls("packing", layout)
        e.cell("packing", layout, profile, m, str(block), "new-history")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, tasks))


if __name__ == "__main__":
    main()
