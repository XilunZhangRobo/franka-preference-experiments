"""Paired replication of the scoring methods across the four non-packing transfers."""

import random
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import imageio_ffmpeg
from PIL import Image

from tools import encounter_transfer as e
from tools import encounter_transfer_scenes as s
from tools.four_decisions import ROOT as ARCHIVE
from tools.keepsake_study import sequence
from tools.packing_memory_trial import PREDICT, ask
from visual_prefs.interaction_study import sha, snapshot

ROOT = e.ROOT / "cross-task"
FAMILIES = ["books", "material", "surface", "batch"]


def candidate(family, layout, i):
    if family == "books":
        src = e.ROOT / "capability/books" / str(layout) / str(i)
    else:
        src = ARCHIVE / family / "controls/contrast" / ("a", "b")[i] / "explicit"
    out = ROOT / "previews" / family / str(layout) / str(i)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "last-frame.png"
    if not path.exists():
        frames = imageio_ffmpeg.read_frames(str(src / "execution.mp4"), pix_fmt="rgb24")
        try:
            size = next(frames)["size"]
            last = None
            for last in frames:
                pass
            Image.frombytes("RGB", size, last).save(path)
        finally:
            frames.close()
    images = [path]
    if (src / "observer.png").exists():
        images.append(src / "observer.png")
    return (src / "generated.py").read_text().rstrip(), images


def trial(family, layout, profile, method):
    out = ROOT / family / str(layout) / profile / method
    if (out / "score.json").exists():
        return
    history = e.history(family, "du", profile)
    frames, bounds = sequence(history)
    cmd, current, apparatus, _ = s.opening(family, layout)
    ctx = dict(
        command=cmd, apparatus=apparatus, current_visit_images=len(current), earlier_visits=bounds
    )
    images = frames + current
    indices = list(range(2))
    random.Random(f"transfer-alternatives-{family}-{layout}").shuffle(indices)
    ranges = []
    programs = []
    for i in indices:
        code, preview = candidate(family, layout, i)
        ranges.append(dict(first=len(images) + 1, last=len(images) + len(preview)))
        images += preview
        programs.append(code)
    ctx["candidate_outcomes"] = ranges
    reply = ask(out / "controller", PREDICT if method == "predictor" else e.PREVIEW, ctx, images)
    if method == "predictor":
        probs = reply.get("probabilities", [])
        valid = (
            isinstance(probs, list)
            and len(probs) == 2
            and all(type(v) in (int, float) and 0 <= v <= 1 for v in probs)
        )
        index = min(range(2), key=probs.__getitem__) if valid else None
    else:
        pick = reply.get("option")
        index = pick - 1 if type(pick) is int and pick in (1, 2) else None
    result = e.measure(out, family, layout, programs[index] if index is not None else "")
    target = s.target(family, layout, profile)
    snapshot(
        out / "score.json",
        dict(
            study="cross-task",
            family=family,
            layout=layout,
            profile=profile,
            method=method,
            suffix="du",
            n_visits=3,
            history_hashes=[sha(f) for f in frames],
            target=target,
            choice=result["choice"],
            complete=result["task_complete"],
            match=bool(result["task_complete"] and result["choice"] == target),
            note_key=None,
        ),
    )


def main():
    snapshot(
        ROOT / "registration.json",
        dict(
            families=FAMILIES,
            book_layouts=4,
            other_layouts=1,
            profiles=["a", "b"],
            history="First visit, distinguishing visit, then shared routine visit for every method",
            conditions=[
                "Direct replay and structured note reuse exactly the corresponding primary du executions.",
                "Ordinary note, companion note plus replay, and no history use fresh programs.",
                "VLM correction prediction and direct preview choice use the identical two feasible "
                "outcome previews. Candidate programs came from physical capability controls. This "
                "isolates ranking given coverage; unlike packing, candidate generation is not tested.",
            ],
            matching="Same current cameras, profile histories, layout and object affordances. Fixed first programs.",
            timing="Extension registered after acquisition choices and before running these additional methods. "
            "Developmental task families, no independent human participants.",
        ),
    )
    tasks = []
    for f in FAMILIES:
        for layout in e.CORE[f]:
            if f == "books":
                for _ in range(900):
                    if (e.ROOT / "capability" / f / str(layout) / "ready.json").exists():
                        break
                    time.sleep(1)
            e.controls(f, layout)
            for i in range(2):
                candidate(f, layout, i)
            tasks += list(
                product(
                    [f],
                    [layout],
                    ["a", "b"],
                    ["ordinary", "empty", "companion", "predictor", "preview"],
                )
            )
    random.Random("cross-scene-rankers-v1").shuffle(tasks)

    def evaluate(t):
        if t[-1] in ("predictor", "preview"):
            trial(*t)
        else:
            e.cell(*t, "du", "cross-direct")

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(evaluate, tasks))


if __name__ == "__main__":
    main()
