"""Replay the ordering note writer with or without the archived earlier demonstrations."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.check_repeated_evidence import verify_turn
from tools.ordering_curriculum import ROOT, SOURCE
from tools.repeated_books import AUDIT
from tools.repeated_five import RepeatedExperiment
from visual_prefs.interaction_study import load, sha, snapshot

OUT = Path("runs/ordering-visual-history-v1")
VISITS = [
    SOURCE.parent / "review",
    *(p / "review" for p in sorted(ROOT.glob("0[1-4]-*")) if p.is_dir()),
]
CONDITIONS = ("current", "history")
REPEATS = 3


def original_images(folder):
    verify_turn(folder)
    original = load(folder / "input.json")
    if original["instruction"] != AUDIT:
        raise ValueError(f"Unexpected audit prompt at {folder}")
    for path in sorted((folder / "session").glob("*/request.json")):
        images = [path.parent / item["file"] for item in load(path)["images"]]
        if [sha(im) for im in images] == original["hashes"]:
            return images
    raise ValueError(f"Cannot reconstruct archived visual input at {folder}")


def main():
    if len(VISITS) != 5:
        raise ValueError("Expected the five teaching visits in original order")
    batches = [original_images(folder) for folder in VISITS]
    history = sum(batches, [])
    current = batches[-1]
    sizes = [len(files) for files in batches]
    prior = load(VISITS[-1] / "input.json")["context"]["previous_note"]
    if prior != (VISITS[-2].parent / "note-after.md").read_text().strip():
        raise ValueError("Wrong cumulative note")
    context = dict(
        previous_request="Put away the paint pots.",
        previous_note=prior,
        image_sequence=(
            f"The final {len(current)} images are the current paint visit. If earlier images "
            "are attached, they show the preceding visits in chronological order: "
            f"books ({sizes[0]} frames), records ({sizes[1]}), project folders ({sizes[2]}), "
            f"and seed packets ({sizes[3]}). Images within each visit retain their original order."
        ),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot(
        OUT / "design.json",
        dict(
            model="gpt-6.2-astra",
            repeats_per_condition=REPEATS,
            question_prompt=AUDIT,
            sources=[str(v) for v in VISITS],
            frames_per_visit=sizes,
            inputs=context,
            comparison="Identical prompt, note, metadata and nine current frames. Only the four earlier visual sequences differ.",
            exclusions="No controller explanation, prior robot program, assessment, paint note, private brief or answers.",
            readout="Inspect the saved note separately from its interpretation. Does it propose a functional cross-task preference (items in use or recently used), merely group visibly distinct items, or stay case-specific? Does it correctly give the person's left, specify the camera's right, leave the frame unstated or reverse it? Record uncertainty. One household sequence; no changed viewpoint or cue conflict.",
        ),
    )
    experiment = RepeatedExperiment(OUT, 2)

    def run(job):
        repeat, condition = job
        folder = OUT / condition / f"draw-{repeat}"
        images = history if condition == "history" else current
        reply = experiment.ask(folder, AUDIT, context, images)
        thread, count = verify_turn(folder)
        if count != len(images) or not all(
            isinstance(reply[k], str) for k in ("note", "interpretation", "observation")
        ):
            raise ValueError(f"Incomplete reviewer result at {folder}")
        return {"condition": condition, "draw": repeat, "thread": thread, "images": count, **reply}

    jobs = [
        (r, c) for r in range(1, REPEATS + 1) for c in (CONDITIONS if r % 2 else CONDITIONS[::-1])
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, jobs))
    if len({r["thread"] for r in results}) != len(results):
        raise ValueError("A reviewer thread was reused")
    snapshot(OUT / "results.json", results)
    print(
        f"Verified {len(results)} fresh reviews, {len(current)} or {len(history)} images per review."
    )


if __name__ == "__main__":
    main()
