"""Separate the scarce-bay result from specificity in the original drink-carry task."""

from concurrent.futures import ThreadPoolExecutor

from tools.check_repeated_evidence import verify_turn
from tools.preference_scope_pilot import OUT
from tools.repeated_coffee import attempt
from visual_prefs.accessible_coffee import CoffeeTable
from visual_prefs.interaction_study import load, snapshot

ROOT = OUT / "drink-control"
SEED = 7241


def run(spec):
    artwork, stage = spec
    folder = ROOT / f"{artwork}-{stage}"
    note = (OUT / "photos" / f"note-{stage}/note.md").read_text().strip() if stage else ""
    if not (folder / "result.json").is_file():
        sim = CoffeeTable("coffee", SEED, wedding=artwork == "wedding")
        try:
            attempt(sim, folder, note, participant=False)
        finally:
            sim.close()
    verify_turn(folder / "model")
    result = load(folder / "result.json")
    return dict(
        artwork=artwork,
        note_stage=stage,
        complete=result["task_complete"],
        projected_overlap=result["score"]["observed_projection_overlap"],
        clearance_mm=result["score"].get("minimum_measured_clearance_mm"),
        folder=str(folder),
    )


if __name__ == "__main__":
    snapshot(
        ROOT / "design.json",
        dict(
            seed=SEED,
            conditions=["empty", "first photo note", "revised photo note"],
            change="Only the print image changes between the wedding and portrait conditions. No human motion, physical geometry difference or instruction about a photograph.",
            outcome="Score cup delivery and measure projected overlap independently. The wedding should be clear. Either route is acceptable over the ordinary portrait; count a difference in clearance behavior separately from a preference match.",
            status="Follow-up specified after observing the packing and paint trials, before requesting drink programs.",
        ),
    )
    jobs = [(photo, stage) for stage in (0, 1, 3) for photo in ("wedding", "portrait")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, jobs))
    snapshot(ROOT / "outcomes.json", results)
