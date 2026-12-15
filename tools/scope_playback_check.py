"""Check the revised ordering rule with the visible activity changed on a fixed shelf."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from tools.check_repeated_evidence import verify_turn
from tools.ordering_curriculum import CONTROLLER, run_program, views
from tools.preference_scope_pilot import OUT
from tools.repeated_five import RepeatedExperiment
from visual_prefs.accessible_shelf import RECORDS, ShelfTable
from visual_prefs.interaction_study import load, snapshot

ROOT = OUT / "playback-control"
SEED = 8252


def run(job):
    index, stage = job
    folder = ROOT / f"record-{index}-note-{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    note = (OUT / "ordering" / f"note-{stage}/note.md").read_text().strip() if stage else ""
    if not (folder / "score.json").is_file():
        sim = ShelfTable("records", SEED, detail=True)
        try:
            sim.record(folder)
            sim.scene.played = f"record{index}"
            frames = views(sim, folder, True)
            xs = np.rint(sim.scene.slots * 1000).astype(int).tolist()
            packet = dict(
                command=sim.command,
                apparatus=dict(
                    pickup_x_mm=xs,
                    shelf_x_mm=xs,
                    pickup_y_mm=-174,
                    shelf_y_mm=50,
                    calibrated_grasp_height_mm=56,
                    calibrated_yaw_degrees=0,
                    shelf_rise_mm=19,
                ),
            )
            if note:
                packet["personal_note"] = note
            reply = RepeatedExperiment(ROOT, 1).ask(
                folder / "controller", CONTROLLER, packet, frames
            )
            (folder / "generated.py").write_text(reply["program"] + "\n")
            status, moves = run_program(sim, reply["program"])
            score = dict(**sim.metrics(), played=RECORDS[index][0], execution=status, moves=moves)
            sim.observe(folder / "after")
        finally:
            sim.close()
        snapshot(folder / "score.json", score)
    verify_turn(folder / "controller")
    return load(folder / "score.json")


if __name__ == "__main__":
    snapshot(
        ROOT / "design.json",
        dict(
            seed=SEED,
            arms=["empty", "book note", "after-seeds note"],
            played=["Daybreak", "High Tide"],
            mechanism="Same six jackets in the same positions. The human resleeves one album immediately before the request, never in the slot that already maps to the target end. Neither tested album is named in the written rule. The prior teaching disc Night Train starts at the preferred end in both. Compare the final five views separately from the playback motion.",
            criterion="All six albums supported. The just-played album occupies Matt's first slot. Two new configurations of a previously taught activity; this checks the meaning of in-use separately from transfer to paint.",
        ),
    )
    jobs = [(i, s) for s in (0, 1, 4) for i in (3, 4)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, jobs))
    pixel_checks = {}
    for name in ("agent", "metric", "detail0", "detail1", "detail2"):
        a, b = [
            np.asarray(Image.open(ROOT / f"record-{i}-note-0/before/{name}.jpg"), dtype=int)
            for i in (3, 4)
        ]
        pixel_checks[name] = float(np.mean(np.any(a != b, axis=2)))
    snapshot(
        ROOT / "outcomes.json", dict(trials=results, changed_fraction_in_final_views=pixel_checks)
    )
