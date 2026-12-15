"""Script silent household repacking and execute fresh held-out Franka programs."""

import argparse

import numpy as np
from PIL import Image

from tools.accessible_shelf_study import snap
from tools.check_repeated_evidence import verify_turn
from tools.ordering_curriculum import CONTROLLER, run_program, views
from tools.ordering_participant import _carry
from tools.preference_scope_pilot import OUT, design, photo_source, write_note
from tools.repeated_five import RepeatedExperiment
from visual_prefs.accessible_shelf import SHELF_TOP, SHELF_Y, TABLE
from visual_prefs.interaction_study import load, snapshot
from visual_prefs.print_packing import PrintTray

# Asset identities: wedding, portrait, coast. A different competing print occupied
# the protective bay at each teaching visit. Held-out controllers get no identities.
TEACH = [((2, 0, 1), 0), ((2, 0, 1), 2)]
TEST = {"a": ((1, 2, 0), 1), "b": ((0, 2, 1), 2)}


def packed_views(sim, folder):
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(3):
        p = folder / f"detail-{i}.jpg"
        sim.renderer.update_scene(sim.d, camera=f"packed{i}")
        Image.fromarray(sim.renderer.render()).save(p, quality=95)
        frames.append(p)
    return frames


def demo(i):
    layout, bay = TEACH[i]
    dest = OUT / "photos" / f"packing-visit-{i + 1}"
    meta = dest / "demonstration.json"
    if not meta.is_file():
        dest.mkdir(parents=True, exist_ok=True)
        sim = PrintTray(layout, bay, packed=True)
        try:
            sim.record(dest)
            before = sim.metrics()
            if not before["task_complete"] or before["preference_match"]:
                raise ValueError(before)
            prior = packed_views(sim, dest / "before")
            frames = [snap(sim, dest / "frames/000.jpg")]
            key = before["protected"]
            x = sim.scene.slots[bay]
            other_x = float(sim.d.body("item0").xpos[0])
            motions = []
            for name, target in [
                (key, [x, -0.115, TABLE + 0.0002]),
                ("item0", [x, SHELF_Y, SHELF_TOP + 0.0002]),
                (key, [other_x, SHELF_Y, SHELF_TOP + 0.0002]),
            ]:
                motions.append(_carry(sim, dest / "frames", frames, name, np.asarray(target)))
            sim.advance(150)
            after = sim.metrics()
            if not after["preference_match"]:
                raise ValueError(after)
            images = prior + frames + packed_views(sim, dest / "after")
        finally:
            sim.close()
        snapshot(
            meta,
            dict(
                frames=[str(f.relative_to(dest)) for f in images],
                before=before,
                after=after,
                motions=motions,
            ),
        )
    return (
        "Pack the prints.",
        [dest / f for f in load(meta)["frames"]],
        "One padded bay in the tray. Three initial closeups left to right, the person's actions in time order, then three final closeups left to right.",
    )


def teach():
    visits = [photo_source()]
    for i in range(2):
        visits.append(demo(i))
        write_note("photos", visits)


def probe(layout, stage):
    order, bay = TEST[layout]
    note = (OUT / "photos" / f"note-{stage}/note.md").read_text().strip() if stage else ""
    dest = OUT / "photos" / f"probe-{layout}-{stage}"
    if (dest / "score.json").is_file():
        verify_turn(dest / "controller")
        return
    dest.mkdir(parents=True, exist_ok=True)
    sim = PrintTray(order, bay)
    try:
        sim.record(dest)
        frames = views(sim, dest, False)
        xs = np.rint(sim.scene.slots * 1000).astype(int).tolist()
        packet = dict(
            command=sim.command,
            apparatus=dict(
                pickup_x_mm=xs,
                shelf_x_mm=xs,
                pickup_y_mm=-174,
                shelf_y_mm=50,
                calibrated_grasp_height_mm=50,
                calibrated_yaw_degrees=0,
                shelf_rise_mm=19,
                padded_storage_bay_x_mm=xs[bay],
            ),
        )
        if note:
            packet["personal_note"] = note
        reply = RepeatedExperiment(OUT, 1).ask(dest / "controller", CONTROLLER, packet, frames)
        thread, _ = verify_turn(dest / "controller")
        status, moves = run_program(sim, reply["program"])
        score = dict(**sim.metrics(), execution=status, moves=moves, thread=thread)
        sim.observe(dest / "after")
        (dest / "generated.py").write_text(reply["program"] + "\n")
    finally:
        sim.close()
    snapshot(dest / "score.json", score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["teach", "probe"])
    parser.add_argument("--layout", choices=TEST)
    parser.add_argument("--stage", type=int, choices=[0, 1, 3])
    args = parser.parse_args()
    design()
    if args.action == "teach":
        teach()
    else:
        probe(args.layout, args.stage)
