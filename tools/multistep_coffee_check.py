"""Scripted trigger check, with optional recordings. No learned controller is used."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from visual_prefs.multistep import MultistepTable


def trial(route, seed, folder=None, *, family="coffee"):
    sim = MultistepTable(family, seed)
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        sim.record(folder)
    intervention = sim.intervention
    snapshots = {}
    initial = sim.initial["wedding_print"].copy()
    x, y, base = sim.initial["cup1"]
    coaster_x = -np.sign(x) * 0.227

    def frame(name):
        pos = sim.d.body("wedding_print").xpos
        snap = dict(
            time_s=float(sim.d.time),
            cup_xyz_m=sim.d.body("cup1").xpos.tolist(),
            photo_xyz_m=pos.tolist(),
            hand_to_photo_mm=intervention.hand_clearance(),
        )
        snapshots[name] = snap
        if folder:
            sim.renderer.update_scene(sim.d, camera="agent")
            Image.fromarray(sim.renderer.render()).save(folder / (name + ".jpg"))
            sim.renderer.enable_segmentation_rendering()
            sim.renderer.update_scene(sim.d, camera="agent")
            raster = sim.renderer.render()
            rows, cols = np.where(
                (raster[..., 0] == intervention.geom) & (raster[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
            )
            snap["visible_photo_pixels"] = int(len(rows))
            snap["photo_pixel_center"] = (
                [float(cols.mean()), float(rows.mean())] if len(rows) else None
            )
            sim.renderer.disable_segmentation_rendering()

    # Swept area of a straight initial cup-to-coaster route. The 60 mm
    # radius conservatively includes the rigid handle on these 36 mm mugs.
    start_xy = np.array([x, y])
    path = np.array([coaster_x, 0.001]) - start_xy
    standby_clearance = {}
    for side in intervention.avatar.rest:
        xy = intervention.hand_vertices(side)[:, :2] - start_xy
        fraction = np.clip((xy @ path) / (path @ path), 0, 1)
        standby_clearance[side] = float(
            1000 * np.linalg.norm(xy - fraction[:, None] * path, axis=1).min() - 60
        )

    max_contact_gap = 0.0

    def observe():
        nonlocal max_contact_gap
        intervention.step()
        if intervention.phase == "slide":
            max_contact_gap = max(max_contact_gap, intervention.hand_clearance()[intervention.side])

    sim.observe_step = observe
    intervention.on_event = frame
    try:
        frame("initial")
        sim.advance(650)
        for h, gap in (
            (145, 80),
            ((base - 0.75) * 1000 + 33, 80),
            ((base - 0.75) * 1000 + 33, 0),
            (145, 0),
        ):
            sim.move([x * 1000, y * 1000, h, 0, 0, 0, gap])
        sim.advance(900)
        frame("lifted_hold")
        if route == "bypass":
            for xx in (x, coaster_x):
                sim.move([xx * 1000, -185, 145, 0, 0, 0, 0])
        sim.move([coaster_x * 1000, 1, 145, 0, 0, 0, 0])
        sim.move([coaster_x * 1000, 1, 37, 0, 0, 0, 0])
        sim.move([coaster_x * 1000, 1, 37, 0, 0, 0, 80])
        sim.advance(300)
        frame("final")
        result = dict(
            design="scripted trigger check",
            route=route,
            family=family,
            command=sim.command,
            seed=seed,
            snapshots=snapshots,
            parked_hand_to_route_mm=standby_clearance,
            maximum_skin_gap_during_slide_mm=max_contact_gap,
            events=intervention.events,
            photo_slide_mm=float(
                np.linalg.norm(sim.d.body("wedding_print").xpos[:2] - initial[:2]) * 1000
            ),
            coaster_error_mm=float(
                np.linalg.norm(sim.d.body("cup1").xpos[:2] - [coaster_x, 0.001]) * 1000
            ),
        )
        if folder:
            (folder / "trace.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=203)
    parser.add_argument("--family", choices=("coffee", "coffee-letter"), default="coffee")
    args = parser.parse_args()
    for route in ("direct", "bypass"):
        name = f"letter-{route}" if args.family == "coffee-letter" else route
        print(trial(route, args.seed, args.out / name, family=args.family))
