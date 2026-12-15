"""Render independent, matched episodes of everyday table use without packing cues."""

import argparse
from itertools import product

import numpy as np
from PIL import Image

from tools.keepsake_study import ROOT
from tools.multistep_cue_readback import contact_sheets
from tools.ordering_participant import _carry
from visual_prefs.accessible_shelf import TABLE
from visual_prefs.interaction_study import snapshot
from visual_prefs.keepsake_rooms import ServiceTable


def capture(profile, visit, mixed=False, ordinary_only=False, *, folder=None, stage=None, cards=None):
    mode = "ordinary" if ordinary_only else ("mixed" if mixed else "clean")
    if folder is None:
        folder = ROOT / "visits" / mode / profile / str(visit)
    if (folder / "visit.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    images = folder / "camera"
    images.mkdir(exist_ok=True)
    sim = ServiceTable(visit, cards=cards)
    strokes = []
    details = []
    target = "item1" if profile == "print" else "item0"

    def ordinary():
        obj = "item1" if visit == 1 else "item0"
        strokes.append(
            ("inspect", _carry(sim, images, [], obj, sim.d.body(obj).xpos.copy(), inspect=True))
        )

    try:
        sim.record(folder)
        for j in range(2):
            sim.renderer.update_scene(sim.d, camera=f"detail{j}")
            path = images / f"object-{j}.jpg"
            Image.fromarray(sim.renderer.render()).save(path, quality=95)
            details.append(path)
        if stage is not None:
            stage(sim)
        sim.advance(250)
        if (mixed or ordinary_only) and visit == 1:
            ordinary()
        x, y = np.rint(np.array(sim.cup_source) * 1000)

        def move(px, py, h, gap):
            sim.move([px, py, h, 0, 0, 0, gap])

        for pos in [
            (x, y, 170, 78),
            (x, y, 36, 78),
            (x, y, 36, 0),
            (x, y, 160, 0),
            (0, -76, 140, 0),
        ]:
            move(*pos)
        lifted = sim.d.body("vessel").xpos.copy()
        if lifted[2] < TABLE + 0.075 or abs(lifted[1] + 0.076) > 0.030:
            raise RuntimeError(f"Coffee did not reach the approach: {lifted.tolist()}")
        if not ordinary_only:
            strokes.append(("relocate", _carry(sim, images, [], target, np.asarray(sim.dry))))
        for pos in [(0, 15, 140, 0), (0, 15, 37, 0), (0, 15, 37, 78), (0, 15, 160, 78)]:
            move(*pos)
        sim.move(sim.observation_pose)
        sim.advance(200)
        served = sim.d.body("vessel").xpos.copy()
        if np.linalg.norm(served[:2] - [0, 0.015]) > 0.025 or abs(served[2] - TABLE) > 0.015:
            raise RuntimeError(f"Coffee endpoint failed: {served.tolist()}")
        if (mixed or ordinary_only) and visit == 2:
            ordinary()
        sim.advance(300)
        if not ordinary_only and np.linalg.norm(sim.d.body(target).xpos - sim.dry) > 0.007:
            raise RuntimeError("Direct relocation did not settle on the dry ledge")
    finally:
        sim.close()
    sheets, n = contact_sheets(folder / "execution.mp4", images)
    snapshot(
        folder / "visit.json",
        dict(
            command="Bring the coffee over.",
            sample_count=n,
            files=[str(f.relative_to(folder)) for f in details + sheets],
            strokes=strokes,
            cup_at_approach=lifted.tolist(),
            cup_at_rest=served.tolist(),
            teaching_action="standardized Franka service trajectory; direct scripted human pickup and physical release",
        ),
    )
    print(folder, "complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--visit", type=int, choices=(1, 2))
    args = cli.parse_args()
    for visit in [args.visit] if args.visit else [1, 2]:
        for mixed, profile in product((False, True), ("print", "family")):
            capture(profile, visit, mixed)
        capture("shared", visit, ordinary_only=True)
