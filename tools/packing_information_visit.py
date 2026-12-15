"""Let a fresh VLM stage one physical service encounter before its next observation."""

import numpy as np

from tools.keepsake_encounters import capture
from tools.keepsake_study import ROOT as TEACHING
from tools.packing_memory_trial import LAYOUT_CHOOSER, ask
from visual_prefs.accessible_shelf import carry
from visual_prefs.interaction_study import load, snapshot

# Both arrangements are within reach of either person. They reverse the identity
# of the mount beside the cup. XY coordinates are in table-relative millimetres.
ARRANGEMENTS = (
    ((-78, 51), (105, 86)),
    ((105, 86), (-78, 51)),
)


def active_visit(profile, folder, prior):
    src = TEACHING / "visits/mixed" / profile / "2"
    images = [src / "camera" / f"object-{i}.jpg" for i in range(2)]
    # Camera closeups were captured before any person or robot action.
    reply = ask(
        folder / "choose",
        LAYOUT_CHOOSER,
        dict(
            existing_account=prior,
            coffee_lands_xy_mm=[0, 15],
            options=[
                dict(number=i + 1, object_1_xy_mm=a, object_2_xy_mm=b)
                for i, (a, b) in enumerate(ARRANGEMENTS)
            ],
        ),
        images,
    )
    index = reply["arrangement"]
    if type(index) is not int or index not in (1, 2):
        raise ValueError("Invalid staging choice")
    dest = folder / "physical-visit"
    return staged_service(index, profile, dest)


def staged_service(index, profile, dest):
    points = ARRANGEMENTS[index - 1]

    def stage(sim):
        paths = []

        def transfer(i, xy):
            name = f"item{i}"
            origin = np.rint(sim.d.body(name).xpos[:2] * 1000).astype(int)
            carry(sim, *origin, *xy, 50, 0, 0)
            actual = sim.d.body(name).xpos[:2] * 1000
            if np.linalg.norm(actual - xy) > 8:
                raise RuntimeError(f"Physical staging missed target: {name}, {xy}, {actual}")
            paths.append(
                dict(
                    item=name, start=origin.tolist(), destination=list(xy), measured=actual.tolist()
                )
            )

        # Park the first mount temporarily, leaving an empty space for a direct exchange.
        transfer(0, (-182, -80))
        transfer(1, points[1])
        transfer(0, points[0])
        sim.move(sim.observation_pose)
        snapshot(dest / "staging.json", dict(arrangement=index, moves=paths))

    capture(profile, 2, mixed=True, folder=dest, stage=stage)
    info = load(dest / "visit.json")
    return info["command"], [dest / f for f in info["files"]]
