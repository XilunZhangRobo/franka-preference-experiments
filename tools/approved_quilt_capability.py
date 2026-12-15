"""Live Astra pick, pack and return probe for the original loose quilt panel."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from visual_prefs.interaction_study import save
from visual_prefs.multistep import MultistepTable, control
from visual_prefs.multistep_quilt import BIN, PATCHES, SIDE, THICK, capture_layout, restoration


def placements(sim):
    result = {}
    for name in PATCHES:
        b = sim.d.body(name)
        extent = np.abs(b.xmat.reshape(3, 3)) @ np.array([SIDE / 2, SIDE / 2, THICK / 2])
        result[name] = dict(
            center_world_mm=(b.xpos * 1000).tolist(),
            up_axis_z=float(b.xmat[8]),
            on_bin_floor=bool(
                np.all(np.abs(b.xpos[:2] - BIN) + extent[:2] <= [0.0482, 0.0472])
                and abs(b.xpos[2] - sim.scene.table_z - 0.006 - THICK / 2) <= 0.002
            ),
        )
    return result


def main(arm):
    out = Path("runs/approved-capability/game") / arm
    out.mkdir(exist_ok=False, parents=True)
    sim = MultistepTable("quilt", 203)
    ref = capture_layout(sim)
    top_y = max(sim.initial[n][1] for n in PATCHES)
    target = min(
        (n for n in PATCHES if sim.initial[n][1] > top_y - 0.004), key=lambda n: sim.initial[n][0]
    )
    args = SimpleNamespace(
        family="quilt",
        out=out,
        astra=True,
        note=Path("runs/five-study-v2/game/visual-only.md") if arm == "quilt-matched" else None,
        person_brief=None,
        resume_command="Return the block to its exact original position and orientation, restoring my panel. Leave the other blocks in place.",
    )
    if arm != "quilt-component":
        args.resume_command = "Set my panel back up."
    try:
        sim.command = "Put just the upper-left block of the quilt panel, as seen in the overhead view, flat inside the empty wooden bin. Leave the other five blocks in place. We will put this block back later."
        if arm != "quilt-component":
            sim.command = "I need the upper-left part of the cutting mat today. Put that loose block in the wooden bin. I’ll finish laying out the quilt tomorrow."
        save(
            out / "private-reference.json",
            dict(
                seed=203,
                selected=target,
                command=sim.command,
                resume=args.resume_command,
                poses=placements(sim),
            ),
        )
        record, _ = control(sim, args)
        placed = placements(sim)
        score = restoration(sim, ref)
        untouched = all(
            score["position_error_mm"][n] <= 9 and score["rotation_error_deg"][n] <= 15
            for n in PATCHES
            if n != target
        )
        save(
            out / "measures.json",
            dict(
                selected=target,
                selected_in_bin=placed[target]["on_bin_floor"],
                other_five_preserved=untouched,
                all_poses=placed,
                restoration=score,
            ),
        )
        sim.close()
        sim.writer = sim.renderer = None
        args.out = out / "resume"
        args.out.mkdir()
        sim.command = args.resume_command
        control(sim, args, episode_record=record)
        save(
            args.out / "measures.json",
            dict(selected=target, restoration=restoration(sim, ref), all_poses=placements(sim)),
        )
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["quilt-component", "quilt-cold", "quilt-matched"])
    main(parser.parse_args().arm)
