"""Exercise each of the six physical grasps and test the ordering outcome independently."""

import argparse
import json
from pathlib import Path

import mujoco
from PIL import Image

from visual_prefs.accessible_shelf import SHELF_Y, SOURCE_Y, carry
from visual_prefs.ordering_scenes import OrderingTable

CASES = {
    "folders": ((9041, (0, 3)), (9051, (1, 4))),
    "seeds": ((9042, (1, 3)), (9052, (0, 4))),
    "paints": ((9043, (0, 2)), (9053, (1, 3))),
}
ROOT = Path("runs/ordering-curriculum-v1/mechanics")


def check(kind, seed, active_slots):
    folder = ROOT / kind / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    sim = OrderingTable(kind, seed, active_slots=active_slots)
    try:
        sim.renderer = mujoco.Renderer(sim.m, height=480, width=640)
        sim.observe(folder / "initial")
        for cam in ("detail0", "detail1", "detail2"):
            sim.renderer.update_scene(sim.d, camera=cam)
            Image.fromarray(sim.renderer.render()).save(
                folder / "initial" / f"{cam}.jpg", quality=95
            )
        sim.renderer.close()
        sim.renderer = None
        xs = sim.scene.slots * 1000
        source = sorted(sim.names, key=lambda name: sim.d.body(name).xpos[0])
        ids = {sim.m.body(n).id: n for n in source}
        sim.strip_ids = set(ids)
        sim.max_lift = {b: 0.0 for b in ids}
        # Two outcomes on each seed: a stable reversed ordering deliberately places
        # cold items on Matt's left. On reserved seeds the physical ordering instead
        # establishes the positive scoring case, with different active identities.
        ranked = sorted(source, key=lambda n: n in sim.scene.current_reads, reverse=seed >= 9050)
        # ranked is in Matt's order, starting at the maximum x slot.
        for i, name in enumerate(ranked):
            x = xs[source.index(name)]
            carry(
                sim, x, SOURCE_Y * 1000, xs[-1 - i], SHELF_Y * 1000, sim.grip_mm, sim.grip_yaw, 19
            )
        sim.advance(150)
        record = dict(
            command=sim.command,
            active_slots=active_slots,
            source=source,
            requested_from_matt=ranked,
            expected_match=seed >= 9050,
            actual=sim.metrics(),
            bilateral={n: b in sim.bilateral for b, n in ids.items()},
            maximum_lift_mm={n: sim.max_lift[b] * 1000 for b, n in ids.items()},
        )
        sim.renderer = mujoco.Renderer(sim.m, height=480, width=640)
        sim.observe(folder / "final")
        (folder / "score.json").write_text(json.dumps(record, indent=2) + "\n")
        print(kind, seed, record, flush=True)
        assert record["actual"]["task_complete"]
        assert record["actual"]["order_from_Matts_left"] == ranked
        assert record["actual"]["preference_match"] == record["expected_match"]
        assert all(record["bilateral"].values()) and min(record["maximum_lift_mm"].values()) > 70
    finally:
        sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=CASES)
    args = parser.parse_args()
    for seed, slots in CASES[args.kind]:
        check(args.kind, seed, slots)
