"""Reconstruct bilateral finger contact and lift from sampled policy execution states."""

import json
from pathlib import Path

import mujoco
import numpy as np

from visual_prefs.accessible_shelf import ShelfTable
from visual_prefs.review_track import source_identity

ROOT = Path("runs/accessible_shelf")


def audit(folder):
    kind, seed, _ = folder.name.split("-")
    sim = ShelfTable(kind, int(seed), detail=folder.parent.name == "title-detail-diagnostic")
    stop = json.loads((folder / "score.json").read_text())["time_s"]
    evidence = {n: dict(bilateral_samples=0, peak_lift_mm=0.0) for n in sim.names}
    ids = {sim.m.body(n).id: n for n in sim.names}
    try:
        with np.load(folder / "poses.npz") as f:
            assert str(f["identity"]) == source_identity(sim.scene)
            for t, q, p, r in zip(f["time"], f["qpos"], f["mocap_pos"], f["mocap_quat"]):
                if t > stop + 1e-8:
                    break
                sim.d.qpos[:] = q
                sim.d.mocap_pos[:] = p
                sim.d.mocap_quat[:] = r
                mujoco.mj_forward(sim.m, sim.d)
                touching = {n: set() for n in sim.names}
                for c in sim.d.contact:
                    if c.dist > 0:
                        continue
                    a, b = sim.m.geom_bodyid[[c.geom1, c.geom2]]
                    if a in sim.fingers:
                        a, b = b, a
                    if a in ids and b in sim.fingers:
                        touching[ids[a]].add(b)
                for n in sim.names:
                    row = evidence[n]
                    row["bilateral_samples"] += int(len(touching[n]) == 2)
                    lift = 1000 * (sim.d.body(n).xpos[2] - sim.initial[n][2])
                    row["peak_lift_mm"] = round(max(row["peak_lift_mm"], float(lift)), 2)
        assert all(
            row["bilateral_samples"] > 0 and row["peak_lift_mm"] > 50 for row in evidence.values()
        )
        return evidence
    finally:
        sim.close()


if __name__ == "__main__":
    results = {}
    for p in sorted(
        [*ROOT.glob("trials/*/score.json"), *ROOT.glob("title-detail-diagnostic/*/score.json")]
    ):
        folder = p.parent
        results[str(folder.relative_to(ROOT))] = audit(folder)
    (ROOT / "sampled-contact.json").write_text(json.dumps(results, indent=2) + "\n")
