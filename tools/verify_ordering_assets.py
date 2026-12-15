"""Independently replay endpoints and match input-image hashes to approved scene revisions."""

import hashlib
import json

import mujoco
import numpy as np
from PIL import Image

from tools.check_ordering_scenes import CASES, ROOT
from visual_prefs.ordering_scenes import OrderingTable
from visual_prefs.review_track import source_identity


def verify():
    rows = []
    montage = Image.new("RGB", (960, 720), "white")
    for i, (kind, cases) in enumerate(CASES.items()):
        for seed, slots in cases:
            baseline = ROOT / kind / str(seed) / "initial"
            names = ("detail0", "detail1", "detail2", "metric", "agent")
            hashes = [
                hashlib.sha256((baseline / f"{name}.jpg").read_bytes()).hexdigest()
                for name in names
            ]
            if seed < 9050:
                for col, name in enumerate(("agent", "detail0", "detail1")):
                    with Image.open(baseline / f"{name}.jpg") as img:
                        montage.paste(
                            img.resize((320, 240), Image.Resampling.LANCZOS), (320 * col, 240 * i)
                        )
            sim = OrderingTable(kind, seed, active_slots=slots)
            try:
                expected = source_identity(sim.scene)
                chapter = next(ROOT.parent.glob(f"??-{kind}"))
                for meta in sorted(chapter.glob("*/trial.json")):
                    if json.loads(meta.read_text())["seed"] != seed:
                        continue
                    path = meta.parent
                    inp = path / "controller/input.json"
                    track = path / "poses.npz"
                    score = path / "score.json"
                    if not all(p.exists() for p in [inp, track, score]):
                        continue
                    packet = json.loads(inp.read_text())
                    orig = json.loads(score.read_text())
                    with np.load(track, allow_pickle=False) as z:
                        captured = str(z["identity"])
                        sim.d.qpos[:] = z["qpos"][-1]
                        sim.d.mocap_pos[:] = z["mocap_pos"][-1]
                        sim.d.mocap_quat[:] = z["mocap_quat"][-1]
                    sim.d.qvel[:] = 0
                    mujoco.mj_forward(sim.m, sim.d)
                    actual = sim.metrics()
                    row = dict(
                        trial=str(path.relative_to(ROOT.parent)),
                        scene_sha256=expected,
                        cameras_match=packet["hashes"] == hashes,
                        scene_matches=captured == expected,
                        endpoint_matches=all(orig[k] == v for k, v in actual.items()),
                    )
                    rows.append(row)
            finally:
                sim.close()
    (ROOT / "scene-and-endpoint-audit.json").write_text(json.dumps(rows, indent=2) + "\n")
    montage.save(ROOT / "teaching-contact-sheet.jpg", quality=96)
    for r in rows:
        assert r["cameras_match"] and r["scene_matches"] and r["endpoint_matches"], r
    print(
        f"Verified image hashes, fixture revision and recorded endpoints for {len(rows)} policy executions."
    )
    return rows


if __name__ == "__main__":
    verify()
