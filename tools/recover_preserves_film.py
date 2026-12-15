"""Recover the approved-capability preserves films from archived motor waypoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np

from tools.approved_fabric_preserve_score import JarScore
from visual_prefs.interaction_study import load, save, sha
from visual_prefs.multistep import MultistepTable
from visual_prefs.native_suite_env import NativeTable
from visual_prefs.program_study import pixel_ruler

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/approved-capability/preserves"
OUT = ROOT / "runs/film-replay/preserves"


def sources():
    trials = {
        str(p.parent.relative_to(BASE)).replace("/", "-"): p.parent
        for p in BASE.rglob("execution.mp4")
        if p.parent.name != "calibration"
    }
    trials["cold"] = ROOT / "runs/multistep-cold-motor/preserves"
    return trials


def factory(case):
    """Construct the same source scene for the independent film renderer."""
    src = sources()[case]
    if (src / "scene.json").exists():
        spec = load(src / "scene.json")
        return MultistepTable(spec["family"], spec["seed"])
    phase = src.parent.name.removeprefix("invitation-")
    return NativeTable("labels", phase, load(src / "design.json")["seed"])


def compare_video(src, other):
    readers = [imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24") for path in (src, other)]
    try:
        a, b = [next(r) for r in readers]
        if a["size"] != b["size"] or a["fps"] != b["fps"]:
            raise ValueError("Film dimensions or rate differ")
        count = 0
        for x, y in zip_longest(*readers):
            if x != y:
                raise ValueError(f"Decoded film differs at frame {count}")
            count += 1
        return count
    finally:
        for r in readers:
            r.close()


def recover(case):
    src = sources()[case]
    dest = OUT / case
    dest.mkdir(parents=True, exist_ok=True)
    sim = factory(case)
    checker = None
    if (src / "scene.json").exists():
        checker = JarScore(sim)
        sim.observe_step = checker.sample
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        complete = False
        moves = 0
        turns = 0
        try:
            sim.record_review_states = True
            sim.record(tmp)
            for turn in sorted(src.glob("turn-*")):
                if not (turn / "model/input.json").exists():
                    continue
                images = sim.observe(tmp / "before")
                pixel_ruler(images)
                if [sha(p) for p in images] != load(turn / "model/input.json")["hashes"]:
                    raise ValueError(f"Policy camera diverged at {turn.name}")
                turns += 1
                path = turn / "motion.json"
                for item in load(path) if path.is_file() else []:
                    if sim.move(item["command"]) != item["achieved"]:
                        raise ValueError(f"Motor feedback diverged at {turn.name}, move {moves}")
                    moves += 1
            sim.advance(250)
            for im in sim.observe(tmp / "after"):
                if sha(im) != sha(src / "after" / im.name):
                    raise ValueError(f"Terminal camera diverged: {im.name}")
            for name, values in load(src / "terminal-props.json").items():
                if not (
                    np.array_equal(sim.initial[name], values["initial_xyz_m"])
                    and np.array_equal(sim.d.body(name).xpos, values["final_xyz_m"])
                    and sim.d.body(name).xmat[8] == values["up_axis_z"]
                ):
                    raise ValueError(f"Terminal body pose diverged: {name}")
            if checker:
                scorefile = BASE / (case + "-score.json")
                score = checker.finish()
            else:
                scorefile = src / "physical-score.json"
                score = sim.metrics()
                score["proof_displacement_mm"] = (
                    ((sim.d.body("proof").xpos - sim.initial["proof"]) * 1000).round(2).tolist()
                )
            orig = load(scorefile)
            differences = {
                k: dict(archived=orig[k], current=v) for k, v in score.items() if orig[k] != v
            }
            if set(differences) - {"proof_criterion"}:
                raise ValueError(f"Archived physical measurements differ: {differences}")
            if differences and (case != "cold" or max(score["jar_max_lifts_mm"].values()) >= 50):
                raise ValueError(f"Criterion change could affect score: {differences}")
            complete = True
        finally:
            sim.close()
        if not complete:
            raise ValueError("Incomplete replay")
        frames = compare_video(src / "execution.mp4", tmp / "execution.mp4")
        pose = tmp / "poses.npz"
        with np.load(pose) as f:
            n = len(f["time"])
            identity = str(f["identity"])
            if n not in (frames, frames + 1):
                raise ValueError("Pose sample count inconsistent with source film")
        pose.replace(dest / "poses.npz")
        receipt = dict(
            source=str(src.relative_to(ROOT)),
            factory="tools.recover_preserves_film:factory",
            factory_args=[case],
            identity=identity,
            source_video_sha256=sha(src / "execution.mp4"),
            archived_score=str(scorefile.relative_to(ROOT)),
            physical_measurements_and_outcome_exact=True,
            scoring_text_differences=differences,
            turns_with_exact_policy_rgb=turns,
            terminal_camera_and_body_poses_exact=True,
            motions_with_exact_feedback=moves,
            decoded_video_frames_exact=frames,
            pose_samples=n,
            poses_sha256=sha(dest / "poses.npz"),
        )
        save(dest / "receipt.json", receipt)
        print(case, frames, "exact frames", flush=True)
        return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    names = args.cases or sorted(sources())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(recover, names))
    if not args.cases:
        save(OUT / "manifest.json", dict(zip(names, results)))
