"""Render measured trials in Cycles; reuse films only for byte-identical motion tracks."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from tools.keepsake_study import ROOT
from visual_prefs.interaction_study import load, save, sha

DEST = Path("reports/keepsake-tiers")


def render(job):
    key, src, kind, seed, case, duration = job
    out = DEST / "films" / key
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "render.json").is_file():
        args = [
            "/tmp/rb-blender/bin/python",
            "-m",
            "tools.render_accessible",
            kind,
            "--seed",
            str(seed),
            "--poses",
            str(src),
            "--out",
            str(out),
            "--size",
            "960",
            "720",
            "--fps",
            "8",
            "--samples",
            "16",
            "--speed",
            "6" if duration > 20 else "1",
            "--device",
            "OPTIX",
            "--threads",
            "2",
        ]
        if case:
            args += ["--case", json.dumps(case)]
        env = os.environ | {
            "CUDA_VISIBLE_DEVICES": "0",
            "OPENBLAS_NUM_THREADS": "1",
            "MUJOCO_GL": "egl",
        }
        with (out / "errors.log").open("w") as log:
            subprocess.run(args, env=env, stdout=subprocess.DEVNULL, stderr=log, check=True)
    meta = load(out / "render.json")
    if sha(out / "review.mp4") != meta["film_sha256"] or meta["max_camera_disagreement_px"] > 1:
        raise ValueError(out)
    frames, _ = imageio_ffmpeg.count_frames_and_secs(str(out / "review.mp4"))
    if frames != len(meta["frame_times"]):
        raise ValueError(f"Truncated film: {out}")
    return key


def job(src):
    where = src.parent.relative_to(ROOT).parts
    with np.load(src) as poses:
        # Include the entire scene identity, every sampled pose, light, and timestamp.
        h = hashlib.sha256()
        for name in sorted(poses.files):
            h.update(name.encode() + b"\0" + poses[name].tobytes())
        duration = float(poses["time"][-1] - poses["time"][0])
    if where[0] == "visits":
        kind, seed, case = "keepsake-service", int(where[-1]), None
    else:
        sc = load(src.with_name("score.json"))
        kind, seed, case = "keepsake-pack", 0, [sc["layout"], sc["tier"] == "clear"]
    return h.hexdigest(), src, kind, seed, case, duration


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--follow", action="store_true")
    args = cli.parse_args()
    paths = {}
    submitted = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        while True:
            for marker in (
                "visits/*/*/*/visit.json",
                "capability/*/*/*/score.json",
                "stated/*/*/score.json",
                "cells/*/*/*/*/score.json",
            ):
                for f in sorted(ROOT.glob(marker)):
                    name = str(f.parent.relative_to(ROOT))
                    if name in paths:
                        continue
                    j = job(f.with_name("poses.npz"))
                    paths[name] = j[0]
                    if j[0] not in submitted:
                        submitted[j[0]] = pool.submit(render, j)
            finished = {
                key for key, future in submitted.items() if future.done() and future.result() == key
            }
            save(DEST / "films.json", {name: key for name, key in paths.items() if key in finished})
            if (not args.follow or len(paths) == 100) and len(finished) == len(submitted):
                break
            time.sleep(5)
    print(f"Verified {len(paths)} motion tracks, {len(submitted)} unique Cycles films.")


if __name__ == "__main__":
    main()
