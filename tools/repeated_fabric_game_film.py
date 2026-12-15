"""Render one recorded repeated-learning episode from its measured poses."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from visual_prefs.interaction_study import load


def render(family, episode, *, seed, python):
    episode = episode.resolve()
    track = episode / "poses.npz"
    with np.load(track) as data:
        duration = float(np.ptp(data["time"]))
    dest = episode / "cycles-single"
    if not (dest / "render.json").exists():
        with (episode / "cycles-single.log").open("w") as out:
            subprocess.run(
                [
                    str(python),
                    "tools/render_accessible.py",
                    family,
                    "--seed",
                    str(seed),
                    "--poses",
                    str(track),
                    "--out",
                    str(dest),
                    "--samples",
                    "16",
                    "--size",
                    "960",
                    "720",
                    "--fps",
                    "10",
                    "--speed",
                    "6" if duration > 20 else "1",
                    "--device",
                    "OPTIX",
                    "--threads",
                    "4",
                ],
                check=True,
                env=os.environ
                | {"MUJOCO_GL": "egl", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "0"},
                stdout=out,
                stderr=subprocess.STDOUT,
            )
    meta = load(dest / "render.json")
    if hashlib.sha256(track.read_bytes()).hexdigest() != meta["source_archive_sha256"]:
        raise RuntimeError("Film source hash differs from the trial")
    if hashlib.sha256((dest / "review.mp4").read_bytes()).hexdigest() != meta["film_sha256"]:
        raise RuntimeError("Film bytes differ from the renderer receipt")
    count, secs = imageio_ffmpeg.count_frames_and_secs(str(dest / "review.mp4"))
    if (
        abs(secs - duration / meta["playback_speed"]) > 0.25
        or abs(count - len(meta["frame_times"])) > 0
    ):
        raise RuntimeError("Encoded film timing differs from measured poses")
    print(f"{family}: {count} frames, {secs} s, {meta['playback_speed']}x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["fabric", "game"])
    p.add_argument("episode", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--python", type=Path, default=Path("/tmp/rb-blender/bin/python"))
    a = p.parse_args()
    render(a.family, a.episode, seed=a.seed, python=a.python)
