"""Render the four household demonstrations from archived MuJoCo states in Cycles."""

import argparse
import fcntl
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from tools.accessible_films import validate_film
from tools.ordering_curriculum_report import ROOT, TASKS, read, trial_origin


def render(item, python, gpu):
    folder, spec = item
    dest = folder / "cycles"
    source = folder / "poses.npz"
    with np.load(source, allow_pickle=False) as data:
        if len(data["time"]) < 2:
            raise ValueError(f"Incomplete trajectory in {source}")
        duration = float(data["time"][-1] - data["time"][0])
    dest.mkdir(exist_ok=True)
    with (dest / ".film.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (dest / "render.json").is_file():
            kind = spec["kind"]
            detail = kind in ("records", "shared")
            args = [
                str(python),
                "tools/render_accessible.py",
                kind + "-detail" if detail else kind,
                "--seed",
                str(spec["seed"]),
                "--poses",
                str(source),
                "--out",
                str(dest),
                "--size",
                "960",
                "720",
                "--fps",
                "10",
                "--samples",
                "16",
                "--speed",
                "6" if duration > 20 else "1",
                "--threads",
                "3",
                "--device",
                "OPTIX",
            ]
            if not detail:
                args += ["--case", json.dumps(spec["active_slots"])]
            env = dict(
                os.environ, CUDA_VISIBLE_DEVICES=gpu, MUJOCO_GL="egl", OPENBLAS_NUM_THREADS="1"
            )
            with (dest / "render.log").open("w") as logs:
                subprocess.run(args, env=env, stdout=logs, stderr=subprocess.STDOUT, check=True)
        meta = validate_film(dest, source)
        frames, _ = imageio_ffmpeg.count_frames_and_secs(str(dest / "review.mp4"))
        if len(meta["frame_times"]) != frames:
            raise ValueError(f"Decoded frame count differs from the pose replay: {dest}")
    print(f"{folder} · {frames} frames", flush=True)


def jobs(exhaustive):
    result = {}
    for task in TASKS:
        directory = ROOT / task
        for cond in ("encounter", "feedback", "after-guidance", "new-layout", "final-note"):
            folder = trial_origin(directory / cond)
            source = folder / "poses.npz"
            meta = (
                directory / "encounter" / "score.json"
                if cond == "feedback"
                else folder / "score.json"
            )
            if source.exists() and meta.exists():
                result[folder] = read(meta)
        if exhaustive:
            for meta in sorted(directory.glob("*/score.json")):
                if (meta.parent / "poses.npz").is_file():
                    result.setdefault(meta.parent, read(meta))
    return result.items()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", required=True, type=Path)
    p.add_argument("--gpu", required=True, help="GPU UUID as shown by nvidia-smi")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--events", nargs="+", help="Limit rendering to the named encounter types")
    p.add_argument("--all", action="store_true", help="Include all paired control runs")
    opts = p.parse_args()
    with ThreadPoolExecutor(opts.workers) as pool:
        pending = [
            pool.submit(render, item, opts.python, opts.gpu)
            for item in jobs(opts.all)
            if item[0].parent.name in opts.tasks
            and (not opts.events or item[0].name in opts.events)
        ]
        for future in pending:
            future.result()
