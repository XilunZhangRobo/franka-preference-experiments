"""Render and verify a short indexed review of the repeated-shelf encounters."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from tools.accessible_films import validate_film

ROOT = Path("runs/repeated-five-v1/books")


def render(folder, seed, python):
    source = folder / "poses.npz"
    with np.load(source, allow_pickle=False) as track:
        ticks = track["time"]
        first, last = ticks[[0, -1]].tolist()
        start = float(ticks[np.searchsorted(ticks, max(first, last - 27))])
    excerpt = folder.name != "feedback"
    dest = folder / ("cycles-excerpt" if excerpt else "cycles")
    dest.mkdir(exist_ok=True)
    meta = dest / "render.json"
    if not meta.is_file():
        args = [
            str(python),
            "tools/render_accessible.py",
            "books",
            "--seed",
            str(seed),
            "--poses",
            str(source),
            "--out",
            str(dest),
            "--speed",
            str(6 if last - first > 20 else 1),
            "--fps",
            "10",
            "--size",
            "960",
            "720",
            "--samples",
            "16",
            "--threads",
            "2",
            "--device",
            "OPTIX",
        ]
        if excerpt:
            args += ["--start", str(start)]
        with (dest / "renderer.log").open("w") as stream:
            subprocess.run(
                args,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", MUJOCO_GL="egl"),
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
    data = json.loads(meta.read_text())
    start = data["source_start_seconds"] if excerpt else None
    verified = validate_film(dest, source, (start, None))
    clip = dest / "review.mp4"
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(clip))
    if frames != len(verified["frame_times"]) or abs(seconds - frames / verified["fps"]) > 0.1:
        raise ValueError(f"Decode disagrees with the rendered frames in {clip}")
    if hashlib.sha256(clip.read_bytes()).hexdigest() != verified["film_sha256"]:
        raise ValueError(f"Invalid video hash in {clip}")
    return dest, seconds


def main(python):
    rows = [
        "# Bookshelf videos",
        "",
        "Both approaches share the first encounter. Each subsequent row has a Cycles review, "
        "a complete native recording, and the camera images sent to Astra. An excerpt shows "
        "the last placements in the recorded sequence. Each correction is shown in full.",
        "",
        "[First physical correction](../../repeated_books/continuous-1903/cycles/review.mp4) · "
        "[Its 20 original camera inputs](source/review/input.json)",
        "",
        "| Approach | Visit | Event | Cycles | Native simulation | Model inputs |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for condition, seeds in (("routine", [1961, 2193]), ("active-recovery", [203, 203])):
        for visit, seed in zip([2, 3], seeds, strict=True):
            directory = ROOT / condition / f"visit-{visit}"
            for event in ("attempt", "feedback", "setup"):
                folder = directory / event
                if not (folder / "poses.npz").is_file():
                    continue
                dest, seconds = render(folder, seed, python)
                request = (
                    directory / "review/input.json"
                    if event == "feedback"
                    else folder / "controller/input.json"
                    if event == "attempt"
                    else Path(json.loads((folder / "stage.json").read_text())["model_requests"])
                    / "setup-controller/input.json"
                )
                label = "Full correction" if event == "feedback" else "Last placements"
                rows.append(
                    f"| {condition} | {visit} | {event} | "
                    f"[{label}, {seconds:.1f} s]({dest.relative_to(ROOT)}/review.mp4) | "
                    f"[Full movie]({folder.relative_to(ROOT)}/execution.mp4) | "
                    f"[Inputs]({request.relative_to(ROOT)}) |"
                )
                (ROOT / "films.md").write_text("\n".join(rows) + "\n")
                print(condition, visit, event, seconds, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", type=Path, required=True, help="Python with Blender and MuJoCo")
    main(p.parse_args().python)
