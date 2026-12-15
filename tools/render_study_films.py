"""Render each published trial from its recorded poses, retaining its clock and provenance."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__:
    from .accessible_films import matches_view
else:
    from accessible_films import matches_view

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs"


@dataclass(frozen=True)
class Film:
    slug: str
    kind: str
    seed: int
    poses: Path
    camera: str = "agent"
    start: float | None = None
    end: float | None = None
    case: str | None = None


def contents(path):
    return json.loads(path.read_text())


def films():
    for p in sorted((RUN / "accessible-game/code").glob("*/poses.npz")):
        key = p.parent.name
        seed = int(key.split("-")[1])
        yield Film("game-" + key, "game", seed, p)
        feedback = p.parent / "feedback/poses.npz"
        if feedback.is_file():
            yield Film("game-" + key + "-feedback", "game", seed, feedback)
    shelf = RUN / "accessible_shelf"
    for sub, prefix in [("trials", ""), ("title-detail-diagnostic", "detail-")]:
        for p in sorted((shelf / sub).glob("*/poses.npz")):
            key = p.parent.name
            kind, seed, _ = key.split("-")
            yield Film("shelf-" + prefix + key, "shared-detail" if prefix else kind, int(seed), p)
    fabric = RUN / "accessible_fabric"
    for sub, prefix in [
        ("trials", ""),
        ("adjusted-motor/trials", "adjusted-"),
        ("loose-covers/trials", "prior-"),
    ]:
        for p in sorted((fabric / sub).glob("*/poses.npz")):
            key = p.parent.name
            teaching = key.startswith(("teach", "recall"))
            yield Film(
                "fabric-" + prefix + key,
                "fabric" if teaching else "paper",
                203 if teaching else 204,
                p,
            )
    p = fabric / "trials/teach-empty"
    events = contents(p / "correction/hand.json")
    yield Film(
        "fabric-response",
        "fabric",
        203,
        p / "poses.npz",
        "matt",
        events[0]["trace"][0][0] - 6,
        events[-1]["trace"][-1][0] + 1,
    )
    p = fabric / "loose-covers/episode"
    events = contents(p / "events.json")
    yield Film(
        "label-covers",
        "fabric-masks",
        203,
        p / "poses.npz",
        "matt",
        events[0]["start"] - 5,
        events[-1]["end"] + 1,
    )
    for family in ("jars", "coffee"):
        source = RUN / ("accessible-" + family) / "manifest.json"
        if not source.exists():
            continue
        for e in contents(source)["episodes"]:
            poses = ROOT / e["poses"]
            args = e.get("factory_args", e.get("args"))
            kind = {
                "visual_prefs.accessible_jars.JarTable": "jars",
                "visual_prefs.accessible_coffee.CoffeeTable": "coffee",
                "tools.recover_coffee_film.factory": "historical-coffee",
            }[e["factory"]]
            yield Film(
                e["slug"],
                kind,
                e["seed"],
                poses,
                e["camera"],
                e.get("start"),
                e.get("end"),
                json.dumps(args),
            )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identify(film):
    digest = hashlib.sha256()
    with np.load(film.poses) as track:
        for name in ("identity", "time", "qpos", "mocap_pos", "mocap_quat", "lights"):
            digest.update(track[name].tobytes())
        times = track["time"]
        # For a cropped audit clip, reproduce the bounds of the actual recorded samples.
        shown = times[
            (times >= (film.start if film.start is not None else times[0]))
            & (times <= (film.end if film.end is not None else times[-1]))
        ]
    start, end = float(shown[0]), float(shown[-1])
    return (digest.hexdigest(), film.camera, film.kind, start, end)


def render(group, key, args):
    # A resumed batch may meet a worker still finishing the same trajectory.
    locks = args.output / ".locks"
    locks.mkdir(exist_ok=True)
    name = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    with (locks / name).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        render_group(group, key, args)


def render_group(group, key, args):
    film = group[0]
    _, _, _, start, end = key
    speed = 6 if end - start > 20 else 1
    final = args.output / film.slug
    expected = sha(film.poses)

    def valid(dest, source_hash):
        if not all(
            (dest / name).is_file()
            for name in ("render.json", "review.mp4", "start.jpg", "end.jpg")
        ):
            return False
        m = contents(dest / "render.json")
        return (
            m.get("source_archive_sha256") == source_hash
            and m.get("scene") == film.kind
            and m.get("camera") == film.camera
            and m.get("seed") == film.seed
            and m.get("case") == film.case
            and matches_view(m, film.kind, film.camera)
            and m["playback_speed"] == speed
            and m.get("source_start_seconds") == start
            and m.get("source_end_seconds") == end
            and m.get("size") == [960, 720]
            and m.get("samples") == 16
            and m.get("film_sha256")
            and m["film_sha256"] == sha(dest / "review.mp4")
        )

    if not valid(final, expected):
        with tempfile.TemporaryDirectory(dir=args.output, prefix="render-") as work:
            tmp = Path(work)
            log = args.output / (film.slug + ".log")
            cmd = [
                str(args.python),
                str(ROOT / "tools/render_accessible.py"),
                film.kind,
                "--seed",
                str(film.seed),
                "--camera",
                film.camera,
                "--poses",
                str(film.poses.relative_to(ROOT)),
                "--start",
                str(start),
                "--end",
                str(end),
                "--speed",
                str(speed),
                "--fps",
                "10",
                "--size",
                "960",
                "720",
                "--samples",
                "16",
                "--threads",
                str(args.threads),
                "--device",
                args.device,
                "--out",
                str(tmp),
            ]
            if film.kind == "game":
                cmd.append("--game-review-camera")
            if film.case is not None:
                cmd += ["--case", film.case]
            with log.open("w") as out:
                subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env={
                        **os.environ,
                        "MUJOCO_GL": "egl",
                        "OPENBLAS_NUM_THREADS": "1",
                        "CUDA_VISIBLE_DEVICES": "0",
                    },
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            if not valid(tmp, expected):
                raise ValueError(f"Missing film provenance for {film.slug}")
            final.mkdir(exist_ok=True)
            for p in tmp.iterdir():
                p.replace(final / p.name)
    for other in group[1:]:
        # Only trajectories identical in every signed state, timestamp, scene and camera reach here.
        dest = args.output / other.slug
        dest.mkdir(exist_ok=True)
        for name in ("start.jpg", "end.jpg", "review.mp4"):
            shutil.copyfile(final / name, dest / name)
        metadata = contents(final / "render.json")
        metadata.update(
            simulator_source=str(other.poses.relative_to(ROOT)),
            source_archive_sha256=sha(other.poses),
            identical_render=film.slug,
            seed=other.seed,
            case=other.case,
        )
        (dest / "render.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Rendered", ", ".join(f.slug for f in group), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--python", type=Path, required=True, help="Python with Blender and MuJoCo")
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--device", choices=("OPTIX", "CPU"), default="OPTIX")
    p.add_argument("--threads", type=int, default=4, help="CPU threads per Cycles worker")
    p.add_argument(
        "--family", nargs="+", default=["game", "fabric", "shelf", "label", "coffee", "jars"]
    )
    p.add_argument("--slugs", nargs="+", help="Only render these named review films")
    args = p.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(list)
    for film in films():
        if film.slug.split("-")[0] in args.family and (not args.slugs or film.slug in args.slugs):
            groups[identify(film)].append(film)
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        queue = {pool.submit(render, g, k, args): g[0].slug for k, g in groups.items()}
        for f in as_completed(queue):
            try:
                f.result()
            except Exception as exc:
                failures.append(queue[f])
                print(queue[f], str(exc), file=sys.stderr, flush=True)
    if failures:
        raise SystemExit("Failed films: " + ", ".join(failures))


if __name__ == "__main__":
    main()
