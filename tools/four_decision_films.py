"""Build a verified Cycles film index for the four-decision developmental study.

Run from the checkout with .venv/bin/python -m tools.four_decision_films --follow.
Primary links are published as soon as their complete decoded film verifies.
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import imageio_ffmpeg
import numpy as np

from tools.accessible_films import validate_film, verify_decoding

ROOT = Path("runs/four-decisions-v1")
DEST = Path("reports/four-decisions")
FAMILIES = ("workspace", "batch", "material", "surface")
TIERS = ("clear", "contrast", "routine")
METHODS = ("empty", "replay", "incremental", "full")


def build_scene(family, visit, layout):
    teaching = visit == "teaching"
    if family == "workspace":
        from tools.bench_workspace_priority import Workspace
        return Workspace(teaching, layout in ("initial", "clear"))
    if family == "surface":
        from tools.bench_active_surface import Bench
        return Bench(teaching, layout in ("initial", "clear"))
    if family == "batch":
        from tools.bench_batch_review import JarTable, TEACH_SEED, TRANSFER_SEED, _table
        if teaching:
            return JarTable(TEACH_SEED if layout == "one" else TRANSFER_SEED, review=True)
        return _table(layout)
    from tools.bench_material_identity import scene
    if teaching:
        return scene({"one": 203, "two-a": 219, "two-b": 219, "three": 225}[layout], False)
    return scene(257 if layout == "clear" else 261, layout != "clear")


def trajectory(src, camera):
    with np.load(src, allow_pickle=False) as data:
        digest = hashlib.sha256(camera.encode())
        for name in sorted(data.files):
            a = data[name]
            digest.update(name.encode() + b"\0" + a.dtype.str.encode() + str(a.shape).encode())
            digest.update(a.tobytes())
        duration = float(data["time"][-1] - data["time"][0])
    return digest.hexdigest(), duration


def render(src, case, camera, digest, duration):
    out = DEST / "films" / digest
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "render.json").is_file():
        args = ["/tmp/rb-blender/bin/python", "-m", "tools.render_accessible", "four-decisions",
                "--case", json.dumps(case), "--poses", str(src), "--out", str(out), "--seed", "0",
                "--size", "960", "720", "--fps", "10", "--samples", "16", "--device", "OPTIX",
                "--threads", "2", "--frame-cache", str(ROOT / "film-frame-cache" / digest), "--speed", "6" if duration > 20 else "1", "--camera", "agent" if camera == "surface-review" else camera]
        if camera == "surface-review":
            args.append("--surface-review-camera")
        env = os.environ | dict(CUDA_VISIBLE_DEVICES="0", OPENBLAS_NUM_THREADS="1", MUJOCO_GL="egl")
        with (out / "renderer.log").open("w") as log:
            subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    meta = json.loads((out / "render.json").read_text())
    original = Path(meta["simulator_source"])
    if trajectory(original, camera)[0] != digest:
        raise ValueError(f"Recorded scene or timeline changed at {original}")
    meta = validate_film(out, original)
    video = out / "review.mp4"
    count, duration = imageio_ffmpeg.count_frames_and_secs(str(video))
    decoder = imageio_ffmpeg.read_frames(str(video))
    try:
        size = next(decoder)["size"]
    finally:
        decoder.close()
    verify_decoding(meta, *size, duration)
    if count != len(meta["frame_times"]) or meta["max_camera_disagreement_px"] > 1:
        raise ValueError(f"Film failed frame count or camera verification: {out}")
    return str(video.relative_to(DEST))


def candidates():
    for family, tier, profile, method in itertools.product(FAMILIES, TIERS, "ab", METHODS):
        folder = ROOT / family / "trials" / tier / profile / method
        if (folder / "score.json").exists():
            yield folder, [family, "trial", tier], "surface-review" if family == "surface" else "agent"
    for family, names in {"batch": ("one", "three-a", "three-b", "routine"),
                          "material": ("one", "two-a", "two-b", "three")}.items():
        for name in names:
            folder = ROOT / family / name
            if (folder / "poses.npz").exists():
                yield folder, [family, "teaching", name], "matt" if family == "material" else "agent"
    for family, prefix in (("surface", "lamp"), ("workspace", "workspace_priority")):
        for folder in sorted((ROOT / family / prefix / "visits").glob("*")):
            if (folder / "receipt.json").is_file():
                yield folder, [family, "teaching", folder.name], "surface-review" if family == "surface" else "agent"


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def recover():
    """Recreate absent archives separately and compare the full measured result and native film."""
    from tools import bench_active_surface, bench_workspace_priority
    from tools import bench_batch_review, bench_material_identity
    adapters = {"workspace": bench_workspace_priority, "surface": bench_active_surface,
                "batch": bench_batch_review, "material": bench_material_identity}

    for original, (family, visit, layout), _ in candidates():
        key = original.relative_to(ROOT)
        dest = ROOT / "film-replays" / key
        if (original / "poses.npz").exists() or (dest / "verified.json").exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        module = adapters[family]
        if visit == "trial":
            code = (original / "generated.py").read_text()
            # Match each physical field emitted by the adapter with the saved trial score.
            outcome = module.run(layout, code, dest)
            saved = json.loads((original / "score.json").read_text())
            if any(saved.get(k) != v for k, v in outcome.items()):
                raise ValueError(f"Outcome mismatch for {key}")
        else:
            cls = module.Workspace if family == "workspace" else module.Bench
            cls.record_review_states = True
            initial = layout == "initial"
            profile = "a" if initial else layout[-1]
            module._visit(dest, initial, profile, layout.startswith("routine"))
            if json.loads((dest / "receipt.json").read_text()) != json.loads((original / "receipt.json").read_text()):
                raise ValueError(f"Teaching receipt mismatch for {key}")
        def content_hash(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        for f in original.rglob("*.jpg"):
            counterpart = dest / f.relative_to(original)
            if visit == "teaching" and not counterpart.is_file():
                raise ValueError(f"Missing learner still in replay: {counterpart}")
            if counterpart.exists() and content_hash(f) != content_hash(counterpart):
                raise ValueError(f"Teaching image mismatch for {f}")
        native = "execution.mp4"
        hashes = [content_hash(folder / native) for folder in (original, dest)]
        comparison = {"native_bytes_identical": hashes[0] == hashes[1]}
        if hashes[0] != hashes[1]:
            # Container encoders may include build metadata. Require every decoded RGB frame.
            def rgb_digest(path):
                frames = imageio_ffmpeg.read_frames(str(path))
                meta = next(frames)
                h = hashlib.sha256(str((meta["size"], meta["fps"])).encode())
                for frame in frames:
                    h.update(frame)
                return h.hexdigest()
            hashes = [rgb_digest(folder / native) for folder in (original, dest)]
            if hashes[0] != hashes[1]:
                # Compare tiny pixel differences possible in independently encoded
                # movies. Exact physical receipts and every learner still must agree.
                left, right = (imageio_ffmpeg.read_frames(str(f / native)) for f in (original, dest))
                first, second = next(left), next(right)
                if any(first[k] != second[k] for k in ("size", "fps", "duration")):
                    raise ValueError(f"Native clip timing differs for {key}")
                max_mae, peak, count = 0., 0, 0
                for x, y in zip(left, right, strict=True):
                    count += 1
                    if x != y:
                        delta = np.abs(np.frombuffer(x, np.uint8).astype(np.int16) - np.frombuffer(y, np.uint8))
                        max_mae = max(max_mae, float(delta.mean()))
                        peak = max(peak, int(delta.max()))
                if max_mae > .01 or peak > 16 or count < 2:
                    raise ValueError(f"Native timeline mismatch for {key}: {max_mae}, {peak}")
                comparison.update(checked_frames=count, max_frame_mae=max_mae, peak_pixel_delta=peak)
        (dest / "verified.json").write_text(json.dumps(dict(original=str(original), native_digest=hashes[0], comparison=comparison)))
        print(f"Verified native replay {key}", flush=True)


def audit_index():
    """Independently resolve every index entry to its own measured scene and full timeline."""
    index = json.loads((DEST / "films.json").read_text())
    checked, decoded = {}, {}
    for folder, case, camera in candidates():
        key = str(folder.relative_to(ROOT))
        if key not in index:
            continue
        src = folder / "poses.npz"
        replay = not src.is_file()
        if replay:
            src = ROOT / "film-replays" / key / "poses.npz"
            if not src.with_name("verified.json").is_file():
                raise ValueError(f"Missing verified reconstruction for {key}")
        digest, duration = trajectory(src, camera)
        dest = DEST / index[key]
        if dest != DEST / "films" / digest / "review.mp4":
            raise ValueError(f"Film assignment does not match measured trajectory for {key}")
        if digest not in decoded:
            meta = json.loads((dest.parent / "render.json").read_text())
            original = Path(meta["simulator_source"])
            if trajectory(original, camera)[0] != digest:
                raise ValueError(f"Rendered trajectory differs for {key}")
            validate_film(dest.parent, original)
            if camera == "surface-review":
                mount = meta["camera_mount"]
                if meta["review_framing"] != "four-decision-workbench" or not np.allclose(
                    mount["position"], (-.56, -.30, 1.23)
                ) or mount["vertical_fov_degrees"] != 43:
                    raise ValueError(f"Surface review camera mismatch for {key}")
            frame_count, seconds = imageio_ffmpeg.count_frames_and_secs(str(dest))
            if frame_count != len(meta["frame_times"]):
                raise ValueError(f"Frame count differs for {key}")
            decoded[digest] = dict(seconds=seconds, frames=frame_count)
        checked[key] = dict(source=str(src), regenerated=replay, scene_constructor=case,
                            full_trajectory_sha256=digest, source_seconds=duration,
                            file=index[key], **decoded[digest])
    if set(checked) != set(index):
        raise ValueError("Film index contains unmapped study paths.")
    write(ROOT / "film-audit.json", dict(primary=sum("/trials/" in k for k in checked),
          teaching=sum("/trials/" not in k for k in checked), unique=len(decoded), entries=checked))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--index-ready", action="store_true", help="Index separately rendered films")
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        audit_index()
        return
    if args.recover:
        recover()
        return
    DEST.mkdir(parents=True, exist_ok=True)
    index_path = DEST / "films.json"
    paths, pending = {}, {}
    index = json.loads(index_path.read_text()) if index_path.is_file() else {}
    with ThreadPoolExecutor(args.workers) as pool:
        while True:
            missing = []
            for folder, case, camera in candidates():
                key = str(folder.relative_to(ROOT))
                if key in paths:
                    continue
                src = folder / "poses.npz"
                if not src.exists():
                    src = ROOT / "film-replays" / key / "poses.npz"
                    if not src.exists() or not src.with_name("verified.json").exists():
                        missing.append(key)
                        continue
                digest, duration = trajectory(src, camera)
                if args.index_ready and not (DEST / "films" / digest / "render.json").exists():
                    continue
                paths[key] = digest
                if digest not in pending:
                    pending[digest] = pool.submit(render, src, case, camera, digest, duration)
            for key, digest in paths.items():
                if pending[digest].done():
                    movie = pending[digest].result()
                    if index.get(key) != movie:
                        index[key] = movie
                        print(key, movie, flush=True)
            write(DEST / "films.json", index)
            write(ROOT / "film-status.json", dict(verified=len(index), unique=len(pending),
                  primary=sum("/trials/" in key for key in index), missing_pose_archives=missing))
            if all(f.done() for f in pending.values()) and len(index) == len(paths) and (not args.follow or len(paths) == 114):
                return
            time.sleep(8)


if __name__ == "__main__":
    main()
