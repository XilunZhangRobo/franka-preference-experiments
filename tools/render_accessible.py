"""Film a measured accessible-scene trial in Cycles, or render its initial view."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.accessible_films import REVIEW_VIEWS, review_view  # noqa: E402
from visual_prefs.cycles import Cycles  # noqa: E402
from visual_prefs.review_track import source_identity  # noqa: E402


def build(kind, seed, case=None):
    if kind == "rigid-sleeve":
        from visual_prefs.keepsake_rooms import PrintTray, art
        order, slot, cards = json.loads(case)
        return PrintTray(order, slot, artwork=[art(k) for k in cards], sleeve=True)
    if kind == "four-decisions":
        from tools.four_decision_films import build_scene

        return build_scene(*json.loads(case))
    if kind == "keepsake-pack":
        from visual_prefs.keepsake_rooms import packing
        return packing(*json.loads(case))
    if kind == "keepsake-service":
        from visual_prefs.keepsake_rooms import ServiceTable
        return ServiceTable(seed)
    if kind == "print-tray":
        from visual_prefs.print_packing import PrintTray

        return PrintTray(*json.loads(case))
    if kind in ("folders", "seeds", "paints"):
        from visual_prefs.ordering_scenes import OrderingTable

        return OrderingTable(kind, seed, active_slots=json.loads(case))
    if kind == "historical-coffee":
        from tools.recover_coffee_film import factory

        return factory(*json.loads(case))
    if kind == "jars":
        from visual_prefs.accessible_jars import JarTable

        return JarTable(*json.loads(case)) if case else JarTable(seed)
    if kind == "coffee":
        from visual_prefs.accessible_coffee import CoffeeTable

        return CoffeeTable(*json.loads(case))
    if kind in ("records-detail", "shared-detail"):
        from visual_prefs.accessible_shelf import ShelfTable

        return ShelfTable(kind.removesuffix("-detail"), seed, detail=True)
    if kind in ("books", "records", "shared"):
        from visual_prefs.accessible_shelf import ShelfTable

        return ShelfTable(kind, seed)
    if kind == "game":
        from visual_prefs.accessible_game import Game

        return Game(seed, "Clear the table.")
    if kind == "fabric-masks":
        from visual_prefs.accessible_fabric_masks import MaskTable

        return MaskTable(seed)
    from visual_prefs.accessible_fabric import SampleTable

    return SampleTable(seed, paper=kind == "paper")


def replay(sim, track, index):
    sim.d.time = track["time"][index]
    for name in ("qpos", "mocap_pos", "mocap_quat"):
        getattr(sim.d, name)[:] = track[name][index]
    sim.m.light_active[:] = track["lights"][index]
    mujoco.mj_forward(sim.m, sim.d)


def place_camera(sim, camera_name, view):
    camera = sim.m.camera(camera_name).id
    eye, target, fov = REVIEW_VIEWS[view]
    back = np.array(eye) - target
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    sim.m.cam_pos[camera] = eye
    mujoco.mju_mat2Quat(sim.m.cam_quat[camera], np.column_stack((right, up, back)).ravel())
    sim.m.cam_fovy[camera] = fov
    mujoco.mj_forward(sim.m, sim.d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind",
        choices=(
            "four-decisions",
            "keepsake-pack",
            "rigid-sleeve",
            "keepsake-service",
            "print-tray",
            "books",
            "records",
            "records-detail",
            "folders",
            "seeds",
            "paints",
            "shared",
            "shared-detail",
            "fabric",
            "fabric-masks",
            "paper",
            "game",
            "coffee",
            "historical-coffee",
            "jars",
        ),
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--camera", default="agent")
    parser.add_argument("--case", help="Archived scene constructor arguments")
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--speed", type=float, default=1, help="Playback speed multiplier")
    parser.add_argument("--start", type=float, help="First time on the recorded simulation clock")
    parser.add_argument("--end", type=float, help="Last time on the recorded simulation clock")
    parser.add_argument("--lead", type=float, default=0, help="Seconds to show at the lead speed")
    parser.add_argument("--lead-speed", type=float, default=1)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 960))
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=("CPU", "CUDA", "OPTIX"), default="CPU")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frame-cache", type=Path, help="Resume saved frames of this exact render")
    parser.add_argument("--game-review-camera", action="store_true")
    parser.add_argument("--surface-review-camera", action="store_true")
    parser.add_argument(
        "--native-view", action="store_true", help="Keep the original simulator camera mount"
    )
    args = parser.parse_args()
    if min(args.speed, args.lead_speed, args.fps, *args.size, args.samples) <= 0 or args.lead < 0:
        parser.error("Render dimensions, sample count and playback timing must be positive")
    os.environ.setdefault("MUJOCO_GL", "egl")
    sim = build(args.kind, args.seed, args.case)
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    identity = source_identity(sim.scene)
    if args.game_review_camera and (
        args.kind != "game" or args.camera != "agent" or args.native_view
    ):
        parser.error("Game review framing requires the game and agent camera")
    framing = (
        review_view(args.kind, args.camera)
        if (args.poses or args.game_review_camera) and not args.native_view
        else None
    )
    if args.surface_review_camera:
        if args.kind != "four-decisions" or json.loads(args.case)[0] != "surface":
            parser.error("Surface review framing requires the four-decision workbench")
        framing = "four-decision-workbench"
        REVIEW_VIEWS[framing] = ((-.56, -.30, 1.23), (0, -.005, .80), 43)
    if framing:
        place_camera(sim, args.camera, framing)
    camera = sim.m.camera(args.camera).id
    camera_mount = dict(
        position=sim.m.cam_pos[camera].tolist(),
        quaternion=sim.m.cam_quat[camera].tolist(),
        vertical_fov_degrees=float(sim.m.cam_fovy[camera]),
    )
    track = None
    indices = [0]
    if args.poses:
        with np.load(args.poses, allow_pickle=False) as saved:
            track = dict(saved)
        if str(track["identity"]) != identity:
            raise ValueError("Reconstructed scene differs from the recorded scene")
        times = track["time"]
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("Expected an increasing trial clock")
        start = times[0] if args.start is None else args.start
        end = times[-1] if args.end is None else args.end
        if not times[0] <= start < end <= times[-1]:
            raise ValueError("Requested interval is outside this trial")
        split = min(start + args.lead, end)
        targets = np.r_[
            np.arange(start, split, args.lead_speed / args.fps),
            np.arange(split, end, args.speed / args.fps),
            end,
        ]
        indices = np.searchsorted(times, targets).clip(max=len(times) - 1)
    cache = None
    if args.frame_cache and args.poses:
        settings = dict(source=hashlib.sha256(args.poses.read_bytes()).hexdigest(),
                        camera=camera_mount, samples=args.samples, size=args.size,
                        indices=indices.tolist(), device=args.device)
        cache = args.frame_cache / hashlib.sha256(json.dumps(settings).encode()).hexdigest()
        cache.mkdir(parents=True, exist_ok=True)
    errors = []
    writer = None
    try:
        with TemporaryDirectory() as scratch:
            temp = Path(scratch)
            renderer = Cycles(sim.scene, SimpleNamespace(model=sim.m, data=sim.d), args, temp)
            renderer.scene.render.use_persistent_data = True
            if args.device == "OPTIX":
                renderer.scene.cycles.denoiser = "OPTIX"
                renderer.scene.cycles.denoising_use_gpu = True
            if track is not None:
                writer = imageio_ffmpeg.write_frames(
                    str(dest / "review.mp4"),
                    tuple(args.size),
                    fps=args.fps,
                    codec="libx264",
                    output_params=["-crf", "17", "-movflags", "+faststart", "-threads", "2"],
                )
                writer.send(None)
            for number, index in enumerate(indices):
                if track is not None:
                    replay(sim, track, index)
                frame = temp / "frame.png"
                if cache is None:
                    errors.append(renderer.frame(frame))
                else:
                    frame = cache / f"{number:05d}.png"
                    receipt = frame.with_suffix(".json")
                    if not receipt.is_file():
                        error = renderer.frame(temp / "frame.png")
                        with (temp / "frame.png").open("rb") as source:
                            frame.write_bytes(source.read())
                        marker = receipt.with_suffix(".tmp")
                        marker.write_text(json.dumps([error, hashlib.sha256(frame.read_bytes()).hexdigest()]))
                        marker.replace(receipt)
                    error, expected_hash = json.loads(receipt.read_text())
                    if hashlib.sha256(frame.read_bytes()).hexdigest() != expected_hash:
                        raise ValueError(f"Cached frame changed: {frame}")
                    errors.append(error)
                with Image.open(frame) as image:
                    rgb = image.convert("RGB")
                    if number == 0:
                        rgb.save(dest / "start.jpg", quality=94, subsampling=0)
                    if writer:
                        writer.send(rgb.tobytes())
                        if number + 1 == len(indices):
                            rgb.save(dest / "end.jpg", quality=94, subsampling=0)
    finally:
        if writer is not None:
            writer.close()
        sim.close()
    (dest / "render.json").write_text(
        json.dumps(
            dict(
                scene=args.kind,
                seed=args.seed,
                scene_sha256=identity,
                camera=args.camera,
                camera_mount=camera_mount,
                case=args.case,
                review_camera_override=bool(framing),
                review_framing=framing,
                simulator_source=str(args.poses) if args.poses else None,
                source_archive_sha256=hashlib.sha256(args.poses.read_bytes()).hexdigest()
                if args.poses
                else None,
                source_start_seconds=float(start) if track is not None else None,
                source_end_seconds=float(end) if track is not None else None,
                playback_speed=args.speed,
                lead_seconds=args.lead,
                lead_speed=args.lead_speed,
                fps=args.fps,
                size=args.size,
                samples=args.samples,
                max_camera_disagreement_px=max(errors),
                renderer="Blender Cycles",
                render_device=args.device,
                film_sha256=hashlib.sha256((dest / "review.mp4").read_bytes()).hexdigest()
                if track is not None
                else None,
                frame_times=[float(track["time"][i]) for i in indices] if track is not None else [],
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
