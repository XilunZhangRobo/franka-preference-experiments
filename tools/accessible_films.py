"""Review-film provenance and timing checks shared by the publisher and offline reader."""

import hashlib
import json
import math

import numpy as np
from PIL import Image

# Presentation cameras are fixed in world coordinates. Controller images keep
# their original camera throughout teaching and inference.
REVIEW_VIEWS = {
    "keepsake-bench": ((0.56, -0.38, 1.24), (0.015, 0.005, 0.825), 46),
    "game-table": ((0.43, -0.31, 1.18), (0, 0, 0.77), 34),
    "jar-inspection": ((-0.59, -0.20, 1.25), (-0.065, 0.085, 0.83), 47),
    "sample-counter": ((0, 0.245, 1.22), (0, 0.05, 0.765), 61),
    "coffee-table": ((-0.65, 0.03, 1.24), (0, 0, 0.78), 36),
    "book-shelf": ((0.65, -0.41, 1.28), (0, -0.02, 0.819), 43),
    "record-shelf": ((0.72, -0.46, 1.35), (0.105, -0.05, 0.819), 48),
}


def review_view(kind, camera):
    if camera == "agent":
        return {
            "keepsake-pack": "keepsake-bench",
            "rigid-sleeve": "keepsake-bench",
            "keepsake-service": "keepsake-bench",
            "game": "game-table",
            "jars": "jar-inspection",
            "fabric": "sample-counter",
            "paper": "sample-counter",
            "coffee": "coffee-table",
            "historical-coffee": "coffee-table",
            "books": "book-shelf",
            "records": "record-shelf",
            "records-detail": "record-shelf",
            "shared": "record-shelf",
            "shared-detail": "record-shelf",
        }.get(kind)
    return None


def saved_view(meta):
    if "review_framing" in meta:
        return meta["review_framing"]
    if meta.get("review_camera_override") and meta.get("scene") == "game":
        return "game-table"
    return None


def matches_view(meta, kind, camera):
    name = review_view(kind, camera)
    if name != saved_view(meta) or meta.get("camera") != camera:
        return False
    if name is None:
        return True
    mount = meta.get("camera_mount", {})
    eye, target, fov = REVIEW_VIEWS[name]
    if mount.get("vertical_fov_degrees") != fov or not np.allclose(
        mount.get("position", [np.inf] * 3), eye, atol=1e-7, rtol=0
    ):
        return False
    q = np.asarray(mount.get("quaternion", []), dtype=float)
    if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1):
        return False
    # The camera looks along local -Z and its local +X points right.
    back = np.array(eye) - target
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    for axis, expected in (([0, 0, 1], back), ([1, 0, 0], right)):
        rotated = axis + 2 * np.cross(q[1:], np.cross(q[1:], axis) + q[0] * np.array(axis))
        if not np.allclose(rotated, expected, atol=1e-7, rtol=0):
            return False
    return True


FILM_FILES = ("review.mp4", "start.jpg", "end.jpg", "render.json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def validate_film(folder, source, interval=(None, None)):
    meta = load(folder / "render.json")
    movie = folder / "review.mp4"
    if (
        not meta.get("simulator_source")
        or not meta.get("camera")
        or meta.get("renderer") != "Blender Cycles"
    ):
        raise ValueError(
            f"{folder.name}: expected a Cycles render of an identified camera and source"
        )
    if meta["film_sha256"] != sha(movie) or meta["source_archive_sha256"] != sha(source):
        raise ValueError(f"{folder.name}: video or source trajectory digest changed")
    if meta["size"] != [960, 720] or meta["fps"] != 10 or meta["samples"] != 16:
        raise ValueError(f"{folder.name}: unexpected render dimensions, frame rate or samples")
    for frame in ("start.jpg", "end.jpg"):
        with Image.open(folder / frame) as poster:
            if poster.size != tuple(meta["size"]) or poster.format != "JPEG":
                raise ValueError(f"{folder.name}: invalid {frame}")
            poster.verify()
    with np.load(source, allow_pickle=False) as poses:
        source_times = poses["time"]
        if str(poses["identity"]) != meta["scene_sha256"] or len(meta["scene_sha256"]) != 64:
            raise ValueError(f"{folder.name}: render scene differs from pose archive")
        if (
            len(source_times) < 2
            or not np.isfinite(source_times).all()
            or not np.all(np.diff(source_times) > 0)
        ):
            raise ValueError(f"{folder.name}: invalid pose clock")
    a, b = meta["source_start_seconds"], meta["source_end_seconds"]
    if not (source_times[0] - 1e-7 <= a < b <= source_times[-1] + 1e-7):
        raise ValueError(f"{folder.name}: source interval outside pose archive")
    lower, upper = interval
    shown = source_times[
        (source_times >= (source_times[0] if lower is None else lower))
        & (source_times <= (source_times[-1] if upper is None else upper))
    ]
    if len(shown) < 2 or not np.allclose([a, b], [shown[0], shown[-1]], atol=1e-6, rtol=0):
        raise ValueError(f"{folder.name}: incomplete trial or wrong response interval")
    speed = 1 if b - a <= 20 else 6
    if meta["playback_speed"] != speed or meta["lead_seconds"] != 0:
        raise ValueError(f"{folder.name}: expected uniform {speed}× playback")
    times = np.asarray(meta["frame_times"], dtype=float)
    fps = meta["fps"]
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) < 0)
    ):
        raise ValueError(f"{folder.name}: invalid film frame clock")
    # At a requested cut the first sample can lie on the following 10 Hz pose.
    sample_gap = float(np.max(np.diff(source_times)))
    nearest = np.searchsorted(source_times, times).clip(1, len(source_times) - 1)
    distance = np.minimum(
        abs(times - source_times[nearest]), abs(times - source_times[nearest - 1])
    )
    if np.any(distance > 1e-6):
        raise ValueError(f"{folder.name}: film uses unrecorded pose times")
    target = np.minimum(a + np.arange(len(times)) * speed / fps, b)
    if np.max(abs(times - target)) > sample_gap + 1e-6 or abs(times[-1] - b) > sample_gap + 1e-6:
        raise ValueError(f"{folder.name}: skipped endpoints or nonuniform playback")
    if abs(len(times) / fps - (b - a) / speed) > 2 / fps + 1e-6:
        raise ValueError(f"{folder.name}: frame count disagrees with shown pose span")
    return meta


def verify_decoding(meta, width, height, duration):
    if [width, height] != meta["size"] or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Unexpected decoded dimensions or duration")
    fps = meta["fps"]
    span = meta["source_end_seconds"] - meta["source_start_seconds"]
    if (
        abs(duration - len(meta["frame_times"]) / fps) > 1 / fps + 1e-6
        or abs(duration - span / meta["playback_speed"]) > 2 / fps + 1e-6
    ):
        raise ValueError("Decoded video duration disagrees with the pose timeline")
