"""Extract the physical feedback interval from five-family teaching recordings."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from visual_prefs import five_cost, five_photo_game
from visual_prefs.five_media import FAMILIES
from visual_prefs.interaction_study import save, sha
from visual_prefs.playback import Playback

FPS = 6
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def read(path):
    return json.loads(path.read_text())


def photo_states(module, seed, choice, corrected):
    scene, case = module.build("photo", "teach", seed)
    if corrected:
        case.human = module.feedback("photo", scene, case, choice)
    playback = Playback(scene, FPS)
    for event in module.play(playback, case, choice, correct=corrected, visible=corrected):
        wrist = scene.avatar.ids[scene.avatar.joints["right_hand"]]
        yield (
            event,
            np.r_[playback.targets["right"], playback.grips["right"]],
            playback.data.mocap_pos[playback.ids["print"]].copy(),
            playback.data.mocap_pos[wrist].copy(),
            playback.data.mocap_pos[playback.ids["cargo"]].copy(),
        )


def photo_interval(data, supplement, trace):
    module = five_cost if supplement else five_photo_game
    args = (module, data["source_seed"], data["source_choice"])
    previous_hand = np.zeros(4)
    previous_print = np.zeros(3)
    active, print_motion, overlap, wrists = [], [], [], []
    corrected, silent = photo_states(*args, True), photo_states(*args, False)
    last_cargo = None
    for a, b, source in zip(corrected, silent, trace["events"], strict=True):
        key = (source["index"], source["actor"], source["action"])
        for sample in (a[0], b[0]):
            if (sample.index, sample.actor, sample.action) != key:
                raise ValueError("Paired photo replay differs from the source clock")
        hand = a[1] - b[1]
        print_offset = a[2] - b[2]
        hand_moved = not np.allclose(hand, previous_hand, rtol=0, atol=1e-8)
        print_moved = not np.allclose(print_offset, previous_print, rtol=0, atol=1e-8)
        cargo_moved = last_cargo is not None and np.linalg.norm(a[4] - last_cargo) > 1e-8
        if hand_moved or print_moved:
            active.append(source["index"])
            wrists.append(float(np.linalg.norm(a[3] - b[3])))
            if cargo_moved:
                overlap.append(source["index"])
        if print_moved:
            print_motion.append(source["index"])
        previous_hand, previous_print, last_cargo = hand, print_offset, a[4]
    if not active or not print_motion or not overlap or np.max(abs(previous_hand)) > 1e-8:
        raise ValueError("Incomplete photo intervention or missing robot/person overlap")
    np.testing.assert_allclose(a[2], trace["final_positions_m"]["print"], atol=1e-6)
    return (
        active[0],
        active[-1],
        {
            "method": "Paired corrected and silent 6 fps replay, synchronized to every recorded event. The first changed right-hand target, grip or print offset starts the interval. The final change includes the hand's return to rest. A stationary translated photograph does not extend it.",
            "print_motion_frames": print_motion,
            "concurrent_cargo_motion_frames": overlap,
            "peak_replayed_wrist_separation_m_within_cut": max(wrists),
        },
    )


def actor_interval(events):
    active = [e for e in events if e["actor"] in {"human", "human-left"}]
    if not active:
        raise ValueError("Observed intervention lacks person events")
    if active[-1]["action"] != "withdraw":
        raise ValueError("Last human sample is not a completed withdrawal")
    return (
        active[0]["index"],
        active[-1]["index"],
        {
            "method": "First through last source event performed by human or human-left, including approach and final withdrawal.",
            "first_event": active[0],
            "last_event": active[-1],
        },
    )


def decoded_thumbnails(path):
    cmd = [
        FFMPEG,
        "-v",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-vf",
        "scale=64:48",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-threads",
        "1",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 48, 64)


def process(root, folder, partial):
    records = [folder / f for f in ("results.json", "decisions.json")]
    source_data = next((p for p in records if p.is_file()), None)
    if not source_data:
        if partial:
            return "pending"
        raise FileNotFoundError(records[0])
    data = read(source_data)
    pointer = folder / "feedback-segment.json"
    if data.get("cue") != "intervene":
        if data.get("cue") not in (None, "silent") or pointer.exists():
            raise ValueError(f"Unexpected or stale feedback state in {folder}")
        return "no observed intervention"
    source = root / data["teaching_clip"]
    measure = source.parents[1] / "measurement.json"
    trace = read(measure)
    events = trace["events"]
    for i, sample in enumerate(events):
        if sample["index"] != i or abs(sample["time"] - i / FPS) > 1e-6:
            raise ValueError(f"Inconsistent clock in {measure}")
    if data["family"] == "photo":
        first, last, detail = photo_interval(data, folder.parent.name == "supplement", trace)
    else:
        first, last, detail = actor_interval(events)
    clip = folder / "feedback-segment.mp4"
    metadata = {
        "family": data["family"],
        "teaching_source": data["training_source"],
        "source": data["teaching_clip"],
        "source_sha256": sha(source),
        "measurement": str(measure.relative_to(root)),
        "measurement_sha256": sha(measure),
        "clip": str(clip.relative_to(root)),
        "fps": FPS,
        "first_frame": first,
        "last_frame_inclusive": last,
        "source_start_s": first / FPS,
        "source_end_exclusive_s": (last + 1) / FPS,
        "frames": last - first + 1,
        **detail,
    }
    if pointer.is_file() and clip.is_file():
        old = read(pointer)
        if all(old.get(k) == v for k, v in metadata.items()) and old.get("clip_sha256") == sha(
            clip
        ):
            return f"verified existing frames {first}–{last}"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        output = Path(temp) / "cut.mp4"
        subprocess.run(
            [
                FFMPEG,
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(source),
                "-vf",
                f"trim=start_frame={first}:end_frame={last + 1},setpts=PTS-STARTPTS",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )
        originals = decoded_thumbnails(source)
        cut = decoded_thumbnails(output)
        if len(originals) != len(events) or len(cut) != last - first + 1:
            raise ValueError("Decoded frame counts disagree with the recorded clock")
        errors = np.abs(cut.astype(float) - originals[first : last + 1]).mean(axis=(1, 2))
        if np.max(errors) > 2:
            raise ValueError("Cut frames differ from corresponding source samples")
        metadata["max_frame_mean_absolute_luma_error_at_64x48"] = float(np.max(errors))
        metadata["clip_sha256"] = sha(output)
        output.replace(clip)
    save(pointer, metadata)
    return f"extracted {last - first + 1} frames, source {first}–{last}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--partial", action="store_true", help="Skip families awaiting results")
    args = parser.parse_args()
    root = args.run.resolve()
    folders = [root / name for name in FAMILIES]
    folders += [
        root / "supplement" / name
        for name in ("photo", "game")
        if (root / "supplement" / name).is_dir()
    ]
    for folder in folders:
        print(f"{folder.relative_to(root)}: {process(root, folder, args.partial)}", flush=True)


if __name__ == "__main__":
    main()
