"""Replay historical Franka targets offline and check every decoded native frame."""

import argparse
from hashlib import sha256
import json
from itertools import zip_longest
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
import numpy as np

from tools import approved_dry_control as dry
from tools import multistep_watercolor_transfer as watercolor
from visual_prefs import native_photo
from visual_prefs.multistep import MultistepTable
from visual_prefs.native_suite_env import NativeTable

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/approved-capability"
OUT = ROOT / "runs/film-replay/coffee"


def read(path):
    return json.loads(path.read_text())


def factory(trial):
    """trial is relative to runs/approved-capability; all camera/scene assets are original."""
    folder = BASE / trial
    if (folder / "scene.json").exists():
        scene = read(folder / "scene.json")
        return MultistepTable(scene["family"], scene["seed"])
    cloth = "dry-control" in folder.parts
    plan = read(folder / "plan.json")
    phase = "exception" if cloth else "transfer"
    with patch.object(native_photo, "build", dry.prepare if cloth else watercolor.scene):
        sim = NativeTable("photo", phase, plan["seed"])
    if cloth:
        sim.observe_step = lambda: native_photo.observe(sim, "transfer")
    return sim


def frames(path):
    gen = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24", output_params=["-threads", "1"])
    try:
        next(gen)
        yield from gen
    finally:
        gen.close()


def recover(trial):
    folder = BASE / trial
    dest = OUT / trial
    dest.mkdir(parents=True, exist_ok=True)
    sim = factory(trial)
    sim.record_review_states = True
    worst = 0.0
    try:
        sim.record(dest)
        if (folder / "terminal-props.json").exists():
            paths = sorted(folder.glob("turn-*/motion.json"))
            motions = [m for p in paths for m in read(p)]
        else:
            result = read(folder / "result.json")
            motions = result["motion"]
        for m in motions:
            achieved = sim.move(m["command"])
            worst = max(worst, float(np.max(np.abs(np.array(achieved) - m["achieved"]))))
        sim.advance(250)
        if (folder / "terminal-props.json").exists():
            terminal = read(folder / "terminal-props.json")
            endpoint = max(
                float(np.linalg.norm(sim.d.body(n).xpos - v["final_xyz_m"]))
                for n, v in terminal.items()
            )
            events = (
                sim.intervention.events
                == read(folder / "coffee-measurements.json")["intervention_events"]
            )
            physical = endpoint < 1e-8 and events
        else:
            endpoint = None
            physical = sim.metrics() == result["measures"]
            events = None
    finally:
        sim.close()
    count = different = 0
    length_match = True
    worst_mae = 0.0
    for a, b in zip_longest(frames(folder / "execution.mp4"), frames(dest / "execution.mp4")):
        if a is None or b is None:
            length_match = False
            continue
        count += 1
        if a != b:
            different += 1
            worst_mae = max(
                worst_mae,
                float(
                    np.abs(
                        np.frombuffer(a, np.uint8).astype(np.int16) - np.frombuffer(b, np.uint8)
                    ).mean()
                ),
            )
    verified = bool(count and length_match and different == 0 and physical and worst == 0)
    receipt = dict(
        native=str((folder / "execution.mp4").relative_to(ROOT)),
        poses=str((dest / "poses.npz").relative_to(ROOT)),
        factory="tools.recover_coffee_film.factory",
        args=[trial],
        native_sha256=sha256((folder / "execution.mp4").read_bytes()).hexdigest(),
        poses_sha256=sha256((dest / "poses.npz").read_bytes()).hexdigest(),
        targets=len(motions),
        rounded_achieved_max_error=worst,
        physical_match=physical,
        terminal_max_error_m=endpoint,
        actor_events_match=events,
        decoded_frames=count,
        frame_count_match=length_match,
        unequal_frames=different,
        worst_frame_mean_absolute_rgb_error=worst_mae,
        verified=verified,
    )
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(trial, verified, count, different, worst_mae, worst, physical, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", nargs="*")
    a = p.parse_args()
    trials = a.trial or [
        str(f.parent.relative_to(BASE))
        for g in ("coffee", "watercolor")
        for f in sorted((BASE / g).rglob("execution.mp4"))
        if f.parent.name != "calibration"
    ]
    for trial in trials:
        recover(trial)
