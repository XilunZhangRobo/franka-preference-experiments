"""Produce equally sized visual records of real movements by the simulated participant."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import mujoco
import numpy as np
from PIL import Image, ImageOps

from tools.four_decisions import ROOT as BENCH
from tools.four_decisions import module
from tools.packing_memory_trial import ARCHIVE
from visual_prefs.interaction_study import load, sha, snapshot
from visual_prefs.playback import Playback
from visual_prefs.study import correction, scene_for

ROOT = Path("runs/replay-load-v1")
TASKS = ("packing", "material", "batch", "workspace", "surface")
FAMILIES = (
    "receiving-hand",
    "gift-finishing",
    "cleaning-scent",
    "vegetable-texture",
    "lighting",
    "approach-side",
    "material-order",
)
TILE = (384, 288)


def sheet(images, dest):
    assert len(images) == 4
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = Image.new("RGB", (2 * TILE[0], 2 * TILE[1]))
    for i, im in enumerate(images):
        out.paste(ImageOps.pad(im.convert("RGB"), TILE), ((i % 2) * TILE[0], (i // 2) * TILE[1]))
    out.save(dest, quality=92)


def relevant(task, profile):
    folder = ROOT / "visits" / f"{task}-{profile}"
    if (folder / "visit.json").exists():
        return
    if task == "packing":
        src = ARCHIVE / "visits/clean" / ("family" if profile == "a" else "print") / "2"
        meta = load(src / "visit.json")
        action = dict(meta["strokes"])["relocate"]
        # Include the mounted papers at identification resolution, then the
        # contact and the completed move from the same fixed agent camera.
        files = [src / "camera/object-0.jpg", src / "camera/object-1.jpg"]
        images = [Image.open(f).copy() for f in files]
        selections = []
        for t in (action["start_s"] + 0.8, action["end_s"] + 0.8):
            n = round(t * 2)
            f = src / "camera" / f"sheet-{n // 4 + 1:02}.jpg"
            im = Image.open(f)
            w, h = im.width // 2, im.height // 2
            x, y = n % 2 * w, (n % 4 // 2) * h
            images.append(im.crop((x, y, x + w, y + h)))
            files.append(f)
            selections.append(n)
        command = meta["command"]
    else:
        command, files = module(task).inputs("contrast", profile, BENCH / task)[-1]
        selections = np.rint(np.linspace(0, len(files) - 1, 4)).astype(int).tolist()
        files = [files[i] for i in selections]
        images = [Image.open(f).copy() for f in files]
    sheet(images, folder / "visit.jpg")
    snapshot(
        folder / "visit.json",
        dict(
            command=command,
            files=list(map(str, files)),
            original_hashes=[sha(f) for f in files],
            selected=selections,
            image=sha(folder / "visit.jpg"),
        ),
    )


def capture(job):
    family, seed = job
    folder = ROOT / "visits" / f"{family}-{seed}"
    if (folder / "visit.json").is_file():
        return
    scene, case = scene_for(family, "teach", seed, "standard")
    case, visible, words = correction(case, scene, "silent")
    assert visible and not words and case.expected != case.default
    scene.root.find("visual/global").attrib.update(offwidth="640", offheight="480")
    sim = Playback(scene, 12)
    snapshots = []
    # The simulated human only responds after the incorrect robot action.
    for sample in sim.play(case, case.default, correct=True, visible=True):
        d = sim.data
        snapshots.append(
            (
                sample.actor,
                sample.action,
                d.qpos.copy(),
                d.mocap_pos.copy(),
                d.mocap_quat.copy(),
                sim.model.light_active.copy(),
                d.time,
            )
        )
    human = [i for i, row in enumerate(snapshots) if row[0].startswith("human")]
    robot = [i for i, row in enumerate(snapshots[: human[0]]) if row[0] == "robot"]
    assert robot and len(human) > 2
    indices = [robot[-1], human[len(human) // 3], human[2 * len(human) // 3], len(snapshots) - 1]
    images = []
    with mujoco.Renderer(sim.model, height=480, width=640) as camera:
        for i in indices:
            _, _, q, pos, rot, lights, t = snapshots[i]
            sim.data.qpos[:] = q
            sim.data.mocap_pos[:] = pos
            sim.data.mocap_quat[:] = rot
            sim.model.light_active[:] = lights
            sim.data.time = t
            mujoco.mj_forward(sim.model, sim.data)
            camera.update_scene(sim.data, camera="agent")
            images.append(Image.fromarray(camera.render()).copy())
    sheet(images, folder / "visit.jpg")
    snapshot(
        folder / "visit.json",
        dict(
            command=case.command,
            seed=seed,
            family=family,
            image=sha(folder / "visit.jpg"),
            robot_choice=case.default,
            expected=case.expected,
            response_frames=len(human),
            indices=indices,
            actions=[list(snapshots[i][:2]) for i in indices],
        ),
    )


def household_order(block):
    rows = []
    rng = Random(14188 + block)
    for seed in range(50):
        fams = list(FAMILIES)
        rng.shuffle(fams)
        rows.extend(f"{f}-{seed + 311}" for f in fams)
    return rows


def build_bank(extension=False):
    for t in TASKS:
        for p in ("a", "b"):
            relevant(t, p)
    first, last = (361, 410) if extension else (311, 360)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(capture, [(fam, seed) for seed in range(first, last + 1) for fam in FAMILIES])
        )
    all_images = [
        load(ROOT / "visits" / f"{family}-{seed}" / "visit.json")["image"]
        for seed in range(311, last + 1)
        for family in FAMILIES
    ]
    print(
        "Distinct rendered interventions", len(set(all_images)), "from", len(all_images), flush=True
    )
    assert len(set(all_images)) >= (420 if extension else 200)
    snapshot(
        ROOT / ("extended-bank.json" if extension else "bank.json"),
        dict(
            unique_sheets=len(set(all_images)),
            generated=len(all_images),
            families=list(FAMILIES),
            seeds=[311, last],
            duplicate_policy="Keep the first distinct image in each scheduled history; additional seeds replace byte-identical filmed movements before model inference.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extend", action="store_true")
    build_bank(parser.parse_args().extend)
