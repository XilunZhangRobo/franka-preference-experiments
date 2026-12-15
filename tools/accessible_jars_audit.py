"""Review a chronological, image-only recording of the physical teaching encounter."""

import argparse

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image

from tools.accessible_jars import COMMANDS, OUT, ROOT
from visual_prefs.accessible_jars import TEACH_SEED, JarTable
from visual_prefs.interaction_astra import AstraSession
from visual_prefs.interaction_study import load, save, sha
from visual_prefs.review_track import source_identity


def prepare(diagnostic=False):
    base = OUT / "timing-diagnostic" if diagnostic else OUT
    trial = base / "teaching" if diagnostic else OUT / "trials/teach-empty-after-placement"
    score = load(trial / "score.json")
    events = load(trial / "human-response.json")
    if not score["labels_complete"] or not events or score["preference_match"]:
        raise ValueError("Require a completed actual batch with a demonstrated physical correction")
    folder = base / "inspections"
    folder.mkdir(parents=True, exist_ok=False)
    sim = JarTable(TEACH_SEED)
    sheets = []
    times = []
    with np.load(trial / "poses.npz") as src:
        if str(src["identity"]) != source_identity(sim.scene):
            raise ValueError("Scene does not match the archived teaching trajectory")
        end = events[-1]["end"] + 3
        keep = src["time"] <= end
        subset = {k: (src[k][keep] if k != "identity" else src[k]) for k in src.files}
    sim.close()
    sim = JarTable(TEACH_SEED, review=True)
    subset["identity"] = source_identity(sim.scene)
    np.savez_compressed(folder / "poses.npz", **subset)
    writer = imageio_ffmpeg.write_frames(
        str(folder / "execution.mp4"),
        (640, 480),
        fps=10,
        codec="libx264",
        output_params=["-threads", "1", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        with mujoco.Renderer(sim.m, height=480, width=640) as camera:
            for i, t in enumerate(subset["time"]):
                for key in ("qpos", "mocap_pos", "mocap_quat"):
                    getattr(sim.d, key)[:] = subset[key][i]
                sim.d.time = t
                mujoco.mj_forward(sim.m, sim.d)
                camera.update_scene(sim.d, camera="inspection")
                image = Image.fromarray(camera.render())
                writer.send(image.tobytes())
                if i % 5:
                    continue
                k = len(times) % 4
                if k == 0:
                    sheet = Image.new("RGB", (1280, 960))
                sheet.paste(image, (640 * (k % 2), 480 * (k // 2)))
                times.append(float(t))
                if k == 3:
                    path = folder / f"sheet-{len(sheets):02d}.jpg"
                    sheet.save(path, quality=94)
                    sheets.append(path)
            if len(times) % 4:
                path = folder / f"sheet-{len(sheets):02d}.jpg"
                sheet.save(path, quality=94)
                sheets.append(path)
    finally:
        writer.close()
        sim.close()
    save(
        folder / "source.json",
        dict(
            source_pose_sha256=sha(trial / "poses.npz"),
            frame_times=times,
            published_camera="inspection",
            sheets=[p.name for p in sheets],
        ),
    )


def audit(diagnostic=False):
    base = OUT / "timing-diagnostic" if diagnostic else OUT
    films = base / "inspections"
    index = load(films / "source.json")
    out = base / "audit"
    out.mkdir(exist_ok=False)
    policy = load(ROOT / "docs/note-policies/decision-scope-v1.json")["audit"].split(
        "Leave a question for later"
    )[0]
    policy += " Create a note only if the person's visible response warrants it. Return JSON with string fields observation, interpretation, title, and note."
    context = dict(
        command=COMMANDS["teach"],
        existing_note="",
        recording=f"{len(index['frame_times'])} chronological camera frames at two per second. Read each sheet from upper left to lower right. Trailing black tiles are padding.",
    )
    reply = AstraSession(out / "session", timeout=240, retries=0).ask(
        policy, context, [films / name for name in index["sheets"]]
    )
    save(out / "result.json", reply)
    if reply.get("title") and reply.get("note"):
        (out / "note.md").write_text(f"# {reply['title']}\n\n{reply['note']}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "audit"))
    p.add_argument("--diagnostic", action="store_true")
    a = p.parse_args()
    {"prepare": prepare, "audit": audit}[a.mode](a.diagnostic)
