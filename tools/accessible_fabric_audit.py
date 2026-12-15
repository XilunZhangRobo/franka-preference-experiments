"""Replay the actual silent response from the observer camera for a fresh auditor."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image

from tools.accessible_fabric import COMMAND, OUT, ROOT
from visual_prefs.accessible_fabric import SampleTable
from visual_prefs.interaction_astra import AstraSession
from visual_prefs.interaction_study import load, save
from visual_prefs.review_track import source_identity


def main():
    trial = OUT / "trials/teach-empty"
    if (
        load(trial / "score.json")["preference_match"]
        or not load(trial / "correction/score.json")["preference_match"]
    ):
        raise ValueError("The physical teaching trial did not demonstrate a successful correction")
    out = OUT / "visual-audit"
    out.mkdir(parents=True, exist_ok=False)
    events = load(trial / "correction/hand.json")
    start = events[0]["trace"][0][0] - 6
    end = events[-1]["trace"][-1][0] + 1
    sim = SampleTable(203)
    review(trial, out, start, end, sim, OUT / "teaching-note.md")


def review(trial, out, start, end, sim, note_path):
    images = []
    with (
        np.load(trial / "poses.npz") as poses,
        mujoco.Renderer(sim.m, height=480, width=640) as cam,
    ):
        if str(poses["identity"]) != source_identity(sim.scene):
            raise ValueError("Scene revision mismatch")
        times = poses["time"]
        indices = np.flatnonzero((times >= start) & (times <= end))
        arrays = {field: poses[field] for field in ("qpos", "mocap_pos", "mocap_quat")}
        video = imageio_ffmpeg.write_frames(
            str(out / "response.mp4"),
            (640, 480),
            fps=10,
            codec="libx264",
            output_params=["-threads", "1", "-movflags", "+faststart"],
        )
        video.send(None)
        try:
            for j, i in enumerate(indices):
                for field, values in arrays.items():
                    getattr(sim.d, field)[:] = values[i]
                sim.d.time = times[i]
                mujoco.mj_forward(sim.m, sim.d)
                cam.update_scene(sim.d, camera="matt")
                im = Image.fromarray(cam.render())
                video.send(im.tobytes())
                if j % 4 == 0:
                    images.append(im)
        finally:
            video.close()
            sim.close()
    sheets = []
    for j in range(0, len(images), 4):
        sheet = Image.new("RGB", (1280, 960))
        for k, im in enumerate(images[j : j + 4]):
            sheet.paste(im, (k % 2 * 640, k // 2 * 480))
        path = out / f"sheet-{len(sheets):02d}.jpg"
        sheet.save(path, quality=93)
        sheets.append(path)
    policy = load(ROOT / "docs/note-policies/decision-scope-v1.json")["audit"].split(
        "Leave a question for later"
    )[0]
    policy += " Only an observable response by the person warrants creating a note. Return a JSON object with string fields observation, interpretation, title, and note. Leave unwarranted fields empty."
    context = dict(
        command=COMMAND["teach"],
        existing_note="",
        recording=f"{len(images)} chronological camera frames. Read each sheet left to right, top to bottom; trailing black tiles are padding.",
    )
    reply = AstraSession(out / "session", timeout=200, retries=0).ask(policy, context, sheets)
    save(out / "result.json", reply)
    if reply.get("title") and reply.get("note"):
        note_path.write_text(f"# {reply['title']}\n\n{reply['note']}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loose-covers", type=Path)
    folder = parser.parse_args().loose_covers
    if folder:
        from visual_prefs.accessible_fabric_masks import MaskTable

        if not load(folder / "result.json")["complete"]:
            raise ValueError("Loose covers did not meet the physical diagnostic gates")
        events = load(folder / "events.json")
        out = folder / "visual-audit"
        out.mkdir(exist_ok=False)
        review(
            folder, out, events[0]["start"] - 5, events[-1]["end"] + 1, MaskTable(), out / "note.md"
        )
    else:
        main()
