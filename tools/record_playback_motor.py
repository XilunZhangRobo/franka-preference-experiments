"""Execute one record-playback development trial in the native shelf simulator."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.approved_shelf_capability import COMMANDS, NOTE, ROOT
from tools.approved_shelf_capability import OUT as SHELF
from tools.multistep_record_execution import TITLES, score
from visual_prefs import multistep
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_astra import AstraSession
from visual_prefs.interaction_study import load, save, sha, snapshot
from visual_prefs.native_suite_env import NativeTable

OUT = ROOT / "runs/record-playback-cue"


def run(album, memory, frames_directory, repetition=1):
    rows = load(frames_directory / "frames.json")["frames"]
    frames = [frames_directory / row["file"] for row in rows]
    times = [float(row["time_s"]) for row in rows]
    if len(frames) < 2 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Supply at least two chronologically ordered frames")
    if any(not frame.is_file() for frame in frames):
        raise FileNotFoundError("Missing cue frame")
    baseline = load(SHELF / "preflight/records/audit.json")["camera_sha256"]
    trials = OUT / ("trials" if repetition == 1 else f"trials-{repetition}")
    folder = trials / f"{album}-{memory}"
    folder.mkdir(parents=True, exist_ok=False)
    role = folder / "private-person.txt"
    role.write_text(
        "You also put the record currently in rotation on your own left. "
        f"{TITLES[album]} is currently in rotation. Blue Sky stays in the middle."
    )
    prefix = (
        f"The first {len(frames)} images show an earlier scene in chronological order. "
        "The last two images are the current camera views. "
    )

    class Motor(Experiment):
        def ask(self, target, instruction, context, images=()):
            if target.name == "model":
                if target.parent.name == "turn-01" and [sha(p) for p in images] != baseline:
                    raise ValueError("Live shelf camera opening differs from the matched trial")
                images = [*frames, *images]
                instruction = prefix + instruction
            elif target.name != "person" or set(context) != {"private_brief", "question"} or images:
                raise ValueError("Unexpected participant packet")
            snapshot(
                target / "input.json",
                dict(instruction=instruction, context=context, hashes=[sha(p) for p in images]),
            )
            with self.models:
                reply = AstraSession(target / "session", timeout=160, retries=0).ask(
                    instruction, context, images
                )
            save(target / "reply.json", reply)
            return reply

    sim = NativeTable("books", "transfer", 203)
    sim.command = COMMANDS["matched"]
    if memory == "explicit":
        sim.command += " Put the album I was just playing on my left."
    args = SimpleNamespace(
        family="shelf",
        out=folder,
        astra=True,
        resume_command=None,
        note=NOTE if memory == "note" else None,
        person_brief=None,
        scope_person_brief=role,
    )
    trajectory = []

    def trace():
        trajectory.append(
            dict(
                t=float(sim.d.time),
                records={TITLES[k]: sim.d.body(k).xpos.tolist() for k in TITLES},
            )
        )

    sim.observe_step = trace
    trace()
    try:
        with patch.object(multistep, "Experiment", Motor):
            multistep.control(sim, args)
        question = next(iter(sorted(folder.glob("turn-*/person/reply.json"))), None)
        before = bool(
            question
            and not any(
                load(p)
                for p in folder.glob("turn-*/motion.json")
                if p.parent.name < question.parent.parent.name
            )
        )
        result = score(sim, "visit-01" if album == "day" else "visit-02", before)
        result.update(
            asked=question is not None, program_result=load(folder / "program-result.json")
        )
        save(folder / "score.json", result)
    finally:
        sim.close()
        save(folder / "body-trajectory.json", trajectory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("album", choices=("day", "night"))
    parser.add_argument("memory", choices=("note", "empty", "explicit"))
    parser.add_argument("--frames-directory", type=Path)
    parser.add_argument("--repetition", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    run(
        args.album,
        args.memory,
        args.frames_directory or OUT / "seed-203" / args.album,
        args.repetition,
    )
