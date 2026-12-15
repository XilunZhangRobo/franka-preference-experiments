"""Shared visual audit and recording lifecycle for repeated preference encounters."""

import fcntl
import json
import time
from contextlib import contextmanager
from pathlib import Path

from tools.multistep_cue_readback import contact_sheets
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_astra import AstraSession
from visual_prefs.interaction_study import load, save, sha, snapshot


@contextmanager
def model_slot():
    """Bound simultaneous requests across all repeated-study worker processes."""
    locks = Path("runs/repeated-five-v1/.model-slots")
    locks.mkdir(parents=True, exist_ok=True)
    # Only the head of the waiting line competes for the next vacancy. Each
    # process automatically releases both its locks if it exits unexpectedly.
    with (locks / "admission").open("a") as line:
        fcntl.flock(line, fcntl.LOCK_EX)
        while True:
            for i in range(2):
                with (locks / str(i)).open("a") as fd:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    fcntl.flock(line, fcntl.LOCK_UN)
                    yield
                    return
            time.sleep(0.5)


def recover_finished(folder):
    """Recover a completed fresh CLI reply left by an interrupted caller."""
    packet = folder / "input.json"
    lock = folder / "session/.lock"
    if not packet.is_file() or not lock.exists():
        return False
    expected = load(packet)
    with lock.open("a") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        for request in sorted(lock.parent.glob("*/request.json")):
            manifest = load(request)
            if (
                manifest["model"] != "gpt-6.2-astra"
                or manifest["persistent"]
                or manifest["previous_thread_id"] is not None
                or manifest["instruction"] != expected["instruction"]
                or manifest["context"] != expected["context"]
                or [im["sha256"] for im in manifest["images"]] != expected["hashes"]
            ):
                continue
            for log in sorted(request.parent.glob("attempt-*/events.jsonl")):
                if (log.parent / "result.json").exists():
                    return True
                try:
                    finished = any(
                        json.loads(line).get("type") == "turn.completed"
                        for line in log.read_text().splitlines()
                    )
                except ValueError:
                    continue
                if not finished:
                    continue
                if any(
                    sha(request.parent / im["file"]) != im["sha256"] for im in manifest["images"]
                ):
                    raise ValueError("Camera evidence differs from the original request")
                reply, thread = AstraSession._parse(log.parent, None)
                save(
                    log.parent / "result.json",
                    {
                        "thread_id": thread,
                        "reply": reply,
                        "elapsed_s": max(
                            0.0, log.stat().st_mtime - (log.parent / "argv.json").stat().st_mtime
                        ),
                        "recovered_from": "original completed model events",
                    },
                )
                return True
    return False


class RepeatedExperiment(Experiment):
    # The service can admit fresh controllers in roughly ten-minute batches.
    # Keep one original request alive across that wait without duplicating it.
    model_timeout_s = 750

    def ask(self, folder, prompt, context, images=()):
        if (folder / "reply.json").is_file() or recover_finished(folder):
            return super().ask(folder, prompt, context, images)
        with model_slot():
            return super().ask(folder, prompt, context, images)


def finish_recording(sim):
    """Flush one encounter while preserving the live physics world."""
    sim.close()
    sim.writer = sim.renderer = None


def visual_update(folder, command, old_note, intervention):
    """Only an observed participant intervention opens the visual review."""
    folder = Path(folder)
    if intervention:
        audit = folder / "visual-review"
        audit.mkdir(parents=True, exist_ok=True)
        sheets, frames = contact_sheets(folder / "execution.mp4", audit)
        prompt = (
            "What happened? What preference might explain it? When would it matter again? "
            "Use the person's visible response and existing note to revise the same short note. "
            "Keep the evidence, likely preference and remaining uncertainty distinct. "
            "If this adds no personal evidence, retain the prior note. "
            "Return JSON with observation and note."
        )
        reply = RepeatedExperiment(audit, 1).ask(
            audit / "model",
            prompt,
            {
                "command": command,
                "existing_note": old_note,
                "recording": f"{frames} chronological camera frames at 2 Hz, read across each sheet.",
            },
            sheets,
        )
        note = reply["note"].strip() or old_note
    else:
        note = old_note
    snapshot(
        folder / "note-change.json",
        {"observed_intervention": intervention, "before": old_note, "after": note},
    )
    (folder / "personal-note.md").write_text(note + "\n")
    return note
