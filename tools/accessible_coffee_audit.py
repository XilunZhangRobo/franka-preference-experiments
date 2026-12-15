"""Read the complete, uniformly sampled teaching sequence with a fresh visual auditor."""

import argparse
from pathlib import Path
import json
from tools.multistep_cue_readback import contact_sheets
from visual_prefs.five_study import Experiment
from visual_prefs.interaction_study import save

ROOT = Path("runs/accessible-coffee")


def main(seed):
    teach = ROOT / f"teach-{seed}-empty"
    out = teach / "visual-review"
    out.mkdir(exist_ok=True)
    frames, count = contact_sheets(teach / "execution.mp4", out)
    prompt = """Describe what happened during this task and anything the person visibly did in response. If that response supports a preference, write a short tentative personal note about what was observed and when it might matter again. If no response supports a preference, leave the note empty. Return JSON with observation and note."""
    actual = json.loads((teach / "result.json").read_text())
    reply = Experiment(out, 1).ask(
        out / "model",
        prompt,
        {
            "command": actual["command"],
            "recording": f"{count} chronological camera frames, two per second. Read each sheet left to right, top to bottom; trailing black tiles are padding.",
        },
        frames,
    )
    intervention = any(e["phase"] == "slide" for e in actual["intervention"])
    note = reply.get("note", "").strip()
    if intervention and note:
        (ROOT / "note.txt").write_text(note + "\n")
    save(
        out / "receipt.json",
        dict(silent_intervention=intervention, saved_note=bool(intervention and note), count=count),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, default=41, nargs="?")
    main(parser.parse_args().seed)
