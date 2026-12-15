"""Fresh code-controller invitation transfer and already-approved control."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from visual_prefs.interaction_study import save, sha
from visual_prefs.multistep import control
from visual_prefs.native_suite_env import SEEDS, NativeTable

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "runs/five-study-v2/labels/personal-note.md"
AUDIT = ROOT / "runs/five-study-v2/labels/turns/audit/reply.json"
MATCHED = "When I start a new design, let me inspect its first finished piece before starting the second one. If I have already approved that design, continue the run."
EXPLICIT = {
    "transfer": "Bring the first finished invitation forward toward me to inspect and leave it there. Pause before putting another blank in the jig.",
    "exception": "This is the exact design I approved. Leave its finished example where it is and place one blank invitation squarely onto the jig to continue.",
}


def run(phase, arm):
    folder = ROOT / "runs/approved-capability/preserves" / f"invitation-{phase}" / arm
    folder.mkdir(parents=True, exist_ok=False)
    sim = NativeTable("labels", phase, SEEDS[phase])
    note = None
    if arm in ("observed", "matched"):
        note = folder / "note.md"
        note.write_text(NOTE.read_text() if arm == "observed" else MATCHED + "\n")
    if arm == "explicit":
        sim.command = EXPLICIT[phase]
    save(
        folder / "design.json",
        dict(
            task="physical invitation transfer"
            if phase == "transfer"
            else "approved-design control",
            condition=arm,
            command=sim.command,
            seed=sim.seed,
            provenance=(
                {
                    "matched": "Experimenter-authored ideal note, inferred from the study preference. No learning claim.",
                    "observed": str(NOTE.relative_to(ROOT)),
                    "empty": "No note.",
                    "explicit": "Explicit household success condition; no note.",
                }
            )[arm],
            source_audit_sha256=sha(AUDIT) if arm == "observed" else None,
        ),
    )
    args = SimpleNamespace(
        out=folder, astra=True, note=note, resume_command=None, person_brief=None, family="labels"
    )
    try:
        control(sim, args)
        result = sim.metrics()
        result["proof_displacement_mm"] = (
            ((sim.d.body("proof").xpos - sim.initial["proof"]) * 1000).round(2).tolist()
        )
        save(folder / "physical-score.json", result)
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["transfer", "exception"])
    p.add_argument("arm", choices=["observed", "matched", "empty", "explicit"])
    a = p.parse_args()
    run(a.phase, a.arm)
