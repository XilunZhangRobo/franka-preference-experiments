"""Build a local, auditable family summary from completed repeated-study trials."""

import argparse
import hashlib
from pathlib import Path

from tools.repeated_fabric_game import ROOT, summarize
from visual_prefs.interaction_study import load, save


def audit_probe_pairs(root, family, seeds):
    """Compare actual first model input on the same seed, allowing only memory to vary."""
    empty_hash = hashlib.sha256(b"").hexdigest()[:18]
    first_input = "policy/input.json" if family == "game" else "turn-01/policy/input.json"
    measured = []
    for seed in seeds:
        baseline = root / "probes" / empty_hash / str(seed) / first_input
        if not baseline.exists():
            continue
        empty = load(baseline)
        for target in sorted((root / "probes").glob(f"*/{seed}/{first_input}")):
            if target == baseline:
                continue
            learner = load(target)
            note = learner["context"]["personal_note"]
            relative = target.relative_to(root)
            checks = {
                "same_ordered_image_bytes": empty["hashes"] == learner["hashes"],
                "same_controller_instructions": empty["instruction"] == learner["instruction"],
                "same_other_context": (empty["context"] | {"personal_note": note})
                == learner["context"],
                "memory_matches_condition": empty["context"]["personal_note"] == ""
                and hashlib.sha256(note.encode()).hexdigest()[:18] == relative.parts[1],
            }
            measured.append(
                dict(
                    seed=seed,
                    condition=relative.parts[1],
                    checks=checks,
                    matched=all(checks.values()),
                )
            )
    save(root / "probe-pair-audit.json", measured)
    return measured


def report(family):
    root = ROOT / family
    plan = load(root / "plan.json")
    total = summarize(root, plan)
    pairs = audit_probe_pairs(root, family, plan["heldout_seeds"])

    def outcome(rows, note):
        key = hashlib.sha256(note.encode()).hexdigest()[:18]
        observations = {row["seed"]: row for row in rows}
        links = []
        for seed in plan["heldout_seeds"]:
            if seed not in observations:
                links.append(f"{seed} pending")
                continue
            row = observations[seed]
            word = "match" if row["match"] else "miss" if row["completed"] else "incomplete"
            links.append(f"[{seed} {word}](probes/{key}/{seed}/score.json)")
        return ", ".join(links)

    opening_note = (root / "opening-note.md").read_text()
    opening_trial = Path("../../..") / plan["opening_trial"]
    opening_video = f"[Opening attempt]({opening_trial / 'execution.mp4'})"
    if (root / opening_trial / "feedback/execution.mp4").is_file():
        opening_video += (
            f" · [Matt’s visual correction]({opening_trial / 'feedback/execution.mp4'})"
        )

    lines = [
        f"# {'Material comparison' if family == 'fabric' else 'Board-game storage'}",
        "",
        "Both conditions share the same archived first attempt, visible correction, and note. Each later attempt calls a fresh visual Astra controller. In the active condition Astra selects a starting layout and calibrated Franka moves assemble it. The daily condition spawns a predetermined starting layout. Corrective avatar gestures follow the actual physical outcome.",
        "",
        f"{opening_video} · [Opening note](opening-note.md) · [Frozen design](plan.json)",
        "",
        "| Condition | Visit | Setup | Before Matt intervened | Visual feedback | Checks on the frozen note |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| Empty memory | Held-out | Simulator | – | – | {outcome(total['empty_heldout'], '')} |",
        f"| Shared first encounter | 1 | Archived | Miss, task physically complete | Matt corrected the placement | {outcome(total['opening_heldout'], opening_note)} |",
    ]
    for arm in ("active", "daily"):
        visits = {s["visit"]: s for s in total["arms"][arm]}
        for visit in (2, 3):
            f = root / arm / f"visit-{visit}"
            setup = load(f / "setup-score.json") if (f / "setup-score.json").is_file() else {}
            s = visits.get(visit)
            if s:
                before = (
                    "Matched"
                    if s["match"]
                    else "Missed"
                    if s["completed"]
                    else "Manipulation incomplete"
                )
                feedback = (
                    "Physical correction and note review" if s["corrected"] else "No correction"
                )
                if (f / "correction/feedback.json").is_file() and not s["corrected"]:
                    feedback = "Response recorded; no qualifying update"
                rows = outcome(s["heldout"], (f / "note.md").read_text())
                video = next(
                    (
                        p / "review.mp4"
                        for p in (f / "attempt").glob("cycles*")
                        if p.is_dir() and (p / "render.json").is_file()
                    ),
                    f / "attempt/execution.mp4",
                )
                link = f"[{visit}]({video.relative_to(root)})"
                controller = f / "attempt" / ("policy" if family == "game" else "turn-01/policy")
                if (controller / "input.json").is_file():
                    link += f" · [Input]({controller.relative_to(root)}/input.json)"
                if (controller / "reply.json").is_file():
                    link += f" · [Reply]({controller.relative_to(root)}/reply.json)"
                note = f"[Note]({arm}/visit-{visit}/note.md)"
                feedback += f" · {note}"
                if (f / "correction/execution.mp4").is_file():
                    feedback += (
                        f" · [Watch correction]({arm}/visit-{visit}/correction/execution.mp4)"
                    )
            else:
                before, feedback, rows, link = "Pending", "–", "Pending", str(visit)
            setup_note = "Verified" if setup.get("complete") else "Failed" if setup else "Pending"
            if (f / "selector/reply.json").is_file():
                setup_note += f" · [Astra’s choice]({arm}/visit-{visit}/selector/reply.json)"
            lines.append(
                f"| {arm.capitalize()} | {link} | {setup_note} | {before} | {feedback} | {rows} |"
            )
    lines += [
        "",
        "## Evidence and interpretation",
        "",
        "Each held-out checkpoint uses two fixed starting layouts on the same task. The two boat arrangements both have diagonal boats, with different coordinates."
        if family == "game"
        else "Each held-out checkpoint uses two fixed fabric arrays with different material identities at the six pickup positions. Both use the same tray and rails.",
        "",
        "An identical frozen note reuses its original pair of independent held-out executions. A quiet visit adds experience without creating another independent measurement of that note. Check the per-trial policy folder(s) for exact ordered images, input receipts, raw Astra responses, and generated programs. Each primary attempt includes its native recording and measured physical outcome. Reviewer video and simulator feedback are distinct from the files in the learner’s context.",
    ]
    if pairs:
        lines += [
            "",
            f"For {sum(row['matched'] for row in pairs)} of {len(pairs)} available held-out comparisons, the original inputs have identical first camera images, instructions and task context after accounting for the memory field. [Input audit](probe-pair-audit.json)",
        ]
    for pair in pairs:
        seed = pair["seed"]
        empty = Path("probes") / hashlib.sha256(b"").hexdigest()[:18] / str(seed) / "cycles-single"
        remembered = Path("probes") / pair["condition"] / str(seed) / "cycles-single"
        if all((root / p / "render.json").is_file() for p in (empty, remembered)):
            lines += [
                "",
                f"Watch the same layout ({seed}) with [empty memory]({empty}/review.mp4) and [the saved note]({remembered}/review.mp4).",
            ]
    if family == "game":
        if len(total["arms"]["active"]) == len(total["arms"]["daily"]) == 2 and all(
            visit["match"] and not visit["corrected"]
            for visits in total["arms"].values()
            for visit in visits
        ):
            lines += [
                "",
                "The opening note already sufficed. Astra preserved the board layout on all four later training attempts and both held-out probes, so neither condition produced a second correction. On the second held-out layout the empty controller physically completed the task by putting both boats on the pads. The learned-note controller carried the board intact on that same layout. These visits offer no evidence that choosing a layout accelerated learning.",
            ]
        diag = root / "probes/e3b0c44298fc1c149a/7201/diagnostic-local-name/diagnostic.json"
        if diag.is_file():
            lines += [
                "",
                "The empty controller on layout 7201 defined a local function called `move` that conflicted with the simulator interface. Its primary trial finished without executing a carry. In a separate reproduction, renaming only that local function let the unchanged policy pack both boats onto the pads and park the board on the green storage mat. Matt’s original boat positions were lost. The diagnostic is excluded from primary scores. [Diagnostic record](probes/e3b0c44298fc1c149a/7201/diagnostic-local-name/diagnostic.json)",
            ]
    else:
        if len(total["arms"]["active"]) == len(total["arms"]["daily"]) == 2 and all(
            visit["match"] and not visit["corrected"]
            for visits in total["arms"].values()
            for visit in visits
        ):
            lines += [
                "",
                "After one shared visual correction, the opening note yielded all three names hidden on both held-out trays. Empty memory delivered all three swatches on each tray and left the names visible on both. All four new training attempts completed and matched, with no additional corrections in either condition. The active and daily conditions reached the measured criterion at the same first encounter.",
            ]
        lines += [
            "",
            "The opening note inferred a preference for a side-by-side display within easy reach. The comparison rail hides a card's printed identifier when Astra slides the card far enough toward Matt. A successful placement therefore does not by itself establish that Astra inferred an intent to compare without seeing names.",
            "",
            "A follow-up could keep the cards at the same distance and move the printed tag to another edge. A person who cares about reach and a person who cares about seeing the name would then have visibly different reasons to intervene. This fixture change was outside the frozen trial.",
        ]
        staged = root / "active/visit-2/setup/cycles-single/render.json"
        if staged.exists():
            lines += [
                "",
                "[Watch Astra’s chosen starting arrangement being physically prepared (6×)](active/visit-2/setup/cycles-single/review.mp4)",
            ]
        if (root / "active-resume.json").exists():
            lines += [
                "",
                "The active worker resumed from the settled physical endpoint of visit two after a host interruption. The recorded poses and simulation time were restored, and resting velocities were set to zero before the next physical setup. [Resume record](active-resume.json)",
            ]
    (root / "results.md").write_text("\n".join(lines) + "\n")
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("game", "fabric"))
    report(p.parse_args().family)
