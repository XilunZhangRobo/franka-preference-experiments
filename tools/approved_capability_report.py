"""Package the approved simulator development trials with their exact motor transcripts."""

import argparse
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tools.multistep_draft_report import RUN, Report, read

BASE = RUN / "approved-capability"
FINDINGS = {
    "coffee": (
        "Coffee and the painting",
        "During an Astra-controlled cup delivery the simulated person slid the photo aside. "
        "The visual reviewer suggested giving drinks clearance around the photo. A fresh controller given only that note "
        "delivered the watering can upright 1.43 mm from the mat center and avoided the watercolor; the paired empty-note controller delivered it 0.58 mm from center and crossed it. "
        "Both dry-cloth controllers crossed the painting, released the cloth on the mat and left the artwork undisturbed. "
        "The complete three-cup service still failed with an explicit goal. Two cups finished upright on distinct coasters; the third fell off the table. "
        "The experiment supports a change of route on this layout. The footage does not identify sentimental value or prove that the rule extends to all keepsakes.",
    ),
    "shelf": (
        "Books and records",
        "Astra shelved both records in the requested order when told which album Matt wanted first. "
        "Under the ordinary command, the empty-note and book-note controllers both put Night Train first. Matt wanted Daybreak. "
        "The same order happened to match the catalogue participant. Promoting the current-book rule in the note also left Night Train first. "
        "The missing fact was which album Matt was playing. In the larger scene the initial diagonal approach toppled the books. "
        "With vertical approach guidance Astra shelved the three bookmarked books and ran out of turns before shelving the remaining four.",
    ),
    "preserves": (
        "Preserves and invitations",
        "The ordinary controller left all six jars labeled but presented neither design. With explicit instructions, "
        "Astra presented the first finished jar of each design and held each steady for 0.90 seconds before continuing. "
        "The earlier visual audit described Matt lifting a jar; the saved note only suggested using the finished jar as a label-placement guide. "
        "On invitations the explicit controller presented the proof. An experimenter-written note about inspection led a different controller to inspect depth and stop before moving. "
        "All four executed arms continued an already-approved design. Both note content and use of the instruction during execution deserve investigation.",
    ),
    "fabrics": (
        "Fabric comparison",
        "The explicit controller could not present both fabric boards with names concealed. The green board stayed at the lower stand. "
        "The rose board reached the upper surface upside down, its supplier ticket briefly exposed. No swatch was visible to Matt at the end. "
        "In isolation Astra covered the green ticket completely. In a separate trial it lifted that board 197 mm but failed to deposit it on the display. "
        "A hand-coded trajectory had already demonstrated the complete maneuver. Current Astra transfer failures here would mix execution with inference.",
    ),
    "game": (
        "Folded game and quilt",
        "Astra recorded all three correct stations and the board orientation. Even with the desired outcome explicit, it failed to clear and restore the game. "
        "Asked to move one pawn, it left it tipped 20.27 mm from the target center. On the quilt it could pack and restore one patch when explicitly instructed. "
        "With ordinary instructions the empty-note controller restored the patch; the game-note controller recorded the right position but failed to retrieve it. "
        "The patch had settled partly into the bin floor. Five unchanged patches also revealed a gap. This pair cannot isolate a memory failure.",
    ),
}

LABELS = {
    "explicit-service": "Serve all three cups · explicit outcome",
    "rust-cup": "Serve one terracotta cup · visual teaching encounter",
    "observed": "Note learned from the cup intervention",
    "after-first": "Archived photo note",
    "after-second": "Revised photo and postcard note",
    "matched": "Supplied note",
    "empty": "Empty memory",
    "learned": "Learned coffee note",
    "explicit": "Explicit physical goal",
    "cold": "Ordinary command · empty memory",
    "spines": "Seven upright books · explicit order",
    "clearance-spines": "Seven books · approach guidance",
    "clearance-single": "One book · approach guidance",
    "single": "One book · unassisted approach",
    "records": "Records · explicit left and right",
    "catalog": "Records · alternate catalogue preference",
    "confirmed-current": "Records · revised book note",
    "station-component": "Move one pawn",
    "quilt-cold": "Quilt · empty memory",
    "quilt-matched": "Quilt · game note",
    "quilt-component": "Quilt · explicit outcome",
    "cover-only": "Cover a single ticket",
    "board-only": "Present a single board",
}


def trial_title(folder, family):
    if folder.name == "resume":
        return trial_title(folder.parent, family) + " · restore"
    name = LABELS.get(folder.name, folder.name)
    if "watercolor" in folder.parts:
        if folder.parent.name == "explicit":
            return "Watering can · explicit clearance goal"
        return "Watering can · " + name
    if "dry-control" in folder.parts:
        return "Dry cloth · " + name
    if folder.parent.name.startswith("invitation-"):
        stage = "new design" if folder.parent.name.endswith("transfer") else "approved design"
        name = {"matched": "experimenter-written note", "observed": "earlier learned jar note"}.get(
            folder.name, name
        )
        return "Invitations · " + stage + " · " + name
    if family == "shelf" and folder.name in {"empty", "matched"}:
        return "Records · " + name
    return name


def add_trial(report, folder, family, slug, title, extra):
    models = sorted(folder.glob("turn-*/model"))
    if (folder / "model/reply.json").is_file():
        models.append(folder / "model")
    if not models:
        raise ValueError(f"Missing model receipts: {folder}")
    initial = read(models[0] / "input.json")["context"]
    body = f"<blockquote>{escape(initial['command'])}</blockquote>"
    if initial.get("personal_note"):
        body += (
            "<h2>Written context supplied to Astra</h2><pre>"
            + escape(initial["personal_note"])
            + "</pre>"
        )
    else:
        body += "<p>Personal memory was empty.</p>"
    body += report.figure(folder / "execution.mp4", "Franka execution in MuJoCo")
    if folder.name == "rust-cup":
        audit = BASE / "coffee/rust-audit"
        body += "<h2>Review of the human intervention</h2>" + report.exchange(audit / "audit")
        body += report.link(audit / "personal-note.md", "Note retained for future tasks")
    body += "<h2>Recorded outcome</h2>"
    for f in (
        *extra,
        *(
            folder / n
            for n in [
                "score.json",
                "physical-score.json",
                "support.json",
                "physical-check.json",
                "game-measurements.json",
                "measures.json",
                "result.json",
                "program-result.json",
            ]
        ),
    ):
        if f.is_file():
            body += "<p>" + report.link(f, f.name) + "</p>"
    if (folder / "episode-record.md").exists():
        body += report.link(folder / "episode-record.md", "Temporary record for resuming this task")
    body += "<h2>Controller transcript</h2>"
    for i, model in enumerate(models, 1):
        body += f"<details><summary>Turn {i} · observations, request and response</summary>"
        body += report.exchange(model)
        for file in ("executed.py", "maneuver.py", "motion.json", "depth.json", "feedback.json"):
            path = model.parent / file
            if path.is_file():
                body += report.link(path, file) + " "
        if (model.parent / "person/reply.json").exists():
            answer = read(model.parent / "person/reply.json")["answer"]
            body += "<p>Participant reply: " + escape(answer) + "</p>"
        body += "</details>"
    report.page(slug, title, body, family, FINDINGS[family][0])


def build(output):
    report = Report(output)
    index = "<p>MuJoCo development trials · November 26, 2026</p><p>Did the executed action match Matt’s preference? Asking carries zero scoring weight. An explicit goal tests motor capability. A learned note is tested on a new task against the same scene with empty memory. A question and its answer are recorded to identify what information Astra used. Immediate success after an answer leaves retention for a later encounter to test.</p>"
    for family, (heading, finding) in FINDINGS.items():
        body = "<p>" + escape(finding) + "</p><ul>"
        trial_root = BASE / family / "trials" if family == "shelf" else BASE / family
        folders = [
            p.parent
            for p in trial_root.rglob("execution.mp4")
            if p.parent.name != "calibration"
        ]
        if family == "coffee":
            folders += [p.parent for p in (BASE / "watercolor").rglob("execution.mp4")]
        if family in ("fabrics", "preserves"):
            folders.append(RUN / "multistep-cold-motor" / family)
        for i, folder in enumerate(sorted(folders), 1):
            slug = f"{family}-{i}"
            is_cold = folder.parent.name == "multistep-cold-motor"
            title = LABELS["cold"] if is_cold else trial_title(folder, family)
            score = BASE / family / (("cold" if is_cold else folder.name) + "-score.json")
            add_trial(report, folder, family, slug, title, (score,))
            body += f'<li><a href="{slug}.html">{escape(title)}</a></li>'
        body += "</ul>"
        if family == "preserves":
            body += "<p>The automatic approval review blocked transfer of the historical jar-note packet to Astra. The new-design transfer with that note has no outcome. The approved-design control did run with that note.</p>"
        if family == "shelf":
            body += "<p>The automatic approval review blocked sending the changed note and participant packet for the revised-note catalogue arm. That arm has no outcome.</p>"
        report.page(family, heading, body)
        index += f'<h2><a href="{family}.html">{heading}</a></h2><p>{escape(finding)}</p>'
    index += "<p>These are exploratory runs on fixed layouts. Notes were supplied directly. The study does not yet establish automatic library retrieval, durable retention after clarification, or transfer to real people.</p>"
    index += (
        "<p>"
        + report.link(
            BASE / "historical-outcomes.json",
            "Earlier study receipts rescored without question criteria",
        )
        + "</p>"
    )
    report.page("index", "What Astra learned from Matt", index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".zip").exists():
        parser.error("Choose a new report path")
    build(args.output)
    with ZipFile(args.output.with_suffix(".zip"), "x", ZIP_DEFLATED, compresslevel=1) as bundle:
        for f in sorted(args.output.rglob("*")):
            if f.is_file():
                bundle.write(f, f.relative_to(args.output))
