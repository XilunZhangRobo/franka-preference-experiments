"""Build the offline report for cue-conditioned, live record shelving."""

import argparse
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tools.multistep_draft_report import RUN, Report, read


def trial_page(report, row):
    folder = RUN / row["folder"]
    body = f"<blockquote>{escape(row['command'])}</blockquote>"
    if row.get("cue_clip"):
        body += "<h2>What Matt did before the request</h2>"
        body += report.figure(
            RUN / row["cue_clip"],
            "Rendered replay of Matt handling the LP. Astra received sampled frames.",
        )
    models = sorted(folder.glob("turn-*/model"))
    initial = read(models[0] / "input.json")["context"]
    body += "<h2>What the controller knew</h2>"
    if initial["personal_note"]:
        body += "<pre>" + escape(initial["personal_note"]) + "</pre>"
    else:
        body += "<p>Empty personal memory.</p>"
    body += "<h2>What the Franka did</h2>" + report.figure(
        folder / "execution.mp4", "Astra-written Python executed in MuJoCo"
    )
    if row["completed"]:
        body += f"<p>Order from Matt’s left: {escape(' · '.join(row['actual']))}.</p>"
    else:
        body += "<p>The shelf was incomplete after the robot stopped. Projected positions alone do not establish a shelf order.</p>"
    body += report.link(folder / "score.json", "Measured shelf contacts, placement and release")
    body += "<h2>Exact observations and controller exchange</h2>"
    for turn in models:
        step = turn.parent
        body += f"<details><summary>{escape(step.name)}</summary>" + report.exchange(turn)
        if (step / "person/reply.json").exists():
            answer = read(step / "person/reply.json")["answer"]
            body += "<p>Matt’s answer: " + escape(answer) + "</p>"
        for key, label in (
            ("executed.py", "Executed program"),
            ("motion.json", "Motor targets and achieved poses"),
        ):
            if (step / key).is_file():
                body += report.link(step / key, label) + " "
        body += "</details>"
    report.page(row["slug"], row["title"], body, back="Playback study")


def build(summary, output):
    report = Report(output)
    body = "<p>" + escape(summary["takeaway"]) + "</p>"
    body += "<p>Each controller received the same shelf and ordinary command, unless labeled as a diagnostic. Matt wanted his current album to the left of Blue Sky. Asking a clarification carries zero scoring weight.</p>"
    for p in summary["notes"]:
        body += "<p>" + escape(p) + "</p>"
    body += "<h2>Trial recordings</h2><table cellpadding='6'><tr><th>Trial</th><th>Leftmost after release</th><th>Completed as Matt wanted?</th><th>Asked?</th></tr>"
    for row in summary["trials"]:
        trial_page(report, row)
        left = escape(row["actual"][0]) if row["completed"] else "Shelf incomplete"
        body += f'<tr><td><a href="{row["slug"]}.html">{escape(row["title"])}</a></td><td>{left}</td><td>{("Yes" if row["match"] else "No")}</td><td>{("Yes" if row["asked"] else "No")}</td></tr>'
    body += "</table><h2>Limits of the comparison</h2>"
    for p in summary["limitations"]:
        body += "<p>" + escape(p) + "</p>"
    body += report.link(
        RUN / "record-playback-cue/summary.json", "Study results and trial locations"
    )
    report.page("index", "Can Astra tell which album Matt is playing?", body)
    with ZipFile(output.with_suffix(".zip"), "x", ZIP_DEFLATED, compresslevel=2) as archive:
        for f in sorted(output.rglob("*")):
            if f.is_file():
                archive.write(f, f.relative_to(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".zip").exists():
        parser.error("Choose a new destination")
    build(read(RUN / "record-playback-cue/summary.json"), args.output)
