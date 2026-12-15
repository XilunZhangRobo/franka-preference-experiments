"""Build and verify a portable five-family report from completed runner artifacts."""

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import imageio_ffmpeg

FAMILIES = {
    "photo": "Photographs",
    "books": "Books and records",
    "swatches": "Swatches",
    "labels": "Labels",
    "game": "Game",
}
ARMS = ("cold", "matched", "opposite", "visual-only", "no-feedback")
GUIDE = (
    "Start with a family’s teaching clip. The model selected an executable robot movement "
    "from a menu and could ask one open question first. The simulated Matt selected a "
    "physical response. Open the audit to inspect exactly which camera samples reached "
    "the auditor, its initial note and any clarification. Transfer trials test a new task. "
    "Exception trials test when to leave a private preference aside. Each arm uses a fresh "
    "model session with the same task, camera image and action menu for a given layout."
)
PHASES = ("transfer", "exception")
STYLE = """
:root{font-family:system-ui,sans-serif;color:#1c2b31;background:#f6f5ef}
body{max-width:65rem;margin:auto;padding:1.5rem} main,article{background:white;padding:1.3rem;
margin:1rem 0;border:1px solid #d3d9d4;border-radius:.45rem} h1,h2,h3{line-height:1.2}
a{color:#165b72} nav{display:flex;gap:1rem;flex-wrap:wrap} td,th{padding:.45rem;
text-align:left;border-bottom:1px solid #ddd} table{border-collapse:collapse}
video,img{max-width:100%;width:38rem;display:block;margin:.8rem 0}
blockquote{margin-left:0;border-left:3px solid #879d8c;padding-left:1em}
pre{white-space:pre-wrap;overflow-wrap:anywhere} .scroll{overflow-x:auto}
"""


def esc(value):
    return html.escape(str(value), quote=True)


def link(from_page, target, label, anchor=""):
    url = quote(os.path.relpath(target, from_page.parent)) + anchor
    return f'<a href="{esc(url)}">{esc(label)}</a>'


def save_page(path, title, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>{esc(title)}</title>'
        f"<style>{STYLE}</style><body><h1>{esc(title)}</h1>{body}</body></html>"
    )


def block(label, text):
    if text is None or text == "":
        return ""
    if isinstance(text, (dict, list)):
        text = json.dumps(text, ensure_ascii=False, indent=2)
    return f"<p><strong>{esc(label)}</strong></p><pre>{esc(text)}</pre>"


def discussion_html(markdown):
    """Render the authored discussion’s headings, paragraphs, emphasis and bullet lists offline."""
    lines = markdown.splitlines()
    output = []
    paragraph = []
    bullets = []

    def inline(text):
        safe = esc(text)
        return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)

    def flush():
        if paragraph:
            output.append("<p>" + inline(" ".join(paragraph)) + "</p>")
            paragraph.clear()
        if bullets:
            output.append(
                "<ul>" + "".join("<li>" + inline(item) + "</li>" for item in bullets) + "</ul>"
            )
            bullets.clear()

    for line in lines:
        line = line.strip()
        heading = re.match(r"^(#{1,6}) (.+)$", line)
        if not line:
            flush()
        elif heading:
            flush()
            level = min(len(heading[1]) + 1, 6)
            output.append(f"<h{level}>{inline(heading[2])}</h{level}>")
        elif line.startswith(("- ", "* ")):
            if paragraph:
                flush()
            bullets.append(line[2:])
        else:
            if bullets:
                flush()
            paragraph.append(line)
    flush()
    return "".join(output)


def fraction(rows, field="passed"):
    subset = [row for row in rows if isinstance(row.get(field), bool)]
    return f"{sum(row[field] for row in subset)}/{len(subset)}"


def metrics(data):
    table = []
    for phase in PHASES:
        rows = [p for p in data["probes"] if p["phase"] == phase]
        lookup = {}
        for row in rows:
            key = (row["seed"], row["arm"])
            if key in lookup:
                raise ValueError(f"Duplicate probe in {data['family']}: {key}")
            lookup[key] = row
        for arm in ARMS:
            arm_rows = [p for p in rows if p["arm"] == arm]
            if not arm_rows:
                continue
            pairs = [
                (lookup[(r["seed"], "cold")]["passed"], r["passed"])
                for r in arm_rows
                if isinstance(r.get("passed"), bool)
                and isinstance(lookup.get((r["seed"], "cold"), {}).get("passed"), bool)
            ]
            gains = sum(not a and b for a, b in pairs)
            losses = sum(a and not b for a, b in pairs)
            table.append(
                (
                    phase,
                    arm,
                    len(arm_rows),
                    fraction(arm_rows, "first_pass"),
                    fraction(arm_rows),
                    f"{sum(bool((r.get('first') or {}).get('question', '').strip()) for r in arm_rows)}/{len(arm_rows)}",
                    fraction(arm_rows, "scope_pass"),
                    f"{gains}/{len(pairs)}" if arm != "cold" else "—",
                    f"{losses}/{len(pairs)}" if arm != "cold" else "—",
                )
            )
    return table


COLUMNS = (
    "Phase",
    "Arm",
    "Recorded",
    "First passed/scored",
    "Final passed/scored",
    "Asked/recorded",
    "Scope passed/scored",
    "Gains/paired",
    "Losses/paired",
)


def table_html(rows):
    heads = "".join(f'<th scope="col">{esc(s)}</th>' for s in COLUMNS)
    cells = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{heads}</tr></thead><tbody>{cells}</tbody></table></div>'


def combine(tables):
    result = []
    by_key = {}
    for table in tables:
        for row in table:
            by_key.setdefault(row[:2], []).append(row)
    for key in ((phase, arm) for phase in PHASES for arm in ARMS):
        rows = by_key.get(key)
        if not rows:
            continue
        row = rows[0]
        counts = []
        for i in range(3, len(COLUMNS)):
            if row[i] == "—":
                counts.append("—")
                continue
            nums = [tuple(map(int, r[i].split("/"))) for r in rows]
            counts.append(f"{sum(n for n, d in nums)}/{sum(d for n, d in nums)}")
        result.append((*row[:2], sum(r[2] for r in rows), *counts))
    return result


class Packet:
    def __init__(self, source, site):
        self.source = source
        self.site = site
        self.files = {}
        self.oracle_rows = {}

    def evidence(self, path):
        source = (self.source / path).resolve()
        relative = source.relative_to(self.source)
        if source not in self.files:
            dest = self.site / "evidence" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            self.files[source] = dest
        return self.files[source]

    def media(self, page, path):
        if not path:
            return ""
        src = quote(os.path.relpath(self.evidence(path), page.parent))
        if str(path).lower().endswith(".mp4"):
            return f'<video controls preload="metadata" src="{esc(src)}"></video>'
        return f'<img loading="lazy" alt="Agent camera observation" src="{esc(src)}">'

    def turn(self, page, relative, title):
        """Expose only the whitelisted display records for the given model role."""
        root = (self.source / relative).resolve()
        root.relative_to(self.source)
        if not root.is_dir():
            return ""
        dest = self.site / "turns" / root.relative_to(self.source) / "index.html"
        contents = [link(dest, page, "Back to study evidence")]
        session = root / "session"
        folders = {
            path.parent
            for pattern in ("request.json", "prompt.txt", "image-*.jpg")
            for path in session.rglob(pattern)
        }
        for folder in sorted(folders):
            request = folder / "request.json"
            if request.is_file():
                contents.append(link(dest, self.evidence(request), "Model request JSON"))
                contents.append(block("Serialized request", request.read_text()))
            prompt = folder / "prompt.txt"
            if prompt.is_file():
                contents.append(link(dest, self.evidence(prompt), "Exact prompt"))
                contents.append(block("Prompt as delivered", prompt.read_text()))
            images = sorted(
                folder.glob("image-*.jpg"),
                key=lambda path: [
                    int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.name)
                ],
            )
            for number, image in enumerate(images, 1):
                contents.append(
                    f"<figure><figcaption>Input image {number}</figcaption>"
                    + self.media(dest, image)
                    + "</figure>"
                )
        reply = root / "reply.json"
        if reply.is_file():
            contents.append(link(dest, self.evidence(reply), "Model reply JSON"))
            contents.append(block("Recorded reply", reply.read_text()))
        save_page(dest, title, "".join(contents))
        return "<p>" + link(page, dest, title) + "</p>"

    def load_oracle(self):
        combined = self.source / "oracle/results.json"
        if combined.is_file():
            for row in json.loads(combined.read_text())["probes"]:
                self.oracle_rows.setdefault(row["family"], []).append(row)
        else:
            for family in FAMILIES:
                path = self.source / "oracle" / family / "results.json"
                if path.is_file():
                    self.oracle_rows[family] = json.loads(path.read_text())["probes"]

    def oracle(self, primary):
        family = primary["family"]
        rows = self.oracle_rows[family]
        page = self.site / "oracle" / family / "index.html"
        folder = Path("oracle")
        plan = json.loads((self.source / folder / "plan.json").read_text())
        body = [
            link(page, self.site / family / "index.html", FAMILIES[family]),
            "<p>The model received an explicit personal preference for this diagnostic. The matched comparison uses the note learned during the primary teaching episode on the same layout.</p>",
            link(
                page, self.evidence(folder / "plan.json"), "Explicit notes and diagnostic protocol"
            ),
            block("Supplied personal preference", plan["notes"][family]),
        ]
        results = (
            folder / "results.json"
            if (self.source / folder / "results.json").exists()
            else folder / family / "results.json"
        )
        body.append(link(page, self.evidence(results), "Diagnostic results"))
        matched = {(r["phase"], r["seed"]): r for r in primary["probes"] if r["arm"] == "matched"}
        for phase in PHASES:
            selected = [r for r in rows if r["phase"] == phase]
            paired = [
                matched[(phase, r["seed"])] for r in selected if (phase, r["seed"]) in matched
            ]
            body.append(f'<h2 id="{phase}">{phase.title()}</h2>')
            for label, group in (
                ("Explicit preference", selected),
                ("Learned matched note", paired),
            ):
                body.append(
                    f"<p><strong>{label}</strong> · first passes {fraction(group, 'first_pass')}, final passes {fraction(group)}</p>"
                )
            for i, row in enumerate(selected):
                body.append(self.trial(page, row, phase, i, family))
                baseline = matched.get((phase, row["seed"]))
                if baseline:
                    index = primary["probes"].index(baseline) + 1
                    body.append(
                        link(
                            page,
                            self.site / family / f"{phase}-{index}.html",
                            f"Matched-note comparison · seed {row['seed']}",
                        )
                    )
        save_page(page, FAMILIES[family] + " · explicit-preference diagnostic", "".join(body))

    def game_wording(self):
        folder = Path("game-wording-check")
        page = self.site / folder / "index.html"
        plan = json.loads((self.source / folder / "plan.json").read_text())
        data = json.loads((self.source / folder / "results.json").read_text())
        rows = data["probes"]
        body = [
            link(page, self.site / "game/index.html", "Game"),
            "<p>The original command named a side table, while the executable movements used the shared shelf. This post hoc check removes that destination from the command and keeps the two transfer images and movement menus. Both learned notes come from the occupied-shelf follow-up.</p>",
            block("Original instruction", plan["original_command"]),
            block("Revised instruction", plan["command"]),
            link(
                page,
                self.evidence(folder / "plan.json"),
                "Frozen wording protocol, hashes and notes",
            ),
            " · ",
            link(page, self.evidence(folder / "results.json"), "All eight decisions"),
            table_html(metrics({"family": "game", "probes": rows})),
            '<h2 id="transfer">Transfer trials</h2>',
        ]
        for i, row in enumerate(rows):
            body.append(self.trial(page, row, "transfer", i, "game"))
        save_page(page, "Game · wording sensitivity check", "".join(body))

    def finish(self):
        folder = Path("finish-transfer")
        page = self.site / folder / "index.html"
        plan = json.loads((self.source / folder / "plan.json").read_text())
        records = json.loads((self.source / folder / "results.json").read_text())["records"]
        body = [
            link(page, self.site / "swatches/index.html", "Swatches"),
            "<p>The model applied the primary swatch note to a different material and mechanism. It could file the identification cards in an opaque pocket or place each card beside its glazed tile.</p>",
            link(page, self.evidence(folder / "plan.json"), "Finish-transfer protocol"),
            " · ",
            link(page, self.evidence(folder / "notes.json"), "Notes for each arm"),
            " · ",
            link(page, self.evidence(folder / "results.json"), "Decision records"),
        ]
        trials = []
        for row in records:
            trials.append(
                {
                    **row,
                    "initial": folder / row["initial"],
                    "clip": folder / row["clip"],
                    "turns": folder / row["turns"],
                    "options": plan["menus"],
                    "first": {**row["first"], "key": row["first_key"], "question": row["question"]},
                    "passed": row["resolved_pass"],
                    "scope_pass": row["direct_scope_pass"] if row["phase"] == "exception" else None,
                }
            )
        body.append(table_html(metrics({"family": "finish-transfer", "probes": trials})))
        for phase in PHASES:
            body.append(f'<h2 id="{phase}">{phase.title()}</h2>')
            for i, row in enumerate(trials):
                if row["phase"] == phase:
                    body.append(
                        self.trial(
                            page,
                            row,
                            phase,
                            i,
                            "swatches",
                            turn_roles=(
                                ("first", "First decision input and reply"),
                                ("answer", "Matt’s answer"),
                                ("resolved", "Decision after clarification"),
                            ),
                        )
                    )
        save_page(page, "Swatches · harder finish transfer", "".join(body))

    def routes(self):
        folder = Path("free-route")
        page = self.site / folder / "index.html"
        data = json.loads((self.source / folder / "results.json").read_text())
        body = [
            link(page, self.site / "photo/index.html", "Photographs"),
            "<p>The robot specified its own path using tabletop image coordinates. The controller lifted the object and joined successive points with straight movements. Clearance measures the closest projected gap between the carried footprint and the original print.</p>",
            link(page, self.evidence(folder / "plan.json"), "Coordinate task and scoring plan"),
            block("Stopping condition", data.get("stop")),
        ]
        for group in ("teaching", "probes"):
            body.append(f"<h2>{group.title()}</h2>")
            for row in data[group]:
                phase, seed, arm = row["phase"], row["seed"], row["arm"]
                layout = folder / f"{phase}-{seed}"
                arm_dir = layout / arm
                body.append(
                    f"<article><h3>{esc(phase.title())} · seed {esc(seed)} · {esc(arm)}</h3>"
                )
                packet_path = layout / "initial/view/packet.json"
                initial = json.loads((self.source / packet_path).read_text())
                body.append(self.media(page, packet_path.parent / initial["frames"][0]["file"]))
                body.append(self.turn(page, arm_dir / "turn", "Coordinate request and exact reply"))
                body.append(
                    block(
                        "Requested coordinates",
                        json.loads((self.source / arm_dir / "turn/reply.json").read_text()),
                    )
                )
                body.append(block("Executable", row["task_valid"]))
                if row["task_valid"]:
                    body.extend(
                        [
                            block("Projected clearance (mm)", round(row["clearance_m"] * 1000, 2)),
                            block("Crossed the original print", row["crossing"]),
                            block("Preference pass", row["preference_pass"]),
                            self.media(page, arm_dir / "executed/view/view.mp4"),
                        ]
                    )
                else:
                    body.append(block("Task failure", row.get("task_failure")))
                body.append("</article>")
            if group == "teaching" and "training_seed" in data:
                lesson = folder / f"teach-{data['training_seed']}"
                body.extend(
                    [
                        "<h2>Observed response and note</h2>",
                        self.turn(page, lesson / "person", "Simulated Matt’s response"),
                        self.media(page, folder / data["observed"] / "view.mp4"),
                        self.turn(page, lesson / "audit", "Auditor’s input frames and reply"),
                        block("Matched note", data["note"]),
                        link(page, self.evidence(folder / "matched-note.md"), "Written note"),
                    ]
                )
        body.append(
            link(
                page, self.evidence(folder / "results.json"), "Coordinate results and measurements"
            )
        )
        save_page(page, "Photographs · free-route diagnostic", "".join(body))

    def family(self, data, *, supplement=False):
        key = data["family"]
        folder = Path("supplement") / key if supplement else Path(key)
        page = self.site / folder / "index.html"
        teaching_only = data["training_source"] == "no observed miss"
        anchors = ("teaching",) if teaching_only else ("teaching", "audit", *PHASES)
        title = FAMILIES[key] + (" · cost follow-up" if supplement else "")
        sections = [
            link(page, self.site / "index.html", "All experiments"),
            "<nav>"
            + " ".join(link(page, page, name.title(), "#" + name) for name in anchors)
            + "</nav>",
            f"<p>{GUIDE}</p>",
            table_html(metrics(data)) if data["probes"] else "",
            '<h2 id="teaching">Teaching</h2>',
            block("Source of teaching cue", data["training_source"]),
            block("Teaching seed", data.get("source_seed")),
            block("Teaching action", data.get("source_choice")),
            block("Simulated person’s response", data.get("cue")),
            self.media(page, data.get("teaching_clip")),
            self.turn(
                page,
                f"{folder}/turns/physical-response",
                "Simulated person’s response options and decision",
            ),
        ]
        if not supplement:
            check = Path("label-reference-check")
            if key == "labels" and (self.source / check / "results.json").is_file():
                sections.insert(
                    1,
                    "<p>"
                    + link(
                        page,
                        self.evidence(check / "results.json"),
                        "Explicitly identified approved design (post hoc)",
                    )
                    + " · "
                    + link(page, self.evidence(check / "plan.json"), "Diagnostic plan")
                    + "</p>",
                )
            diagnostics = []
            if key == "game" and (self.source / "game-wording-check/results.json").is_file():
                diagnostics.append(
                    (
                        "Wording sensitivity · consistent destination",
                        "game-wording-check/index.html",
                    )
                )

            if key == "swatches" and (self.source / "finish-transfer/results.json").is_file():
                diagnostics.append(
                    (
                        "Harder finish transfer · glazed tiles and identification cards",
                        "finish-transfer/index.html",
                    )
                )
            if key == "photo" and (self.source / "free-route/results.json").is_file():
                diagnostics.append(("Free-route diagnostic", "free-route/index.html"))
            if key in self.oracle_rows:
                diagnostics.append(("Explicit-preference diagnostic", f"oracle/{key}/index.html"))
            for label, target in diagnostics:
                sections.insert(1, "<p>" + link(page, self.site / target, label) + "</p>")
        for i, row in enumerate(data["teaching"]):
            sections.append(self.trial(page, row, "teaching", i, key))
        if supplement:
            sections.insert(1, link(page, self.site / key / "index.html", "Primary family study"))
            sections.insert(
                2, link(page, self.evidence("supplement/plan.json"), "Cost follow-up plan")
            )
            sections.insert(
                3, block("Cold teaching first passes", fraction(data["teaching"], "first_pass"))
            )
            sections.insert(4, block("Cold teaching final passes", fraction(data["teaching"])))
        elif (
            key in ("photo", "game")
            and (self.source / "supplement" / key / "results.json").is_file()
        ):
            sections.insert(
                1,
                "<p>"
                + link(
                    page,
                    self.site / "supplement" / key / "index.html",
                    "Separate cost follow-up · trials and outcomes",
                )
                + "</p>",
            )
        if teaching_only:
            sections.append(
                "<p>All cold teaching attempts resolved correctly. The follow-up stopped before an audit or held-out probe.</p>"
            )
            sections.append(
                link(page, self.evidence(f"{folder}/results.json"), "Structured teaching results")
            )
            save_page(page, title, "".join(sections))
            return
        sections.append('<h2 id="audit">Audit and memory</h2>')
        for label, field in (
            ("Observed feedback", "audit"),
            ("Feedback removed", "no_feedback_audit"),
        ):
            sections.append(f"<article><h3>{label}</h3>")
            turn = "audit" if field == "audit" else "no-feedback"
            if field == "no_feedback_audit":
                sections.append(self.media(page, data.get("uninterrupted_clip")))
            sections.append(
                self.turn(
                    page,
                    f"{folder}/turns/{turn}",
                    f"{label} · ordered camera samples, prompt and reply",
                )
            )
            for name, value in (data.get(field) or {}).items():
                sections.append(block(name.replace("_", " ").capitalize(), value))
            sections.append("</article>")
        segment_path = folder / "feedback-segment.json"
        if (self.source / segment_path).is_file():
            segment = json.loads((self.source / segment_path).read_text())
            sections.extend(
                (
                    '<h3 id="physical-feedback">Physical feedback used for the note</h3>',
                    self.media(page, segment["clip"]),
                    f"<p>Source frames {int(segment['first_frame'])}–{int(segment['last_frame_inclusive'])} "
                    f"at {int(segment['fps'])} fps, from {float(segment['source_start_s']):.3f} s "
                    f"until {float(segment['source_end_exclusive_s']):.3f} s.</p>",
                    link(
                        page,
                        self.evidence(segment_path),
                        "Frame boundaries and source recording details",
                    ),
                )
            )
        visual = data.get("visual_note")
        if visual:
            path = self.evidence(visual)
            sections.extend(
                (
                    link(page, path, "Visual-only draft"),
                    block("Draft before clarification", path.read_text()),
                )
            )
        if data.get("audit_answer"):
            sections.extend(
                (
                    block("Auditor’s question", data["audit"].get("question")),
                    block("Matt’s answer", data["audit_answer"]),
                    self.turn(page, f"{folder}/turns/audit-answer", "Clarification exchange"),
                    self.turn(
                        page, f"{folder}/turns/note-update", "Note revision after clarification"
                    ),
                )
            )
        else:
            sections.append(
                "<p>The auditor did not request clarification. The visual draft supplied the matched note.</p>"
            )
        for name, relative in (
            ("Matched personal note", data.get("note")),
            ("Note from the no-feedback audit", f"{folder}/no-feedback-note.md"),
        ):
            if relative and (self.source / relative).is_file():
                note = self.evidence(relative)
                sections.extend(
                    (link(page, note, name), block(name, note.read_text() or "(empty note)"))
                )
        for phase in PHASES:
            sections.append(f'<h2 id="{phase}">{phase.title()}</h2>')
            for i, row in enumerate(data["probes"]):
                if row["phase"] == phase:
                    sections.append(self.trial(page, row, phase, i, key))
        sections.append(
            link(page, self.evidence(f"{folder}/results.json"), "Structured family results")
        )
        save_page(page, title, "".join(sections))

    def trial(self, family_page, row, phase, index, family, *, turn_roles=None):
        page = family_page.parent / f"{phase}-{index + 1}.html"
        heading = f"{phase.title()} · seed {row['seed']}"
        if row.get("arm"):
            heading += f" · {row['arm']}"
        outcome = {True: "Pass", False: "Miss", None: "Unscored"}[row.get("passed")]
        first = row.get("first") or {}
        body = [
            link(page, family_page, FAMILIES[family], "#" + phase),
            block("Task", row["command"]),
            block(
                "First policy decision",
                "Ask before moving" if first.get("question") else "Execute movement",
            ),
            block(
                "Tentative movement" if first.get("question") else "Selected movement",
                first.get("key"),
            ),
            block("First decision passed", row.get("first_pass")),
            block("Question", first.get("question")),
            block("Reply", row.get("answer")),
            block("Decision rationale", first.get("reason")),
        ]
        if row.get("turns"):
            for turn, label in turn_roles or (
                ("decision", "Decision input and reply"),
                ("person-answer", "Matt’s answer to this question"),
                ("after-answer", "Movement selected after clarification"),
                ("question-read", "Item-priority question score"),
            ):
                body.append(self.turn(page, Path(row["turns"]) / turn, label))
        if not first.get("question"):
            body.append("<p>The model proceeded directly. There was no clarification exchange.</p>")
        for name in ("choice", "expected"):
            choice = row.get(name)
            descriptor = row.get("options", {}).get(choice, "") if isinstance(choice, str) else ""
            body.append(
                block(
                    "Executed choice" if name == "choice" else "Expected choice",
                    f"{choice} · {descriptor}" if descriptor else choice,
                )
            )
        body.extend(
            (
                block("Outcome", outcome),
                block("Scope check", row.get("scope_pass")),
                self.media(page, row.get("clip")),
                self.media(page, row.get("initial")),
            )
        )
        save_page(page, heading, "".join(body))
        return f"<article><h3>{link(family_page, page, heading)}</h3><p>{esc(row['command'])}</p><p>{outcome}</p></article>"


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for field in ("href", "src"):
            if field in attrs:
                self.refs.append(attrs[field])


def verify(archive):
    with tempfile.TemporaryDirectory(prefix="five-verify-") as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(archive) as z:
            z.extractall(root)
        documents = {}
        for page in root.rglob("*.html"):
            parser = References()
            parser.feed(page.read_text())
            documents[page] = parser
        for page, parser in documents.items():
            for ref in parser.refs:
                url = urlsplit(ref)
                target = (page.parent / unquote(url.path)).resolve() if url.path else page
                if url.scheme or not target.is_relative_to(root) or not target.is_file():
                    raise ValueError(f"Broken offline reference in {page.name}: {ref}")
                if url.fragment and url.fragment not in documents[target].ids:
                    raise ValueError(f"Missing anchor in {page.name}: {ref}")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        for video in root.rglob("*.mp4"):
            subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(video),
                    "-map",
                    "0:v:0",
                    "-threads",
                    "1",
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )


def zipped(path, files):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for file, name in files:
            archive.write(
                file,
                name,
                compress_type=zipfile.ZIP_STORED
                if file.suffix.lower() in {".mp4", ".jpg", ".png", ".zip"}
                else zipfile.ZIP_DEFLATED,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--interpretation", type=Path, help="Optional authored Markdown discussion")
    args = parser.parse_args()
    src = args.root.resolve()
    dest = (args.output or src).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    site = dest / "report"
    if site.exists():
        parser.error(f"{site} exists; choose a fresh --output directory")
    datasets = [json.loads((src / family / "results.json").read_text()) for family in FAMILIES]
    if [d["family"] for d in datasets] != list(FAMILIES):
        raise ValueError("Family identifiers disagree with results paths")
    tables = [metrics(d) for d in datasets]
    with tempfile.TemporaryDirectory(prefix="five-build-", dir=dest) as tmp:
        work = Path(tmp)
        staged = work / "report"
        staged.mkdir()
        packet = Packet(src, staged)
        packet.load_oracle()
        plan = staged / "plan" / args.plan.name
        plan.parent.mkdir()
        shutil.copyfile(args.plan, plan)
        page = staged / "index.html"
        aggregate = combine(tables)
        explain = (
            "A gain is a cold miss followed by a pass with the indicated note on the "
            "same family, phase and seed. A loss is the reverse. Each fraction counts "
            "only trials with a recorded Boolean outcome for that measure."
        )
        index = [
            link(page, plan, "Study plan"),
            " · ",
            link(page, staged / "summary.md", "Markdown summary"),
            f"<h2>Reading the study</h2><p>{GUIDE}</p>",
        ]
        for name, label in (
            ("outcomes.csv", "Trial outcomes (CSV)"),
            ("paired-outcomes.json", "Paired outcomes (JSON)"),
        ):
            if (src / name).is_file():
                index.append("<p>" + link(page, packet.evidence(name), label) + "</p>")
        md = ["# Five preference experiments", "", GUIDE, "", explain, ""]
        for name in ("REPRODUCE.md", "reproduction.md", "README.md"):
            if (src / name).is_file():
                index.append(
                    "<p>" + link(page, packet.evidence(name), "Runner reproduction guide") + "</p>"
                )
                break
        interpretation = args.interpretation or src / "interpretation.md"
        if args.interpretation or interpretation.is_file():
            target = staged / "interpretation.md"
            shutil.copyfile(interpretation, target)
            discussion = target.read_text()
            index.extend(
                (
                    "<h2>Interpretation</h2>",
                    link(page, target, "Discussion in Markdown"),
                    discussion_html(discussion),
                )
            )
            md.extend(["## Interpretation", "", discussion, ""])
        index.append("<h2>Experiments</h2><ul>")

        def markdown_table(rows):
            return [
                "| " + " | ".join(map(str, r)) + " |"
                for r in [COLUMNS, ["---"] * len(COLUMNS), *rows]
            ]

        for data, rows in zip(datasets, tables, strict=True):
            packet.family(data)
            key = data["family"]
            count = fraction(data["teaching"])
            cue = data["training_source"]
            asked = sum(
                bool(r.get("first", {}).get("question", "").strip()) for r in data["teaching"]
            )
            summary = (
                f"Cold teaching first decisions passed {fraction(data['teaching'], 'first_pass')}. "
                f"Final actions passed {count}. Asked {asked}/{len(data['teaching'])}. "
                f"Teaching cue from {cue}, seed {data.get('source_seed')}."
            )
            index.append(
                f"<li>{link(page, staged / key / 'index.html', FAMILIES[key])} — {esc(summary)}</li>"
            )
            md.extend([f"## {FAMILIES[key]}", "", summary, "", *markdown_table(rows), ""])
        index.extend(
            ["</ul><h2>All recorded probes</h2>", f"<p>{explain}</p>", table_html(aggregate)]
        )
        md.extend(["## All recorded probes", "", *markdown_table(aggregate)])
        for key in ("photo", "game"):
            path = src / "supplement" / key / "results.json"
            if not path.is_file():
                continue
            supplemental = json.loads(path.read_text())
            if supplemental["family"] != key:
                raise ValueError(f"Supplement family mismatch: {key}")
            packet.family(supplemental, supplement=True)
            summary = (
                f"Cold teaching first passes {fraction(supplemental['teaching'], 'first_pass')}, "
                f"final passes {fraction(supplemental['teaching'])}. "
                f"Teaching source: {supplemental['training_source']}."
            )
            title = FAMILIES[key] + " · separate cost follow-up"
            index.extend(
                (
                    "<h2>"
                    + link(page, staged / "supplement" / key / "index.html", title)
                    + "</h2>",
                    f"<p>{esc(summary)}</p>",
                )
            )
            md.extend(["", "## " + title, "", summary, ""])
            if supplemental["probes"]:
                md.extend(markdown_table(metrics(supplemental)))
        if (src / "game-wording-check/results.json").is_file():
            packet.game_wording()
            index.extend(
                [
                    "<h2>Game wording sensitivity</h2>",
                    link(
                        page,
                        staged / "game-wording-check/index.html",
                        "Eight fresh decisions with the destination ambiguity removed",
                    ),
                ]
            )
        if (src / "finish-transfer/results.json").is_file():
            packet.finish()
            index.extend(
                [
                    "<h2>Harder swatch transfer</h2>",
                    link(
                        page,
                        staged / "finish-transfer/index.html",
                        "Glazed tile decisions, camera views and executed placements",
                    ),
                ]
            )
        if packet.oracle_rows:
            index.append("<h2>Explicit-preference diagnostic</h2>")
            for primary in datasets:
                key = primary["family"]
                if key in packet.oracle_rows:
                    packet.oracle(primary)
                    index.append(
                        "<p>"
                        + link(
                            page,
                            staged / "oracle" / key / "index.html",
                            FAMILIES[key] + " · explicit versus learned note",
                        )
                        + "</p>"
                    )
        if (src / "free-route/results.json").is_file():
            packet.routes()
            index.extend(
                [
                    "<h2>Free-route diagnostic</h2>",
                    link(
                        page,
                        staged / "free-route/index.html",
                        "Photographs · requested coordinates, executed routes and clearance",
                    ),
                ]
            )
        save_page(page, "Five preference experiments", "".join(index))
        (staged / "summary.md").write_text("\n".join(md) + "\n")
        archive = work / "five-report.zip"
        zipped(
            archive, ((p, p.relative_to(staged)) for p in sorted(staged.rglob("*")) if p.is_file())
        )
        verify(archive)
        raw = work / "five-raw.zip"

        def raw_files():
            for p in sorted(src.rglob("*")):
                rel = p.relative_to(src)
                if (
                    p.is_symlink()
                    or not p.is_file()
                    or p.is_relative_to(work)
                    or (dest != src and p.is_relative_to(dest))
                    or rel.parts[0] == "report"
                    or any(part.startswith(".") for part in rel.parts)
                    or p.name in {"five-report.zip", "five-raw.zip"}
                    or p.suffix == ".log"
                    or any("server" in part.lower() for part in rel.parts)
                ):
                    continue
                if (
                    "turns" in rel.parts
                    or "session" in rel.parts
                    or rel.parts[0] == "free-route"
                    and p.name == "reply.json"
                ):
                    if p.name not in {
                        "request.json",
                        "prompt.txt",
                        "reply.json",
                    } and not re.fullmatch(r"image-[0-9]+\.jpg", p.name):
                        continue
                elif not (
                    p.name
                    in {
                        "plan.json",
                        "provenance.json",
                        "matched-note.md",
                        "feedback-segment.json",
                        "feedback-segment.mp4",
                        "score.json",
                        "results.json",
                        "decisions.json",
                        "packet.json",
                        "view.mp4",
                        "personal-note.md",
                        "visual-only.md",
                        "no-feedback-note.md",
                        "interpretation.md",
                    }
                    or (
                        rel.parts[0] == "oracle"
                        and "rows" in rel.parts
                        and re.fullmatch(r"(transfer|exception)-[0-9]+\.json", p.name)
                    )
                    or rel.as_posix()
                    in {"outcomes.csv", "paired-outcomes.json", "finish-transfer/notes.json"}
                    or (p.name == "measurement.json" and p.parent.name.endswith("-intervene"))
                    or re.fullmatch(r"frame-[0-9]+\.jpg", p.name)
                ):
                    continue
                yield p, rel

        zipped(raw, raw_files())
        for path in (staged, archive, raw):
            path.replace(dest / path.name)
    print(site / "index.html")


if __name__ == "__main__":
    main()
