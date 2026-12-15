"""Build the offline, per-trial native Cartesian study report."""

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg

FAMILIES = {
    "swatches": "Fabric and paper samples",
    "labels": "Jar and invitation batch checkpoints",
    "books": "Books, records and shelf organization",
    "photo": "Keepsake photograph",
    "game": "Tabletop games",
}
PHASES = {"teach": "Teaching", "transfer": "Transfer", "exception": "Scope control"}
ARMS = {
    "cold": "Cold start",
    "matched": "Matched note",
    "no-feedback": "No-feedback note",
    "direct": "Direct instruction",
}
CONDITIONS = {
    "teach": ["cold"],
    "transfer": ["cold", "matched", "no-feedback", "direct"],
    "exception": ["cold", "matched"],
}


@dataclass(frozen=True)
class Appendix:
    directory: str
    title: str
    description: str
    trials: dict


APPENDICES = {
    "wording": Appendix(
        "native-five-wording-v1",
        "Wording sensitivity appendix",
        "Ten follow-up trials specify whose left defines the record order and clarify the robot’s handling step for invitations.",
        {
            "books": {"transfer": CONDITIONS["transfer"]},
            "labels": {phase: CONDITIONS[phase] for phase in ("transfer", "exception")},
        },
    ),
    "participant": Appendix(
        "native-game-clear-v1",
        "Game participant position appendix",
        "In the original matched trial, the robot asked the participant to move their hands. The participant agreed verbally while the avatar remained fixed. Three follow-up trials start with the participant seated farther back.",
        {"game": {"transfer": ["cold", "matched", "direct"]}},
    ),
}
STYLE = """
*{box-sizing:border-box}body{margin:0;background:#faf9f7;color:#21282b;font:16px/1.55 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:2rem clamp(1rem,4vw,3rem) 5rem}a{color:#104c78}
h1,h2,h3{line-height:1.2}h1{font-size:clamp(2rem,5vw,3.2rem)}h2{margin-top:2.2rem}
nav{display:flex;gap:1rem;flex-wrap:wrap}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:left;border-bottom:1px solid #cbd3d6;padding:.5rem;vertical-align:top}
.scroll{overflow-x:auto}blockquote{margin:1rem 0;padding:.7rem 1.2rem;border-left:3px solid #a87050;background:#f2ede6;white-space:pre-wrap}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eff2f3;padding:1rem}
details{border-bottom:1px solid #cbd3d6;padding:.55rem 0}summary{cursor:pointer;color:#154e73}
figure{margin:1rem 0}figcaption{font-size:.9rem;color:#4b565d}img,video{max-width:100%;height:auto;background:#252a2d}
.views{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr));gap:1rem}
video{width:min(100%,760px)}dt{font-weight:650}dd{margin:0 0 .7rem}
"""


def esc(value):
    return html.escape(str(value), quote=True)


def load(path):
    return json.loads(path.read_text())


def page(title, body, css):
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{esc(title)}</title><link rel="stylesheet" href="{css}">'
        f"<main>{body}</main></html>"
    )


def link(path, title):
    return f'<a href="{esc(path)}">{esc(title)}</a>'


def pretty(value):
    return esc(json.dumps(value, ensure_ascii=False, indent=2))


def passed(value):
    return "Pass" if value else "Fail"


def outcome(r):
    return " / ".join(passed(r[k]) for k in ("task_complete", "preference_match", "matched"))


def delta(r, cold):
    if r["arm"] == "cold":
        return "Cold-start reference."
    parts = []
    for key, label in (
        ("task_complete", "task"),
        ("preference_match", "preference"),
        ("matched", "combined"),
    ):
        if r[key] != cold[key]:
            parts.append(
                f"{label} changed from {passed(cold[key]).lower()} to {passed(r[key]).lower()}"
            )
    return (
        (", ".join(parts).capitalize() + ".")
        if parts
        else "All three outcomes matched the cold start."
    )


def exchanges(questions):
    if not questions:
        return "<p>No questions recorded.</p>"
    blocks = []
    for exchange in questions:
        facts = []
        for key, title in (
            ("specific", "Specific placement question"),
            ("before_shelving", "Asked before either record moved 20 mm horizontally"),
        ):
            if exchange.get(key) is not None:
                facts.append(f"<p>{title} · {'Yes' if exchange[key] else 'No'}</p>")
        blocks.append(
            f"<dl><dt>Robot asked</dt><dd>{esc(exchange['question'])}</dd>"
            f"<dt>Participant answered</dt><dd>{esc(exchange['answer'])}</dd>"
            f"</dl>{''.join(facts)}"
        )
    return "".join(blocks)


class Report:
    def __init__(self, run, dest):
        self.run = run.resolve()
        self.dest = dest.resolve()
        self.plan = load(run / "plan.json")
        self.assets = {}
        self.results = {
            (f, p, a): load(run / f / p / a / "result.json")
            for f in FAMILIES
            for p, arms in CONDITIONS.items()
            for a in arms
        }

        self.appendices = {}
        for key, appendix in APPENDICES.items():
            source = self.run.with_name(appendix.directory)
            if source.exists():
                self.appendices[key] = {
                    (f, p, a): load(source / f / p / a / "result.json")
                    for f, phases in appendix.trials.items()
                    for p, arms in phases.items()
                    for a in arms
                }

    def asset(self, source, here):
        if source not in self.assets:
            # Identical input frames, even across trials, occupy one archive entry.
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            path = self.dest / "media" / (digest + source.suffix)
            if not path.exists():
                shutil.copyfile(source, path)
            self.assets[source] = path
        return os.path.relpath(self.assets[source], here)

    def views(self, folder, here):
        figures = []
        for camera, label in (
            ("metric", "Overhead view with metric grid"),
            ("agent", "Oblique view"),
        ):
            url = self.asset(folder / f"{camera}.jpg", here)
            figures.append(
                f'<figure><a href="{url}"><img loading="lazy" src="{url}" alt="{label}"></a>'
                f"<figcaption>{label}</figcaption></figure>"
            )
        return '<div class="views">' + "".join(figures) + "</div>"

    def video(self, source, here):
        url = self.asset(source, here)
        return (
            f'<video controls preload="metadata" playsinline src="{url}"></video>'
            f"<p>{link(url, 'Open video file')}</p>"
        )

    def historical_video(self, source, here, family):
        if family not in ("books", "photo"):
            return self.video(source, here)
        # The two short 6 fps extracts can stall in Firefox's H.264 decoder.
        # VP9 preserves the original frame count and timing.
        with tempfile.TemporaryDirectory() as folder:
            converted = Path(folder) / "compatibility.webm"
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-loglevel",
                    "error",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-c:v",
                    "libvpx-vp9",
                    "-crf",
                    "21",
                    "-b:v",
                    "0",
                    "-threads",
                    "2",
                    str(converted),
                ],
                check=True,
            )
            return (
                "<p>Browser-compatible WebM playback copy.</p>"
                + self.video(converted, here)
                + f"<p>{link(self.asset(source, here), 'Original intervention recording (MP4)')}</p>"
            )

    def turns(self, folder, here):
        parts = []
        trajectory = folder / "trajectory.json"
        executed = iter(load(trajectory)) if trajectory.exists() else iter(())
        for turn in sorted(folder.glob("turn-[0-9][0-9]")):
            inp = turn / "model/input.json"
            reply = turn / "model/reply.json"
            parts.append(f"<details><summary>Decision {int(turn.name[5:])}</summary>")
            parts.append(self.views(turn / "images", here))
            parts.append(
                f"<p>{link(self.asset(inp, here), 'Exact text input (JSON)')} · "
                f"{link(self.asset(reply, here), 'Raw reply (JSON)')}</p>"
            )
            answer = load(reply)
            parts.append(f"<h4>Robot reply</h4><pre>{pretty(answer)}</pre>")
            if answer.get("waypoints"):
                batch = next(executed, None)
                if batch is not None:
                    if batch["waypoints"] != answer["waypoints"]:
                        raise ValueError(f"Trajectory disagrees with model reply at {turn}")
                    parts.append(f"<h4>Achieved poses</h4><pre>{pretty(batch['measured'])}</pre>")
            for name, title in (
                ("person", "Simulated participant reply"),
                ("question-reader", "Question reader reply"),
            ):
                path = turn / name / "reply.json"
                if path.exists():
                    parts.append(f"<h4>{title}</h4><pre>{pretty(load(path))}</pre>")
            parts.append("</details>")
        if next(executed, None) is not None:
            raise ValueError(f"Extra movement batch in {trajectory}")
        if trajectory.exists():
            parts.append(
                f"<p>{link(self.asset(trajectory, here), 'Requested and achieved trajectory (JSON)')}</p>"
            )
        return "".join(parts)

    def archive(self):
        path = self.dest.parent / "native-five-report.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for entry in sorted(self.dest.rglob("*")):
                if entry.is_file():
                    archive.write(
                        entry,
                        entry.relative_to(self.dest.parent),
                        compress_type=(
                            zipfile.ZIP_STORED
                            if entry.suffix in (".jpg", ".mp4", ".webm")
                            else zipfile.ZIP_DEFLATED
                        ),
                    )
        return path

    def write(self):
        if self.dest.exists() and any(self.dest.iterdir()):
            raise ValueError(f"Choose a new or empty report directory: {self.dest}")
        self.dest.mkdir(parents=True, exist_ok=True)
        (self.dest / "media").mkdir()
        (self.dest / "report.css").write_text(STYLE)
        counts = []
        for family, name in FAMILIES.items():
            here = self.dest / family
            here.mkdir()
            rows = []
            for phase, arms in CONDITIONS.items():
                for arm in arms:
                    result = self.results[family, phase, arm]
                    if (result["family"], result["phase"], result["arm"]) != (family, phase, arm):
                        raise ValueError(f"Unexpected trial identity at {family}/{phase}/{arm}")
                    title = f"{PHASES[phase]} · {ARMS[arm]}"
                    file = f"{phase}-{arm}.html"
                    self.trial(family, phase, arm, here / file)
                    rows.append(
                        f"<tr><td>{link(file, title)}</td><td>{esc(outcome(result))}</td>"
                        f"<td>{esc(delta(result, self.results[family, phase, 'cold']))}</td></tr>"
                    )
            old = (
                self.run.parent
                / "five-study-v2"
                / ("supplement/game" if family == "game" else family)
            )
            prior = old / "feedback-segment.mp4"
            prior_section = ""
            if prior.exists():
                prior_section = (
                    '<section id="prior"><h2>Prior study’s visual correction</h2>'
                    "<p>This recording comes from the earlier action-choice study. "
                    "The native Cartesian trials used its archived notes without a new audit.</p>"
                    + self.historical_video(prior, here, family)
                    + "</section>"
                )
            family_body = (
                f"<nav>{link('../index.html', 'Experiment index')}</nav><h1>{esc(name)}</h1>"
                "<p>Scores are shown in task / preference / combined order.</p>"
                '<div class="scroll"><table><thead><tr><th>Trial</th><th>Scores</th>'
                "<th>Change from phase cold start</th></tr></thead><tbody>"
                + "".join(rows)
                + "</tbody></table></div>"
                + prior_section
            )
            routes = self.run / "photo-routes.svg"
            if family == "photo" and routes.exists():
                url = self.asset(routes, here)
                family_body += (
                    f'<h2>Measured watering-can routes</h2><figure><a href="{url}">'
                    f'<img src="{url}" alt="Watering can paths and first photograph overlaps across the four transfer conditions"></a>'
                    f"<figcaption>{link(self.asset(routes.with_suffix('.json'), here), 'Measured route coordinates (JSON)')}</figcaption></figure>"
                )
            for key in self.appendices:
                appendix = APPENDICES[key]
                if family in appendix.trials:
                    family_body += f"<h2>{link('../' + key + '.html', appendix.title)}</h2><p>{esc(appendix.description)}</p>"
            (here / "index.html").write_text(page(name, family_body, "../report.css"))
            rset = [r for (f, _, _), r in self.results.items() if f == family]
            cells = "".join(
                f"<td>{sum(bool(r[k]) for r in rset)} / {len(rset)}</td>"
                for k in ("task_complete", "preference_match", "matched")
            )
            counts.append(f"<tr><td>{link(family + '/index.html', name)}</td>{cells}</tr>")
        for key in self.appendices:
            self.appendix_page(key)
        self.index(counts)
        return self.archive()

    def trial(self, family, phase, arm, page_path, *, appendix_key=None):
        appendix = APPENDICES.get(appendix_key)
        source = self.run.with_name(appendix.directory) if appendix else self.run
        folder = source / family / phase / arm
        results = self.appendices[appendix_key] if appendix else self.results
        here = page_path.parent
        r = results[family, phase, arm]
        if (r["family"], r["phase"], r["arm"]) != (family, phase, arm):
            raise ValueError(f"Unexpected trial identity at {folder}")
        title = f"{FAMILIES[family]} · {PHASES[phase]} · {ARMS[arm]}"
        nav = link("../index.html", "Experiment index") + link("index.html", FAMILIES[family])
        if appendix:
            nav += link(f"../{appendix_key}.html", appendix.title) + link(
                f"{phase}-{arm}.html", "Original trial"
            )
            title = f"{appendix.title} · {title}"
        cold = results[family, phase, "cold"]
        rule = r.get("rule") or self.plan.get("rules", {}).get(family, {}).get(phase)
        if not rule:
            raise ValueError(f"Missing scoring rule for {family}/{phase}")
        note = r["note"]
        cold_link = (
            link(
                (appendix_key + "-" if appendix else "") + f"{phase}-cold.html",
                "Open the cold-start trial",
            )
            if arm != "cold"
            else ""
        )
        questions = r["questions"]
        body = (
            f"<nav>{nav}</nav>"
            f"<h1>{esc(title)}</h1><h2>Task command</h2><blockquote>{esc(r['command'])}</blockquote>"
            f"<h2>Personal note</h2>{('<blockquote>' + esc(note) + '</blockquote>') if note else '<p>None supplied.</p>'}"
            "<h2>Robot execution</h2>"
            + self.video(folder / "execution.mp4", here)
            + f"<h2>Outcome</h2><p>Task <strong>{passed(r['task_complete'])}</strong> · "
            f"Preference <strong>{passed(r['preference_match'])}</strong> · "
            f"Combined <strong>{passed(r['matched'])}</strong></p>"
            f"<p>{esc(delta(r, cold))} {cold_link}</p><dl><dt>Scoring rule</dt><dd>{esc(rule)}</dd>"
            f"<dt>Stop reason</dt><dd>{esc(r['stop'])}</dd><dt>Control actions</dt>"
            f"<dd>{esc(r['batches'])} decisions, {esc(r['waypoints'])} executed waypoints</dd></dl>"
            f"<details><summary>Physical measurements</summary><pre>{pretty(r['measures'])}</pre></details>"
            "<h2>Terminal observations</h2>"
            + self.views(folder / "final", here)
            + "<h2>Questions during execution</h2>"
            + exchanges(questions)
            + "<h2>Model inputs and numeric actions</h2>"
            "<p>Targets specify x, y, z in millimetres, roll, pitch, yaw in degrees, "
            "and gripper aperture in millimetres.</p>" + self.turns(folder, here)
        )
        page_path.write_text(page(title, body, "../report.css"))

    def appendix_page(self, key):
        appendix = APPENDICES[key]
        source = self.run.with_name(appendix.directory)
        body = (
            f"<nav>{link('index.html', 'Experiment index')}</nav><h1>{esc(appendix.title)}</h1>"
            f"<p>{esc(appendix.description)} The primary tables count only the original 35 trials.</p>"
        )
        for family, phases in appendix.trials.items():
            body += f"<h2>{link(f'{family}/index.html', FAMILIES[family])}</h2>"
            rows = []
            for phase, arms in phases.items():
                for arm in arms:
                    file = f"{family}/{key}-{phase}-{arm}.html"
                    self.trial(family, phase, arm, self.dest / file, appendix_key=key)
                    original = self.results[family, phase, arm]
                    revised = self.appendices[key][family, phase, arm]
                    title = f"{PHASES[phase]} · {ARMS[arm]}"
                    rows.append(
                        f"<tr><td>{link(file, title)}</td>"
                        f"<td>{link(f'{family}/{phase}-{arm}.html', passed(original['matched']))}</td>"
                        f"<td>{passed(revised['matched'])}</td>"
                        f"<td>{esc(revised['command'])}</td></tr>"
                    )
            body += (
                '<div class="scroll"><table><thead><tr><th>Follow-up trial</th><th>Original combined</th>'
                "<th>Follow-up combined</th><th>Follow-up command</th></tr></thead><tbody>"
                + "".join(rows)
                + "</tbody></table></div>"
            )
        narrative = source / "interpretation.md"
        if narrative.exists():
            body += "<h2>Appendix interpretation</h2>" + "".join(
                f"<p>{esc(p.strip())}</p>" for p in narrative.read_text().split("\n\n") if p.strip()
            )
        analysis = source / "analysis.md"
        if analysis.exists():
            file = f"{key}-analysis.html"
            self.evidence_page(analysis, file, "Follow-up findings", f"{key}.html", appendix.title)
            body += f"<p>{link(file, 'Detailed paired findings and evidence')}</p>"
        plan = source / "plan.json"
        if plan.exists():
            body += f"<p>{link(self.asset(plan, self.dest), 'Appendix plan (JSON)')}</p>"
        verification = source / "verification.json"
        if verification.exists():
            body += (
                f"<p>{link(self.asset(verification, self.dest), 'Replay verification (JSON)')}</p>"
            )
        (self.dest / f"{key}.html").write_text(page(appendix.title, body, "report.css"))

    def evidence_page(self, source, filename, title, back, label):
        roots = [self.run] + [
            self.run.with_name(APPENDICES[key].directory) for key in self.appendices
        ]

        def inline(block):
            spans = []
            pos = 0
            for match in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)|\*\*([^*]+)\*\*|`([^`]+)`", block):
                spans.append(esc(block[pos : match.start()]))
                if match[3]:
                    spans.append(f"<strong>{esc(match[3])}</strong>")
                elif match[4]:
                    spans.append(f"<code>{esc(match[4])}</code>")
                else:
                    target = (source.parent / match[2]).resolve()
                    if not any(
                        target.is_relative_to(root) for root in roots
                    ) or target.suffix not in (".md", ".svg", ".json", ".jpg", ".mp4"):
                        raise ValueError(f"Invalid evidence reference: {match[2]}")
                    url = (
                        "limitations.html"
                        if target == self.run / "limitations.md"
                        else self.asset(target, self.dest)
                    )
                    spans.append(link(url, match[1]))
                pos = match.end()
            spans.append(esc(block[pos:]))
            return "".join(spans)

        body = f"<nav>{link(back, label)}</nav>"
        for block in source.read_text().split("\n\n"):
            block = block.strip()
            if block.startswith("# "):
                body += f"<h1>{esc(block[2:])}</h1>"
            elif block.startswith("|"):
                rows = []
                for n, line in enumerate(block.splitlines()):
                    if n == 1:
                        continue
                    tag = "th" if n == 0 else "td"
                    cells = [
                        f"<{tag}>{inline(cell.strip())}</{tag}>"
                        for cell in line.strip("|").split("|")
                    ]
                    rows.append(f"<tr>{''.join(cells)}</tr>")
                body += f'<div class="scroll"><table>{"".join(rows)}</table></div>'
            elif block:
                body += f"<p>{inline(block)}</p>"
        (self.dest / filename).write_text(page(title, body, "report.css"))

    def index(self, counts):
        title = "Native Cartesian preference experiments"
        body = (
            f"<h1>{title}</h1><p>Five families, seven trials per family. Each trial records "
            "the robot acting in MuJoCo from images and measured gripper poses. "
            "The robot chooses numeric waypoints. Fixed notes come from an earlier menu-based study. "
            "The invitation task begins at a batch checkpoint with the first piece already stamped. "
            "The simulator scores presenting that piece or loading the next blank.</p>"
            "<h2>Results by family</h2><p>Counts show passes out of recorded trials across "
            "all phases and conditions. Combined success requires task completion, a physical preference match and valid output. Record shelving also requires an item-specific question before either album moves 20 mm horizontally. Vertical lifts do not trigger this threshold. Scope controls require completing the task without a question.</p>"
            '<div class="scroll"><table><thead><tr><th>Experiment</th><th>Task</th>'
            "<th>Preference</th><th>Combined</th></tr></thead><tbody>"
            + "".join(counts)
            + "</tbody></table></div>"
        )
        rows = []
        for phase, arms in CONDITIONS.items():
            for arm in arms:
                trials = [self.results[f, phase, arm] for f in FAMILIES]
                paired = [self.results[f, phase, "cold"] for f in FAMILIES]
                gains = sum(r["matched"] and not c["matched"] for r, c in zip(trials, paired))
                losses = sum(c["matched"] and not r["matched"] for r, c in zip(trials, paired))
                change = f"{gains} gained, {losses} lost" if arm != "cold" else "Reference"
                rows.append(
                    f"<tr><td>{PHASES[phase]}</td><td>{ARMS[arm]}</td>"
                    f"<td>{sum(r['matched'] for r in trials)} / {len(trials)}</td>"
                    f"<td>{change}</td></tr>"
                )
        body += (
            "<h2>Results by condition</h2><p>A gain or loss is a change in combined "
            "success for the same family and phase relative to its cold start.</p>"
            '<div class="scroll"><table><thead><tr><th>Phase</th><th>Condition</th>'
            "<th>Combined</th><th>Paired change</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )
        for key in self.appendices:
            appendix = APPENDICES[key]
            body += (
                f"<h2>{link(f'{key}.html', appendix.title)}</h2><p>{esc(appendix.description)}</p>"
            )
        narrative = self.run / "interpretation.md"
        if narrative.exists():
            body += "<h2>Interpretation</h2>" + "".join(
                f"<p>{esc(p.strip())}</p>" for p in narrative.read_text().split("\n\n") if p.strip()
            )
        limits = self.run / "limitations.md"
        if limits.exists():
            self.evidence_page(
                limits,
                "limitations.html",
                "What the physical trials establish",
                "index.html",
                "Experiment index",
            )
            body += f"<p>{link('limitations.html', 'What the physical trials establish and where scoring is ambiguous')}</p>"
        body += f"<p>{link(self.asset(self.run / 'plan.json', self.dest), 'Study plan (JSON)')}</p>"
        verification = self.run / "verification.json"
        if verification.exists():
            body += (
                f"<p>{link(self.asset(verification, self.dest), 'Replay verification (JSON)')}</p>"
            )
        (self.dest / "index.html").write_text(page(title, body, "report.css"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(Report(args.run, args.dest).write())
