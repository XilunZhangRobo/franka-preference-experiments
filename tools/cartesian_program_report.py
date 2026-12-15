"""Build and browse the portable Astra program/waypoint comparison."""

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from five_browser_smoke import ELEMENT, firefox
from native_suite_browser import References
from native_suite_report import FAMILIES, STYLE, Report, esc, link, load, page, passed, pretty

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "code-matched": "Program · matched note",
    "code-direct": "Program · direct instruction",
    "numeric-direct": "Waypoints · direct instruction",
}
FACTORIAL = {
    "code-rgb": "Program · RGB",
    "code-rgbd": "Program · RGB and depth",
    "numeric-rgb": "Waypoints · RGB",
    "numeric-rgbd": "Waypoints · RGB and depth",
}
SEEDS = (203, 384)
ORDER = ("photo", "books", "swatches", "labels", "game")


class Comparison(Report):
    def __init__(self, run, dest):
        self.run, self.dest = run.resolve(), dest.resolve()
        self.assets = {}

    def json_block(self, path, title, here):
        return (
            f"<details><summary>{esc(title)}</summary><pre>{pretty(load(path))}</pre>"
            f"{link(self.asset(path, here), 'Open JSON file')}</details>"
        )

    def trial_page(self, src, family, arm, seed=None, shelf_frame=False):
        r = load(src / "result.json")
        if (r["family"], r["phase"], r["arm"]) != (family, "transfer", arm):
            raise ValueError(f"Trial identity mismatch at {src}")
        directory = family if seed is None else f"photo-{seed}"
        if shelf_frame:
            directory = "shelf-frame"
        if seed is not None and r["seed"] != seed:
            raise ValueError(f"Wrong seed at {src}")
        here = self.dest / directory
        here.mkdir(exist_ok=True)
        title = (
            FAMILIES[family]
            + " · "
            + (ARMS[arm] if seed is None else f"{FACTORIAL[arm]} · Seed {seed}")
        )
        if shelf_frame:
            title += " · Shelf viewed from the front"
        body = (
            f"<nav>{link('../index.html', 'All comparisons')}</nav><h1>{esc(title)}</h1>"
            f"<p>{esc(r['command'])}</p><dl><dt>Personal note</dt><dd>{esc(r['note']) or 'None'}</dd></dl>"
            + self.video(src / "execution.mp4", here)
            + f"<p>Task {passed(r['task_complete']).lower()} · Preference {passed(r['preference_match']).lower()} · "
            f"Combined {passed(r['matched']).lower()} · {r['waypoints']} waypoints · {esc(r['stop'])}</p>"
            + self.json_block(src / "result.json", "Settled measurements and score", here)
            + self.json_block(src / "trajectory.json", "Executed trajectory", here)
            + "<h2>Final views</h2>"
            + self.views(src / "final", here)
            + "<h2>Recorded turns</h2>"
        )
        for turn in sorted(src.glob("turn-*")):
            body += f"<h3>{esc(turn.name)}</h3>" + self.views(turn / "images", here)
            for role in ("model", "person", "question-reader"):
                for name in ("input", "reply"):
                    path = turn / role / (name + ".json")
                    if path.is_file():
                        body += self.json_block(path, f"{role.title()} {name}", here)
                for prompt in sorted((turn / role / "session").glob("*/prompt.txt")):
                    body += f"<p>{link(self.asset(prompt, here), role.title() + ' exact serialized prompt')}</p>"
            if (turn / "program.py").is_file():
                code = turn / "program.py"
                body += f"<details open><summary>Submitted Python</summary><pre>{esc(code.read_text())}</pre>{link(self.asset(code, here), 'Open source file')}</details>"
            if (turn / "execution.json").is_file():
                body += self.json_block(
                    turn / "execution.json", "Program execution, sensors and measured poses", here
                )
        filename = arm + ".html"
        (here / filename).write_text(page(title, body, "../report.css"))
        return link(f"{directory}/{filename}", passed(r["matched"]))

    def demonstration(self, source):
        here = self.dest / "demonstration"
        here.mkdir(exist_ok=True)
        result = load(source / "result.json")
        request = load(source / "model/input.json")
        program = source / "maneuver.py"
        shutil.copyfile(program, here / "maneuver.py")
        title = "A watering-can maneuver in one model response"
        body = f"<nav>{link('../index.html', 'All comparisons')}</nav><h1>{title}</h1>"
        body += f"<blockquote>{esc(request['context']['command'])}</blockquote>" + self.video(
            source / "execution.mp4", here
        )
        body += f"<p>Combined outcome · {passed(result['matched'])}. The submitted program uses camera measurements during execution. The robot receives no further model responses.</p>"
        body += '<p><a download="maneuver.py" href="maneuver.py">Download maneuver.py</a></p>'
        body += f"<h2>Submitted Python program</h2><pre>{esc(program.read_text())}</pre>"
        body += self.json_block(
            source / "model/input.json", "Single model request", here
        ) + self.json_block(source / "model/reply.json", "Single model reply", here)
        prompts = sorted((source / "model/session").glob("*/prompt.txt"))
        for prompt in prompts:
            body += f"<p>{link(self.asset(prompt, here), 'Exact serialized prompt')}</p>"
        body += self.json_block(
            source / "result.json", "Execution trace and final measurements", here
        )
        replay = source.with_name("native-single-program-replay-v1")
        if (replay / "result.json").is_file():
            body += self.json_block(replay / "result.json", "Confirmation replay", here)
        body += "<h2>Model input views</h2>" + self.views(source / "images", here)
        body += "<h2>Final views</h2>" + self.views(source / "final", here)
        (here / "single-call.html").write_text(page(title, body, "../report.css"))
        return (
            "<h2>Single-call demonstration</h2><p>"
            + link("demonstration/single-call.html", title)
            + " · Video, source code, exact model response and replay.</p>"
        )

    def build(self):
        observed = list(self.run.glob("*/transfer/*/result.json"))
        expected = {self.run / f / "transfer" / a / "result.json" for f in ORDER for a in ARMS}
        if set(observed) != expected:
            raise ValueError(
                f"Expected 15 completed program comparison trials, found {len(observed)}"
            )
        self.dest.mkdir(parents=True, exist_ok=True)
        (self.dest / "media").mkdir(exist_ok=True)
        (self.dest / "report.css").write_text(STYLE)
        title = "Astra programs and Cartesian waypoints"
        body = (
            f"<h1>{title}</h1><p>Open a result to review the simulation recording, requests, replies, "
            "actions and measurements. The first two columns show historical transfer results. Each new trial starts a separate model session.</p>"
        )
        demonstration = self.run.with_name("native-single-program-v1")
        if demonstration.is_dir():
            body += self.demonstration(demonstration)
        extras = []
        for filename, label in (
            ("plan.json", "Experiment plan"),
            ("verification.json", "Independent verification"),
        ):
            path = self.run / filename
            if path.is_file():
                extras.append(link(self.asset(path, self.dest), label))
        analysis = self.run / "analysis.md"
        if analysis.is_file():
            # Preserve the exact text and package linked evidence alongside the HTML.
            evidence = Comparison(self.run.parent, self.dest)
            evidence.appendices = {}
            evidence.evidence_page(
                analysis, "analysis.html", "Analysis", "index.html", "All comparisons"
            )
            extras.insert(0, link("analysis.html", "Analysis"))
        body += (
            "<nav>"
            + " ".join(extras)
            + "</nav><h2>Transfer results</h2><p>Each cell reports the combined task and preference outcome.</p>"
        )
        cols = ["Scenario", "Earlier matched", "Earlier direct", *ARMS.values()]
        body += (
            '<div class="scroll"><table><thead><tr>'
            + "".join(f"<th>{esc(c)}</th>" for c in cols)
            + "</tr></thead><tbody>"
        )
        prior = self.run.with_name("native-five-v1")
        for f in ORDER:
            cells = [esc(FAMILIES[f])]
            for arm in ("matched", "direct"):
                path = prior / f / "transfer" / arm / "result.json"
                cells.append(link(self.asset(path, self.dest), passed(load(path)["matched"])))
            cells.extend(self.trial_page(self.run / f / "transfer" / arm, f, arm) for arm in ARMS)
            body += "<tr>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>"
        body += "</tbody></table></div>"
        appendix = self.run.with_name("photo-program-factorial-v1")
        if appendix.is_dir():
            observed = set(appendix.glob("seed-*/*/result.json"))
            expected = {
                appendix / f"seed-{seed}" / a / "result.json" for seed in SEEDS for a in FACTORIAL
            }
            if observed != expected:
                raise ValueError(
                    f"Expected eight completed photo appendix trials, found {len(observed)}"
                )
            body += "<h2>Watering-can transfer with and without depth</h2><p>Eight matched-note trials cross the action interface with access to camera depth on two layouts.</p><nav>"
            extras = []
            for filename, label in (
                ("plan.json", "Appendix plan"),
                ("verification.json", "Appendix verification"),
            ):
                if (appendix / filename).is_file():
                    extras.append(link(self.asset(appendix / filename, self.dest), label))
            if (appendix / "analysis.md").is_file():
                subreport = Comparison(appendix, self.dest)
                subreport.appendices = {}
                subreport.evidence_page(
                    appendix / "analysis.md",
                    "photo-analysis.html",
                    "Watering-can analysis",
                    "index.html",
                    "All comparisons",
                )
                extras.append(link("photo-analysis.html", "Appendix analysis"))
            body += (
                " ".join(extras)
                + '</nav><div class="scroll"><table><thead><tr><th>Seed</th>'
                + "".join(f"<th>{esc(v)}</th>" for v in FACTORIAL.values())
                + "</tr></thead><tbody>"
            )
            for seed in SEEDS:
                cells = [str(seed)]
                for a in FACTORIAL:
                    cells.append(self.trial_page(appendix / f"seed-{seed}" / a, "photo", a, seed))
                body += "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
            body += "</tbody></table></div>"
        shelf = self.run.with_name("program-shelf-frame-v1")
        if shelf.is_dir():
            arms = ("code-direct", "numeric-direct")
            if set(shelf.glob("*/transfer/*/result.json")) != {
                shelf / "books" / "transfer" / a / "result.json" for a in arms
            }:
                raise ValueError("Expected two completed shelf wording trials")
            body += "<h2>Shelf directions from the front</h2><p>Two additional direct-instruction trials specify that left and right are seen from the front, facing the displayed covers.</p>"
            extras = []
            for filename, label in (
                ("plan.json", "Shelf plan"),
                ("verification.json", "Shelf verification"),
            ):
                if (shelf / filename).is_file():
                    extras.append(link(self.asset(shelf / filename, self.dest), label))
            if (shelf / "analysis.md").is_file():
                subreport = Comparison(shelf, self.dest)
                subreport.appendices = {}
                subreport.evidence_page(
                    shelf / "analysis.md",
                    "shelf-analysis.html",
                    "Shelf wording analysis",
                    "index.html",
                    "All comparisons",
                )
                extras.append(link("shelf-analysis.html", "Shelf analysis"))
            body += "<nav>" + " ".join(extras) + "</nav><ul>"
            for a in arms:
                score = self.trial_page(
                    shelf / "books" / "transfer" / a, "books", a, shelf_frame=True
                )
                body += f"<li>{ARMS[a]} · {score}</li>"
            body += "</ul>"
        (self.dest / "index.html").write_text(page(title, body, "report.css"))


def verify(archive):
    with tempfile.TemporaryDirectory(dir=archive.parent) as temp:
        work = Path(temp)
        with zipfile.ZipFile(archive) as z:
            z.extractall(work / "extracted")
        (root,) = (work / "extracted").iterdir()
        playback = []
        for html in root.rglob("*.html"):
            parser = References()
            parser.feed(html.read_text())
            for ref in parser.paths:
                target = (html.parent / ref.split("#")[0]).resolve()
                if not target.is_relative_to(root) or not target.is_file():
                    raise ValueError(f"Broken local reference {html}: {ref}")
        with firefox(work) as wd:
            paths = [(f, ARMS) for f in ORDER]
            if (root / f"photo-{SEEDS[0]}").is_dir():
                paths.extend((f"photo-{seed}", FACTORIAL) for seed in SEEDS)
            if (root / "shelf-frame").is_dir():
                paths.append(("shelf-frame", ("code-direct", "numeric-direct")))
            if (root / "demonstration/single-call.html").is_file():
                paths.insert(0, ("demonstration", ("single-call",)))
            for f, arms in paths:
                for a in arms:
                    url = f"{f}/{a}.html"
                    wd("POST", "/url", {"url": (root / "index.html").as_uri()})
                    element = wd(
                        "POST", "/element", {"using": "css selector", "value": f'a[href="{url}"]'}
                    )[ELEMENT]
                    wd("POST", f"/element/{element}/click", {})
                    current = wd("GET", "/url")
                    if current != (root / url).as_uri():
                        raise ValueError(f"Failed navigation {url}")
                    info = wd(
                        "POST",
                        "/execute/async",
                        {
                            "args": [],
                            "script": """
                        const done=arguments[arguments.length-1],v=document.querySelector('video');
                        v.muted=true;
                        const timer=setTimeout(()=>done({error:'timeout'}),15000);
                        v.addEventListener('timeupdate',function onplay(){
                          if(v.currentTime>.05 && v.videoWidth && Number.isFinite(v.duration)){
                            clearTimeout(timer);v.removeEventListener('timeupdate',onplay);v.pause();
                            done({duration_s:v.duration,played_s:v.currentTime,width:v.videoWidth,height:v.videoHeight});
                          }
                        });v.play().catch(e=>{clearTimeout(timer);done({error:String(e)})});
                    """,
                        },
                    )
                    if "error" in info:
                        raise ValueError(f"Video {url}: {info}")
                    playback.append(dict(page=url, **info))
    archive.with_name("native-program-browser-check.json").write_text(
        json.dumps(playback, indent=2) + "\n"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT / "runs/native-program-v1")
    cli.add_argument(
        "--out", type=Path, default=ROOT.parent / "outputs/robot-prefs/native-program-study"
    )
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    archive = out.with_name("native-program-report.zip")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        build = Path(temp) / out.name
        Comparison(args.run, build).build()
        packaged = Path(shutil.make_archive(str(Path(temp) / "portable"), "zip", temp, out.name))
        if out.exists():
            # Only replace a previously generated report directory.
            if not (out / "index.html").is_file() or not (out / "report.css").is_file():
                raise ValueError(f"Unexpected output directory {out}")
            out.rename(Path(temp) / "previous")
        build.rename(out)
        packaged.replace(archive)
    if args.verify:
        verify(archive)
    print(out / "index.html", archive, sep="\n")


if __name__ == "__main__":
    main()
