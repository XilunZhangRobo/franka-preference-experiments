"""Build the portable report from physical outcomes and contemporaneous public accounts."""

import argparse
import json
import os
import shutil
from collections import Counter
from html import escape
from itertools import product
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from tools.check_repeated_evidence import verify_turn
from tools.four_decisions import METHODS, MODULES, PROFILES, ROOT, TIERS, module
from tools.keepsake_report import LocalReferences, page
from visual_prefs.interaction_study import load, save, sha

OUT = Path("reports/four-decisions")
ALGS = {
    "empty": "No history",
    "replay": "Direct visual replay",
    "incremental": "Incremental note",
    "full": "Note from full replay",
    "explicit": "Explicit control",
}
LEVEL = {
    "clear": "Cues agree",
    "contrast": "Profiles disagree",
    "routine": "Profiles disagree with ordinary activity",
}
FAMILIES = {
    "workspace": (
        "Shelving to desk setup",
        "A green book with a ribbon initially belongs at the preferred end. On a later shelf the ribbon switches to orange. One person moves the marked project to the end, the other moves the green project. The test offers a Garden and a Pottery notebook and one writing mat. Binding color and title travel together.",
    ),
    "surface": (
        "Delivery to lighting a workspace",
        "During drawing both people move a delivered caddy off the project bench. During assembly one person brings it beside the project and the other puts it on the stand. Astra sets up a cordless lamp at one of the two supports, with their positions reversed. This measures placement. Lamp illumination is held outside the decision.",
    ),
    "material": (
        "Choosing upholstery to choosing stationery",
        "Both people cover a material ticket for a color choice. When selecting upholstery, one covers the remaining visible ticket and the other exposes the covered ticket. At test Astra presents two paper finishes in a slotted tray. Visibility is measured from the participant’s seat after presentation.",
    ),
    "batch": (
        "Labeling jars to preparing invitations",
        "Both inspect a single finished jar. During a three-jar run, one stops to inspect the first completed jar and the other inspects at the end. During an invitation print run Astra can present a finished proof or load the next blank. The score measures this next decision. The easy request explicitly asks to see the proof.",
    ),
}


def rel(path, current):
    return os.path.relpath(path, current)


def asset(source):
    dest = OUT / "media" / (sha(source) + source.suffix)
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        shutil.copyfile(source, dest)
    return dest


def movie(source, current, caption):
    cover = source.with_name("start.jpg")
    poster = f' poster="{rel(cover, current)}"' if cover.is_file() else ""
    return f'<video preload="none" controls playsinline{poster} src="{rel(source, current)}"></video><small>{escape(caption)}</small>'


def images(paths, current):
    urls = [rel(asset(p), current) for p in paths]
    return (
        '<div class="shots">'
        + "".join(
            f'<a href="{u}"><img loading="lazy" src="{u}" alt="Model camera frame {i}"></a>'
            for i, u in enumerate(urls, 1)
        )
        + "</div>"
    )


def turn(folder, current):
    verify_turn(folder)
    packet = load(folder / "input.json")
    received = next(
        p
        for p in (folder / "session").glob("*/request.json")
        if [x["sha256"] for x in load(p)["images"]] == packet["hashes"]
        and load(p)["context"] == packet["context"]
        and load(p)["instruction"] == packet["instruction"]
    )
    ordered = [received.parent / im["file"] for im in load(received)["images"]]
    return (
        "<details><summary>Exact model instruction, context and camera inputs</summary><pre>"
        + escape((received.parent / "prompt.txt").read_text())
        + "</pre>"
        + images(ordered, current)
        + "</details>"
    )


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    pages = OUT / "trials"
    pages.mkdir(exist_ok=True)
    films = load(OUT / "films.json") if (OUT / "films.json").exists() else {}
    teaching = {}

    def evidence(name, t, p):
        links = []
        for cmd, paths in module(name).inputs(t, p, ROOT / name):
            f = paths[0].parent
            while not (f / "execution.mp4").is_file():
                if f == ROOT / name or f == f.parent:
                    raise ValueError(f"No teaching video for {paths}")
                f = f.parent
            key = str(f.relative_to(ROOT))
            slug = key.replace("/", "-")
            if key not in teaching:
                body = f"<p>{escape(cmd)}</p>"
                if key in films:
                    body += movie(OUT / films[key], pages, "Measured motion, Blender Cycles")
                body += movie(asset(f / "execution.mp4"), pages, "Original simulator view")
                # Different methods can select a different subset or add fixed inspection images.
                teaching[key] = slug
                (pages / (slug + ".html")).write_text(page(cmd, body))
            links.append(f'<a href="{slug}.html">{escape(cmd)}</a>')
        return " · ".join(links)

    counts = Counter()
    replay_sizes = []
    rows = {}
    scores = {}
    for family in MODULES:
        for group, method, t, p in [
            ("trials", m, t, p) for t, p, m in product(TIERS, PROFILES, METHODS)
        ] + [("controls", "explicit", t, p) for t, p in product(("clear", "contrast"), PROFILES)]:
            path = ROOT / family / group / t / p / method
            if not (path / "score.json").is_file():
                continue
            key = str(path.relative_to(ROOT))
            s = load(path / "score.json")
            score = (
                "match"
                if s["preference_match"]
                else ("miss" if s["task_complete"] else "incomplete")
            )
            q = load(path / "controller/reply.json")
            context = load(path / "controller/input.json")["context"]
            if method == "replay":
                replay_sizes.append(
                    len(load(path / "controller/input.json")["hashes"])
                    - context["current_visit_images"]
                )
            title = f"{FAMILIES[family][0]} · {LEVEL[t]} · person {p.upper()} · {ALGS[method]}"
            slug = key.replace("/", "-")
            body = '<a href="../index.html">Study index</a>'
            if key in films:
                body += movie(
                    OUT / films[key], pages, "Measured MuJoCo trajectory rendered in Cycles"
                )
            if (path / "execution.mp4").exists():
                body += (
                    "<details><summary>Original simulation film</summary>"
                    + movie(asset(path / "execution.mp4"), pages, "Native simulation camera")
                    + "</details>"
                )
            body += f"<p><b>Request</b> · {escape(context['command'])}<br><b>Measured choice</b> · {escape(str(s['choice']))}<br><b>Private target</b> · {escape(s['target'])}<br><b>Score</b> · {score}</p>"
            body += (
                "<h2>Astra’s account at decision time</h2><p>"
                + escape(str(q.get("account", "No account returned.")))
                + "</p>"
            )
            if "personal_note" in context:
                body += (
                    "<h2>Text received</h2><blockquote>"
                    + escape(context["personal_note"])
                    + "</blockquote>"
                )
            if group == "trials":
                body += (
                    "<p>Simulated person's teaching encounters · " + evidence(family, t, p) + "</p>"
                )
            if method in ("incremental", "full"):
                body += "<details><summary>Evolution of this note and writer’s inputs</summary>"
                chain = load(ROOT / family / "chains" / t / p / (method + ".json"))
                for i, digest in enumerate(chain, 1):
                    writer = ROOT / family / "writers" / digest
                    body += (
                        f"<h3>Visit {i}</h3><blockquote>{escape((writer / 'note.md').read_text())}</blockquote>"
                        + turn(writer, pages)
                    )
                body += "</details>"
            body += (
                turn(path / "controller", pages)
                + "<details><summary>Executed code and measured result</summary><pre>"
                + escape(q["program"])
                + "</pre><pre>"
                + escape(json.dumps(s, indent=2))
                + "</pre></details>"
            )
            (pages / (slug + ".html")).write_text(page(title, body))
            rows[family, group, t, p, method] = (
                f'<a href="trials/{slug}.html">{score} · {escape(str(s["choice"]))}</a>'
            )
            scores[family, group, t, p, method] = s
            counts[group, "total"] += 1
            counts[group, "complete"] += int(s["task_complete"])
    body = (
        "<p>Each fresh Astra wrote a physical program and a brief public account in the same response. The simulator then executed the program. The account is a self-report. The score uses measured behavior.</p>"
        '<nav><a href="packing/index.html">Why the original packing results changed</a><a href="#results">Four new comparisons</a><a href="#cases">All trials and notes</a></nav>'
    )
    if counts["trials", "total"] == 96:
        body += "<p><b>Direct replay produced the strongest result in this pilot.</b> With opposite preferences in the same scene, it satisfied both people in the material and lamp tasks under both teaching conditions. The full-history note satisfied both people in the mixed material and mixed invitation tasks. No method satisfied both people on the desk transfer. All 96 programs physically completed the requested decision.</p>"
    body += '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:12px;margin-top:18px">'
    for family, (name, _) in FAMILIES.items():
        key = f"{family}/trials/contrast/a/replay"
        cover = (OUT / films[key]).with_name("start.jpg") if key in films else None
        image = (
            f'<img style="width:100%;height:auto" alt="{name}" src="{rel(cover, OUT)}"><br>'
            if cover and cover.is_file()
            else ""
        )
        body += f'<a href="#{family}">{image}{name}</a>'
    body += "</div>"
    body += f'<h2 id="results">Did both people get what they wanted?</h2><p>{counts["trials", "complete"]} completed programs out of {counts["trials", "total"]} primary trials. Each cell below is a pair of fresh controllers on an identical current scene. In the two disagreement tiers a pair succeeds only if Astra acts differently for the two people and gets both right.</p>'
    output = []
    pair_counts = Counter()
    body += (
        "<table><tr><th>Task</th><th>Tier</th>"
        + "".join(f"<th>{ALGS[m]}</th>" for m in METHODS)
        + "</tr>"
    )
    for family, t in product(MODULES, TIERS):
        body += f"<tr><td>{escape(FAMILIES[family][0])}</td><td>{LEVEL[t]}</td>"
        for m in METHODS:
            pair = [scores.get((family, "trials", t, p, m)) for p in PROFILES]
            if any(s is None for s in pair):
                body += "<td>Pending</td>"
                continue
            n = sum(int(s["preference_match"]) for s in pair)
            body += f"<td>{['Neither', 'One', 'Both'][n]}</td>"
            output.append(
                dict(
                    family=family,
                    tier=t,
                    method=m,
                    matched=n,
                    choices=[s["choice"] for s in pair],
                    targets=[s["target"] for s in pair],
                )
            )
            if t != "clear":
                pair_counts[m] += int(n == 2)
        body += "</tr>"
    body += (
        "</table><p>Correct opposite choices across the eight disagreement pairs · "
        + ", ".join(f"{ALGS[m]} {pair_counts[m]}/8" for m in METHODS)
        + ". The same transfer scene is reused for the clean and mixed history within each family. This is a developmental comparison with one layout per family and tier and one controller draw per cell.</p>"
    )
    body += '<h2 id="cases">Tasks, choices, evidence and notes</h2>'
    for family in MODULES:
        title, desc = FAMILIES[family]
        body += (
            f'<h3 id="{family}">{title}</h3><p>{desc}</p><table><tr><th>Tier</th><th>Person</th>'
            + "".join(f"<th>{ALGS[m]}</th>" for m in METHODS)
            + "</tr>"
        )
        for t, p in product(TIERS, PROFILES):
            body += (
                f"<tr><td>{LEVEL[t]}</td><td>{p.upper()}</td>"
                + "".join(
                    f"<td>{rows.get((family, 'trials', t, p, m), 'Pending')}</td>" for m in METHODS
                )
                + "</tr>"
            )
        body += (
            "</table><details><summary>Explicit controls</summary><ul>"
            + "".join(
                f"<li>{LEVEL[t]}, {p.upper()} · {rows.get((family, 'controls', t, p, 'explicit'), 'Pending')}</li>"
                for t, p in product(("clear", "contrast"), PROFILES)
            )
            + "</ul></details>"
        )
    body += (
        "<h2>Interpretation</h2><p>In shelving, project title and cover color recur together. For materials, final ticket visibility is measured from the person’s seat. The batch trial scores a single production step. The easy batch command explicitly asks to inspect a proof and one explicit control contradicts that request. The lamp trial scores its support. The actions and controlled household histories differ across families, so report these eight paired comparisons descriptively.</p>"
        "<p>Matt’s movements are scripted. Cameras sampled for the policy can differ from the review camera. The archive displays the camera inputs in their original order. All memory comparisons here supply the intended note directly.</p>"
    )
    body += (
        "<p>In the lamp transfer, replay controllers referred to where the caddy ended up while the person worked on a model. This gave them a concrete comparison for where to set the lamp. Both note-only controllers in the mixed side-stand history treated the caddy guidance as specific to that object and put the lamp on the bench. "
        '<a href="trials/surface-trials-routine-b-replay.html">Replay and the stand</a> · <a href="trials/surface-trials-routine-b-full.html">Full-history note and the bench</a>.</p>'
        "<p>In the mixed invitation task, the full-note controller presented the first proof and described it as a possible reference or guide. That matches the desired next action. Whether it learned the timing rule for inspections is still open. "
        '<a href="trials/batch-trials-routine-a-full.html">Inspect the note and its use</a>.</p>'
        "<p>For the next method comparison, keep direct replay as the reference. Try a brief note that retains the person's action and a possible exception, with a pointer to the relevant observation. Let the controller retrieve that observation when choosing. Compare it with replay, notes alone, and equally short randomly selected footage. Reserve new layouts and new teaching histories before evaluating it.</p>"
    )
    if replay_sizes:
        body += (
            f"<p>Direct visual replay added {min(replay_sizes)}–{max(replay_sizes)} historical images to each current task, depending on the scenario and visit sequence. "
            "The note methods used a separate writer. At decision time the fresh controller received one short paragraph and zero historical images. These counts describe controller inputs. The writers also incurred a cost.</p>"
        )
    body += (
        "<p>In the clean material comparison, the replay controller saw the two fabric tickets end covered in one history and uncovered in the other. "
        "It reproduced those opposite outcomes for paper. In the cover-first history, the full writer recorded which sample might be easier to reach and the incremental writer recorded that green might have caught the person’s eye. Both omitted the ticket change. The full-note controller exposed both tickets. "
        '<a href="trials/material-trials-contrast-a-replay.html">Watch replay cover the tickets</a> · '
        '<a href="trials/material-trials-contrast-a-full.html">Read the note and watch that placement</a>.</p>'
    )
    audit = ROOT / "final-audit.json"
    if audit.exists():
        shutil.copyfile(audit, OUT / "audit.json")
        body += '<p><a href="audit.json">Independent audit</a></p>'
    if (ROOT / "film-audit.json").exists():
        shutil.copyfile(ROOT / "film-audit.json", OUT / "film-audit.json")
        body += '<p><a href="film-audit.json">Film sources and trajectory verification</a></p>'
    save(
        OUT / "scores.json",
        dict(
            pairs=output,
            matched_opposite_pairs=dict(pair_counts),
            completed=counts["trials", "complete"],
            primary=counts["trials", "total"],
            controls=counts["controls", "total"],
        ),
    )
    (OUT / "index.html").write_text(
        page("When does visual history help a robot learn a preference?", body)
    )


def package():
    root = OUT.resolve()
    pages = list(root.rglob("*.html"))
    if len(load(root / "scores.json")["pairs"]) != 48:
        raise ValueError("Incomplete primary comparisons")
    if sum("/trials/" in key for key in load(root / "films.json")) != 96:
        raise ValueError("Incomplete Cycles trial films")
    if not (root / "audit.json").is_file():
        raise ValueError("Missing independent audit")
    todo = {root / "index.html", root / "scores.json"}
    for html in pages:
        parser = LocalReferences()
        parser.feed(html.read_text())
        todo.add(html)
        for ref in parser.paths:
            target = (html.parent / ref).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                raise ValueError((html, ref))
            todo.add(target)
    temp = OUT.with_suffix(".zip.tmp")
    with ZipFile(temp, "w", ZIP_STORED) as z:
        for f in sorted(todo):
            z.write(f, Path(OUT.name) / f.relative_to(root))
    with ZipFile(temp) as z:
        if z.testzip():
            raise ValueError("Failed portable report verification")
    temp.replace(OUT.with_suffix(".zip"))
    print(f"Verified {len(pages)} pages and {len(todo)} archive files.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--package", action="store_true")
    args = p.parse_args()
    build()
    if args.package:
        from tools.keepsake_explanation_page import build as packing_diagnosis

        packing_diagnosis(OUT)
        package()
