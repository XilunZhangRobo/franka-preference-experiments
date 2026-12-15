"""Build a navigable, portable record of the four successive ordering encounters."""

import argparse
import hashlib
import json
import os
import posixpath
from html import escape
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from tools.check_repeated_evidence import verify_turn
from tools.package_repeated_five import Links

ROOT = Path("runs/ordering-curriculum-v1")
BOOKS = Path("runs/repeated-five-v1/books")
TASKS = {
    "01-records": "Records",
    "02-folders": "Project folders",
    "03-seeds": "Seed packets",
    "04-paints": "Paint pots",
    "05-shared": "Shared shelf",
}
LABELS = {
    "encounter": "Incoming note, before guidance",
    "empty": "Empty memory",
    "books-only": "Book note alone",
    "books-and-records": "Note after books and records",
    "after-guidance": "Current note, same scene replay",
    "new-layout": "Current note, new layout",
    "new-layout-empty": "Empty memory, new layout",
    "final-note": "Final personal note",
}
CUES = {
    "01-records": "Six jackets stand beside the turntable. In the same scene, Matt returns the disc he has just played to one jacket.",
    "02-folders": "Six project folders face the robot. Partly completed worksheets project above the folders currently in use.",
    "03-seeds": "Six packets occupy a pickup row. An opened packet has a folded top fastened with a clip; sealed packets have intact seams.",
    "04-paints": "Six paint pots stand near the shelf. In-use pots have stirring sticks and traces of paint on their rims.",
    "05-shared": "A posted sign assigns the shared rack an alphabetical title order. The camera also shows Matt put away a record he has just played.",
}


def read(path):
    return json.loads(path.read_text())


def url(path):
    return quote(os.path.relpath(path, ROOT), safe="/-._")


def link(path, label):
    if not path.is_file():
        return ""
    return f'<a href="{url(path)}">{escape(label)}</a>'


def links(items):
    return " · ".join(item for item in items if item)


def trial_origin(folder):
    seen = set()
    while (folder / "reuse.json").is_file():
        if folder in seen:
            raise ValueError(f"Loop in trial references: {folder}")
        seen.add(folder)
        source = Path(read(folder / "reuse.json")["source"])
        if not source.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(f"Trial reference outside this study: {source}")
        folder = source
    return folder


def grade(score):
    if score is None:
        return "Pending"
    if not score["task_complete"]:
        return "Physical task incomplete"
    return "Matched" if score["preference_match"] else "Missed"


def object_names(score, key):
    from visual_prefs.accessible_shelf import RECORDS
    from visual_prefs.ordering_scenes import FOLDERS, PAINTS, SEEDS

    kind = score["kind"]
    catalog = {"folders": FOLDERS, "paints": PAINTS, "seeds": SEEDS}.get(kind)
    if catalog is None:
        catalog = [r[0] for r in RECORDS]
    return [catalog[int(name.removeprefix("record").removeprefix("item"))] for name in score[key]]


def model_turn(folder, title, threads):
    if not (folder / "reply.json").is_file():
        return ""
    thread, count = verify_turn(folder)
    threads[thread] = count
    packet = read(folder / "input.json")
    reply = read(folder / "reply.json")
    # Verify the ordered bytes in a completed request, including the case where a
    # failed request was retried before the successful response.
    receipt = next(
        req
        for req in folder.glob("session/*/request.json")
        if read(req)["context"] == packet["context"]
        and read(req)["instruction"] == packet["instruction"]
        and [entry["sha256"] for entry in read(req)["images"]] == packet["hashes"]
        and any(
            read(p).get("thread_id") == thread for p in req.parent.glob("attempt-*/result.json")
        )
    )
    images = [receipt.parent / entry["file"] for entry in read(receipt)["images"]]
    photos = "".join(
        f'<a href="{url(p)}"><img src="{url(p)}" loading="lazy" alt="Model input {i}"><span>{i}</span></a>'
        for i, p in enumerate(images, 1)
    )
    text = json.dumps(reply, indent=2, ensure_ascii=False)
    return f"""<details><summary>{escape(title)}</summary>
<p>{links([link(folder / "input.json", "Exact prompt and context"), link(receipt, "Image receipt"), link(folder / "reply.json", "Original model response")])}</p>
<p>{count} camera inputs, in the order supplied. Select an image for its original size.</p>
<div class="frames">{photos}</div><pre>{escape(text)}</pre></details>"""


def film(folder, label):
    native = folder / "execution.mp4"
    cycles = folder / "cycles"
    meta = cycles / "render.json"
    if meta.is_file():
        data = read(meta)
        video = cycles / "review.mp4"
        poster = cycles / "start.jpg"
        attrs = f'poster="{url(poster)}"'
        caption = f"Cycles review · {data['playback_speed']:g}×"
        original = links([link(native, "Original simulator film"), link(meta, "Render provenance")])
    elif native.is_file() and native.stat().st_size > 64:
        video, caption, attrs, original = native, "Simulator recording", 'data-native="true"', ""
    else:
        return ""
    return f'<figure><figcaption>{escape(label)} · {caption}</figcaption><video controls preload="none" {attrs} src="{url(video)}"></video><small>{original}</small></figure>'


def transcript(folder, threads):
    source = trial_origin(folder)
    if source != folder:
        return f"<p>The saved request and its physical execution are shared with <code>{escape(str(source.relative_to(ROOT)))}</code>. {link(folder / 'reuse.json', 'Reuse record')}</p>"
    if not (source / "score.json").is_file():
        return "<p>Awaiting a measured endpoint.</p>"
    score = read(source / "score.json")
    order = " → ".join(object_names(score, "order_from_Matts_left"))
    return (
        f"<p><strong>Measured row from Matt’s left</strong> {escape(order)}</p><p>"
        + links(
            [
                link(source / "score.json", "Measured endpoint"),
                link(source / "generated.py", "Executed Franka program"),
            ]
        )
        + "</p>"
        + film(source, "Robot execution")
        + model_turn(source / "controller", "What the controller saw and wrote", threads)
    )


def book_context(threads):
    folder = BOOKS / "routine/visit-2"
    packet = read(folder / "review/input.json")
    audit = read(folder / "review/reply.json")
    incoming = packet["context"]["previous_note"]
    return f"""<section id="books"><h2>Why the book note kept saying “right”</h2>
<p>Matt faces the arm across the shelf. After he exchanged the books, the marked books were on the right of the robot’s image and on Matt’s left. The next controller explicitly interpreted “right” as the person’s right. All seven books were supported after its placement.</p>
<p>All four subsequent book corrections triggered a rewrite. The writer received the prior note and images of Matt’s exchanges. Its prompt said “If a prior note is supplied, revise that same note given the new evidence.” On the visit below it added both group sizes and expressed uncertainty about their internal order. The new note still used “right” without naming the viewpoint. The prior controller’s explanation of its choice was absent from the writer’s input. In the four-task study the reviewer also received the actual program and the controller’s account.</p>
<div class="notes"><div><h3>Note before the correction</h3><blockquote>{escape(incoming)}</blockquote></div>
<div><h3>Note after the correction</h3><blockquote>{escape(audit["note"])}</blockquote></div></div>
{film(folder / "feedback", "Matt’s direct exchanges")}
{model_turn(folder / "attempt/controller", "Original book controller", threads)}
{model_turn(folder / "review", "Book correction review", threads)}</section>"""


def task_section(directory, title, threads):
    key = directory.name
    before, after = directory / "note-before.md", directory / "note-after.md"
    choices = [s for s in LABELS if (directory / s).is_dir()]
    commands = [
        read(trial_origin(directory / s) / "score.json")["command"]
        for s in choices
        if (trial_origin(directory / s) / "score.json").is_file()
    ]
    summary = []
    trials = []
    for cond in choices:
        path = directory / cond
        score_path = trial_origin(path) / "score.json"
        grade_text = grade(read(score_path) if score_path.is_file() else None)
        summary.append(f"<tr><th>{escape(LABELS[cond])}</th><td>{grade_text}</td></tr>")
        focused = (
            f'<a href="{directory.name}-{cond}.html">Open this trial on its own</a>'
            if score_path.is_file()
            else ""
        )
        trials.append(
            f'<details class="trial"><summary>{escape(LABELS[cond])} · {grade_text}</summary>{focused}{transcript(path, threads)}</details>'
        )
    notes = ""
    if before.is_file():
        notes += f"<div><h3>Incoming note</h3><blockquote>{escape(before.read_text().strip() or 'Empty memory.')}</blockquote></div>"
    if after.is_file():
        note_text = after.read_text().strip()
        label = "Note after the visit"
        if before.is_file() and before.read_text().strip() == note_text:
            label += " · unchanged"
        notes += f"<div><h3>{label}</h3><blockquote>{escape(note_text or 'Empty memory.')}</blockquote></div>"
    note_files = links(
        [
            link(before, "Incoming Markdown"),
            link(after, "Outgoing Markdown"),
            link(directory / "encounter.json", "Physical feedback record"),
        ]
    )
    feedback = film(directory / "feedback", "Matt’s physical feedback")
    primary = directory / ("final-note" if key == "05-shared" else "encounter")
    stage = primary / "cycles/start.jpg"
    camera = primary / "before/agent.jpg"
    display = stage if stage.is_file() else camera
    still = (
        f'<figure><a href="{url(display)}"><img loading="lazy" style="width:min(100%,40rem)" src="{url(display)}" alt="Starting arrangement for {escape(title)}"></a>'
        f"<figcaption>Starting arrangement · {'Cycles review' if display == stage else 'Astra’s oblique input'}</figcaption>"
        f"<small>{link(camera, 'Camera input at the command')}</small></figure>"
        if display.is_file()
        else ""
    )
    event = directory / "encounter.json"
    reaction = ""
    if event.is_file():
        info = read(event)
        before_score = info["before"]
        wanted = ", ".join(object_names(before_score, "target"))
        before_order = " → ".join(object_names(before_score, "order_from_Matts_left"))
        final = " → ".join(
            object_names(dict(before_score, **info["after"]), "order_from_Matts_left")
        )
        receipt = directory / "feedback/images-receipt.json"
        pairs = (
            len(read(receipt)["motions"]) // 3
            if receipt.exists() and info["feedback_type"] == "direct-exchange"
            else None
        )
        if info["feedback_type"] == "inspect-and-return":
            what = "Matt inspected one of the in-use items and returned it to the same place."
        else:
            what = (
                f"Matt made {pairs} direct exchange{'s' if pairs != 1 else ''}."
                if pairs
                else "Matt exchanged items across the shelf."
            )
        reaction = f"<p><strong>Visual guidance</strong> {what} The in-use items were {escape(wanted)}.</p><p>Before, read from Matt’s left — {escape(before_order)}.<br>After — {escape(final)}.</p>"
    return f"""<section id="{key}"><h2>{escape(title)}</h2>
<p class="command">{escape(commands[0]) if commands else ""}</p><p>{escape(CUES[key])}</p>{still}
<table><thead><tr><th>Policy condition</th><th>Matt’s preference</th></tr></thead><tbody>{"".join(summary)}</tbody></table>
{reaction}<div class="notes">{notes}</div><p>{note_files}</p>
{feedback}{model_turn(directory / "review", "What the note writer saw and wrote", threads)}
{"".join(trials)}</section>"""


def dashboard():
    rows = []
    for key, title in list(TASKS.items())[:4]:
        cells = []
        for cond in (
            "empty",
            "books-only",
            "encounter",
            "after-guidance",
            "new-layout",
            "new-layout-empty",
        ):
            path = trial_origin(ROOT / key / cond) / "score.json"
            cells.append(grade(read(path) if path.is_file() else None))
        rows.append(
            f'<tr><th><a href="#{key}">{escape(title)}</a></th>'
            + "".join(f"<td>{escape(v)}</td>" for v in cells)
            + "</tr>"
        )
    return (
        """<section><h2>What happened on each physical test?</h2>
<p>The first four columns compare the same starting scene. The last two compare a second layout. “Matched” requires a complete, released row in Matt’s preferred order. Each cell is a single run; an identical input may point back to an earlier run.</p>
<div style="overflow-x:auto"><table><thead><tr><th>Task</th><th>Empty</th><th>Books alone</th><th>Before this task’s feedback</th><th>After this task’s feedback</th><th>New layout, learned</th><th>New layout, empty</th></tr></thead><tbody>"""
        + "".join(rows)
        + "</tbody></table></div></section>"
    )


def diagnostics(threads):
    base = ROOT / "diagnostics"
    parts = []
    records = ROOT / "01-records"
    if (records / "other-album-empty/score.json").is_file():
        parts.append(
            "<h3>Does the record note travel with a different album?</h3><p>The two registered layouts happened to play Night Train. This additional layout plays High Tide.</p>"
        )
    for cond, label in [
        ("other-album-empty", "Empty memory"),
        ("other-album-after-records", "After records"),
        ("other-album-final", "Final note"),
    ]:
        path = records / cond
        score = trial_origin(path) / "score.json"
        if score.is_file():
            parts.append(
                f"<details><summary>Different album · {label} · {grade(read(score))}</summary>{transcript(path, threads)}</details>"
            )
    if (base / "folder-command/summary.json").is_file():
        parts.append(
            "<h3>What did “file the project folders” mean?</h3><p>The empty controller moved only the two folders with worksheets. With “File all six folders” on the same images, all four generated programs filed the complete set. On both layouts the learned-note controller matched Matt and empty memory missed.</p>"
            + links(
                [
                    link(base / "folder-command/summary.json", "Wording results"),
                    link(base / "folder-command/plan.json", "Diagnostic design"),
                ]
            )
        )
    for score in sorted(base.glob("**/score.json")):
        folder = score.parent
        if (
            "pre-calibration-round-pots" in folder.parts
            or not (folder / "controller/reply.json").is_file()
        ):
            continue
        value = read(score)
        parts.append(
            f"<details><summary>{escape(str(folder.relative_to(base)))} · {grade(value)}</summary>{transcript(folder, threads)}</details>"
        )
    paint = ROOT / "04-paints"
    if (base / "paint-prefixes.md").is_file():
        rows, trials = [], []
        for label, cells in [
            ("After records", ("books-and-records", "paint-after-records-reserved")),
            ("After folders", ("paint-after-folders-teach", "paint-after-folders-reserved")),
            ("After seeds", ("encounter", "paint-after-seeds-reserved")),
            ("After paint guidance", ("after-guidance", "new-layout")),
        ]:
            result = []
            for cond in cells:
                path = paint / cond
                sp = trial_origin(path) / "score.json"
                result.append(grade(read(sp) if sp.is_file() else None))
                if sp.is_file() and cond.startswith("paint-after"):
                    trials.append(
                        f"<details><summary>{escape(label)}, layout {read(sp)['seed']} · {result[-1]}</summary>{transcript(path, threads)}</details>"
                    )
            rows.append(
                f"<tr><th>{escape(label)}</th><td>{result[0]}</td><td>{result[1]}</td></tr>"
            )
        parts += [
            "<h3>Which note first changed how Astra put paint away?</h3><p>The extra cells were chosen after seeing the first paint match. Only the last row uses paint feedback. Each cell is one fresh policy or explicitly reused original execution.</p>",
            link(base / "paint-prefixes.md", "Paint comparison design"),
            "<table><thead><tr><th>Memory checkpoint</th><th>Original layout</th><th>Changed layout</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>",
            *trials,
        ]
    excluded = base / "pre-calibration-round-pots/score.json"
    if excluded.is_file():
        parts.append(
            f"<p>The early round paint-pot fixture was replaced during mechanical calibration. Its attempt is excluded from the four-task sequence. {link(excluded, 'Original excluded score')}</p>"
        )
    return (
        (f'<section id="diagnostics"><h2>Additional checks</h2>{"".join(parts)}</section>')
        if parts
        else ""
    )


def generate():
    ROOT.mkdir(parents=True, exist_ok=True)
    threads = {}
    source = book_context(threads)
    prior_turns = set(threads)
    sections = [task_section(ROOT / path, name, threads) for path, name in TASKS.items()]
    extra = diagnostics(threads)
    notes = ROOT / "report-findings.json"
    findings = ""
    if notes.is_file():
        data = read(notes)
        findings = (
            "<section><h2>What the notes learned</h2>"
            + "".join(f"<p>{escape(s)}</p>" for s in data)
            + "</section>"
        )
    nav = '<a href="#books">Earlier book correction</a>' + "".join(
        f'<a href="#{path}">{escape(name)}</a>' for path, name in TASKS.items()
    )
    if extra:
        nav += '<a href="#diagnostics">Additional checks</a>'
    bs = (BOOKS / "source/note.md").read_text().strip()
    css = """*{box-sizing:border-box}body{max-width:68rem;margin:auto;padding:2rem 1.3rem 4rem;color:#26352e;background:#fcfbf7;font:17px/1.55 system-ui}h1,h2{letter-spacing:-.04em;line-height:1.14}h1{font-size:clamp(2rem,5vw,3.7rem);max-width:18ch}h2{font-size:2rem}h3{font-size:1rem}nav{display:flex;flex-wrap:wrap;gap:.5rem 1.25rem;border-block:1px solid #b4c4b9;padding:.85rem 0}a{color:#066044}section{margin-top:3.5rem;scroll-margin:1rem}table{border-collapse:collapse;width:100%;max-width:48rem}td,th{text-align:left;border-bottom:1px solid #c8d3cc;padding:.45rem}tbody th{font-weight:450}summary{cursor:pointer;color:#1b5747;font-weight:600}details{padding:.75rem 0}details.trial{border-bottom:1px solid #d0dad1}details details{margin:0 1rem}pre,blockquote{background:#eef2ed;padding:.8rem 1rem;white-space:pre-wrap;overflow-wrap:anywhere;margin:.5rem 0}.notes{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,21rem),1fr));gap:1rem}.frames{display:flex;flex-wrap:wrap;gap:.45rem}.frames a{width:8rem;max-width:30%;display:grid;font-size:.8rem}.frames img{width:100%;height:auto}figure{margin:1.2rem 0}figcaption{font-weight:600}video{width:min(100%,48rem);display:block;background:#222}.command{font-size:1.28rem}small{display:block}"""
    n = len(set(threads) - prior_turns)
    files = links(
        [
            link(ROOT / "plan.md", "Protocol"),
            link(ROOT / "plan.json", "Frozen design"),
            link(ROOT / "summary.json", "Measured outcomes"),
            link(ROOT / "comparisons.json", "Matched comparisons"),
            link(ROOT / "verification.json", "Physical checks"),
            link(ROOT / "provenance.json", "Software, assets and run provenance"),
        ]
    )
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Learning a personal ordering preference</title><style>{css}</style>
<h1>Learning a personal ordering preference</h1><p>Starting from the first book correction, can Astra learn which household items Matt wants on his left as he shows it more examples?</p><nav>{nav}</nav>
<p>Each new task begins with a fresh controller using the last note. Matt has the opportunity to guide it through physical interaction. A separate reviewer sees the evidence and writes the next note. The outcome is measured from the released objects. The test of transfer is the first attempt on the next activity, before that activity has supplied feedback.</p>
<p><strong>Starting memory</strong></p><blockquote>{escape(bs)}</blockquote><p>{link(BOOKS / "source/note.md", "Original book file")} · {n} verified model turns linked in this study. {files}</p>
{dashboard()}{findings}{source}{"".join(sections)}{extra}
<script>for(const clip of document.querySelectorAll('video[data-native]')){{clip.addEventListener('loadedmetadata',()=>{{clip.playbackRate=clip.duration>20?6:1}},{{once:true}});}}</script></html>"""
    script = html[html.rindex("<script>") :]
    for key, title in TASKS.items():
        directory = ROOT / key
        for cond, label in LABELS.items():
            folder = directory / cond
            origin = trial_origin(folder)
            score = origin / "score.json"
            if not score.is_file():
                continue
            data = read(score)
            heading = f"{title} · {label}"
            contents = transcript(origin, threads)
            if folder != origin:
                contents = transcript(folder, threads) + contents
            if cond == "encounter":
                note = directory / "note-after.md"
                contents += film(directory / "feedback", "Matt’s physical guidance") + model_turn(
                    directory / "review", "Review and note", threads
                )
                if note.is_file():
                    contents += f"<h3>Outgoing note</h3><blockquote>{escape(note.read_text().strip())}</blockquote>"
            incoming = data["received_note"] or "Empty memory."
            focused = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(heading)}</title><style>{css}</style><p><a href="index.html#{key}">All {escape(title.lower())} evidence</a> · <a href="index.html">Complete study</a></p><h1>{escape(title)}</h1><h2>{escape(label)}</h2><p>{escape(data["command"])} · {grade(data)}</p><h3>Incoming note</h3><blockquote>{escape(incoming)}</blockquote>{contents}{script}'
            (ROOT / f"{key}-{cond}.html").write_text(focused)
    out = ROOT / "index.html"
    temp = out.with_suffix(".part")
    temp.write_text(html)
    temp.replace(out)


def package():
    out = ROOT / "index.html"
    archive = ROOT.with_name("ordering-curriculum-report.zip")
    files = {out}
    pages = [out]
    while pages:
        page = pages.pop()
        parser = Links()
        parser.feed(page.read_text())
        for raw in parser.urls:
            parsed = urlsplit(raw)
            if not parsed.path:
                continue
            if parsed.scheme or parsed.netloc:
                raise ValueError(f"Report link points outside its offline archive: {raw}")
            target = Path(posixpath.normpath(str(page.parent / unquote(parsed.path))))
            if not target.resolve().is_relative_to(Path.cwd()) or not target.is_file():
                raise ValueError(f"Broken report link: {raw}")
            if target not in files and target.suffix == ".html":
                pages.append(target)
            files.add(target)
    temp = archive.with_suffix(".part")
    with ZipFile(temp, "w") as z:
        z.writestr(
            "Open report.html",
            f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={out}"><a href="{out}">Open the four-task report</a>',
        )
        for p in sorted(files):
            z.write(
                p,
                str(p),
                compress_type=ZIP_STORED
                if p.suffix.lower() in (".jpg", ".png", ".mp4")
                else ZIP_DEFLATED,
            )
    with ZipFile(temp) as z:
        if damaged := z.testzip():
            raise ValueError(f"Report archive failed CRC: {damaged}")
        if hashlib.sha256(z.read(str(out))).digest() != hashlib.sha256(out.read_bytes()).digest():
            raise ValueError("Packaged report differs from its source")
    temp.replace(archive)
    print(
        f"{archive} · {len(files)} linked artifacts · {archive.stat().st_size / (1024**2):.1f} MiB"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    generate()
    if args.package:
        package()
