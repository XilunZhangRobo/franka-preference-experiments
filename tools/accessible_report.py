"""Build the offline review of the accessible manipulation study from its trial archives."""

import argparse
import hashlib
import json
import re
import shutil
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

if __package__:
    from .accessible_films import FILM_FILES, matches_view, saved_view, validate_film
    from .check_accessible_report import portable_files
    from .render_study_films import films as film_plan
else:
    from accessible_films import FILM_FILES, matches_view, saved_view, validate_film
    from check_accessible_report import portable_files
    from render_study_films import films as film_plan

BASE = Path(__file__).resolve().parents[1] / "runs"
SHELF = BASE / "accessible_shelf"
FABRIC = BASE / "accessible_fabric"
GAME = BASE / "accessible-game" / "code"
CSS = """
*{box-sizing:border-box}body{margin:0;background:#f7f5ef;color:#242c29;font:17px/1.55 system-ui,sans-serif}
main{max-width:1050px;padding:32px clamp(18px,5vw,70px) 72px;margin:auto}
nav{display:flex;gap:1em;flex-wrap:wrap;padding:12px 0;border-bottom:1px solid #b9c5bb}
h1,h2,h3{line-height:1.2}h1{font-size:clamp(30px,5vw,49px);font-weight:650;letter-spacing:-.035em}
h2{margin-top:1.7em}a{color:#215b4c;text-underline-offset:.18em}p{max-width:78ch}
blockquote{border-left:3px solid #a97944;margin:1em 0;padding:.3em 1em;white-space:pre-line}
video,img{max-width:100%;height:auto}video{width:100%;background:#222;display:block}
figure{margin:1.3em 0}figcaption,small{font-size:14px;color:#45554e;margin:.35em 0}
td,th{text-align:left;padding:.55em .8em;border-bottom:1px solid #cbd4cd}table{border-collapse:collapse}
pre{background:#efeee7;padding:1em;white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px}
details{margin:1em 0}summary{cursor:pointer;color:#215b4c}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1.3em}.cards a{display:block}.cards img{width:100%;height:auto}
"""


def data(path):
    return json.loads(path.read_text())


def link(url, label):
    return f'<a href="{escape(str(url), quote=True)}">{escape(label)}</a>'


def code(value):
    if not isinstance(value, str):
        value = json.dumps(value, indent=2, ensure_ascii=False)
    return f"<pre>{escape(value)}</pre>"


def write_page(out, name, title, body):
    nav = " ".join(
        link(k + ".html", v)
        for k, v in (
            ("index", "Overview"),
            ("shelf", "Shelving"),
            ("fabric", "Samples"),
            ("game", "Game"),
            ("coffee", "Coffee"),
            ("jars", "Jars"),
        )
    )
    (out / f"{name}.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{CSS}</style><main><nav>{nav}</nav>"
        f"<h1>{escape(title)}</h1>{body}</main></html>"
    )


def asset(out, path):
    raw = path.read_bytes()
    dest = Path("evidence") / (hashlib.sha256(raw).hexdigest() + path.suffix.lower())
    (out / dest).parent.mkdir(exist_ok=True)
    if not (out / dest).exists():
        (out / dest).write_bytes(raw)
    return dest.as_posix()


def video(url, caption, poster=""):
    cover = f' poster="{escape(poster)}"' if poster else ""
    return (
        f'<figure><video controls playsinline preload="none"{cover} src="{escape(url)}"></video>'
        f"<figcaption>{escape(caption)}</figcaption></figure>"
    )


def film(out, slug, caption):
    meta = data(out / "films" / slug / "render.json")
    directory = f"films/{slug}"
    speed = "real time" if meta["playback_speed"] == 1 else "6× speed"
    camera = "presentation" if meta.get("review_camera_override") else meta["camera"]
    timing = f"Cycles · {camera} camera · {speed} · simulation {meta['source_start_seconds']:.1f}–{meta['source_end_seconds']:.1f} s."
    if saved_view(meta) in {"book-shelf", "record-shelf"}:
        timing += " Matt’s left is on the right side of this image."
    stills = (
        link(f"{directory}/start.jpg", "Starting arrangement")
        + " · "
        + link(f"{directory}/end.jpg", "Final arrangement")
    )
    return (
        video(f"{directory}/review.mp4", f"{caption} {timing}", f"{directory}/start.jpg")
        + f"<p><small>{stills}</small></p>"
    )


def shelf_roots():
    return sorted((SHELF / "trials").iterdir()) + sorted(
        (SHELF / "title-detail-diagnostic").iterdir()
    )


def game_roots():
    return sorted(f for f in GAME.iterdir() if f.is_dir() and (f / "result.json").exists())


def trial_slug(group, folder, edition=""):
    detail = "detail-" if folder.parent.name == "title-detail-diagnostic" else ""
    return f"{group}-{edition}{detail}{folder.name}"


def study_manifest(family):
    path = BASE / f"accessible-{family}" / "manifest.json"
    study = data(path)
    episodes = study["episodes"]
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"{path}: no trials")
    slugs = []
    for row in episodes:
        slug = row["slug"]
        required = ("title", "command", "outcome", "source_dir", "poses", "factory", "camera")
        if not re.fullmatch(f"{family}-[a-z0-9-]+", slug) or not all(row.get(k) for k in required):
            raise ValueError(f"{path}: incomplete episode {slug}")
        if not isinstance(row["args"], list) or "seed" not in row:
            raise ValueError(f"{path}: missing factory arguments or seed for {slug}")
        slugs.append(slug)
    if len(set(slugs)) != len(slugs) or not set(study.get("overview_slugs", [])) <= set(slugs):
        raise ValueError(f"{path}: duplicate or unknown film slugs")
    primary = {r["slug"] for r in episodes if not r.get("feedback_for")}
    if not primary or any(
        r["feedback_for"] not in primary for r in episodes if r.get("feedback_for")
    ):
        raise ValueError(f"{path}: feedback must identify an existing trial")
    return study


def checkout_path(value):
    path = Path(value)
    return path if path.is_absolute() else BASE.parent / path


def stage_film(cache, destination):
    if cache.resolve() == destination.resolve():
        return
    destination.mkdir(parents=True, exist_ok=True)
    for name in FILM_FILES:
        source = cache / name
        target = destination / name
        if target.exists() and target.samefile(source):
            continue
        with NamedTemporaryFile(dir=destination, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            shutil.copyfile(source, temp)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)


def check_sources(out, studies, cache=None):
    """Bind each presentation page to its own actual recording before publishing HTML."""
    sources = {}
    for group, folders, edition in [
        ("shelf", shelf_roots(), ""),
        ("game", game_roots(), ""),
        ("fabric", (FABRIC / "trials").iterdir(), ""),
        ("fabric", (FABRIC / "loose-covers/trials").iterdir(), "prior-"),
        ("fabric", (FABRIC / "adjusted-motor/trials").iterdir(), "adjusted-"),
    ]:
        for f in folders:
            slug = trial_slug(group, f, edition)
            sources[slug] = f / "poses.npz"
            if (f / "feedback/execution.mp4").is_file():
                sources[slug + "-feedback"] = f / "feedback/poses.npz"
    sources["fabric-response"] = FABRIC / "trials/teach-empty/poses.npz"
    sources["label-covers"] = FABRIC / "loose-covers/episode/poses.npz"
    for study in studies.values():
        for row in study["episodes"]:
            sources[row["slug"]] = checkout_path(row["poses"])
    pages = {slug: slug.removesuffix("-feedback") + ".html" for slug in sources}
    for name in ("label-covers", "fabric-response"):
        pages[name] = "fabric.html"
    for study in studies.values():
        for row in study["episodes"]:
            pages[row["slug"]] = (row.get("feedback_for") or row["slug"]) + ".html"
    entries = {}
    new_episodes = {r["slug"]: r for study in studies.values() for r in study["episodes"]}
    cache = cache or out / "films"
    plan = {job.slug: job for job in film_plan()}
    if set(plan) != set(sources):
        raise ValueError(
            f"Report and render plan have different episodes: {sorted(set(plan) ^ set(sources))}"
        )
    for slug, source in sorted(sources.items()):
        job = plan[slug]
        if job.poses.resolve() != source.resolve():
            raise ValueError(f"{slug}: render plan and report use different trajectories")
        folder = cache / slug
        meta = validate_film(folder, source, (job.start, job.end))
        if (
            meta["camera"] != job.camera
            or meta["seed"] != job.seed
            or meta["scene"] != job.kind
            or meta.get("case") != job.case
            or not matches_view(meta, job.kind, job.camera)
        ):
            raise ValueError(f"{slug}: renderer did not use planned camera, seed or factory")
        episode = new_episodes.get(slug)
        if episode and (
            meta["camera"] != episode["camera"]
            or meta["seed"] != episode["seed"]
            or meta["source_archive_sha256"] != episode["pose_sha256"]
        ):
            raise ValueError(f"{slug}: render differs from archived episode seed, camera or poses")
        original = Path(meta["simulator_source"])
        if not original.is_absolute():
            original = BASE.parent / original
        if original.resolve() != source.resolve():
            raise ValueError(f"{slug}: renderer identified a different source trial")
        entries[slug] = dict(
            poses=asset(out, source), page=pages[slug], interval=[job.start, job.end]
        )
    for slug in sorted(sources):
        stage_film(cache / slug, out / "films" / slug)
    (out / "film-sources.json").write_text(json.dumps(entries, indent=2) + "\n")


def exchanges(out, folder, additional=None):
    sections = []
    additional = {p.resolve(): role for p, role in (additional or {}).items()}
    packets = {p.resolve() for p in folder.rglob("request.json")} | set(additional)
    for p in sorted(packets):
        request = data(p)
        if not {"instruction", "context", "images"} <= request.keys():
            continue
        shown = []
        for item in request["images"]:
            frame = p.parent / item["file"]
            if hashlib.sha256(frame.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Changed model input at {frame}")
            shown.append(link(asset(out, frame), f"Frame {len(shown) + 1}"))
        replies = [f for f in sorted(p.parent.glob("attempt-*/reply.txt")) if f.stat().st_size]
        role = additional.get(p)
        if role is None:
            role = p.relative_to(folder.resolve()).parts[0]
        body = (
            code(request["instruction"])
            + code(request["context"])
            + " · ".join(shown)
            + "".join(code(r.read_text()) for r in replies)
        )
        sections.append(
            f"<details><summary>{escape(role)} · {len(shown)} input images</summary>{body}</details>"
        )
    return "".join(sections)


STAGES = {
    "motor": "Motor checks",
    "teaching": "Teaching attempt and correction",
    "recall": "Same-scene recall",
    "transfer": "Held-out transfer",
    "negative-control": "Negative controls",
    "diagnostic": "Separate diagnostic",
}


def stage_for(group, key, detail=False):
    if detail:
        return "diagnostic"
    if key.startswith("motor"):
        return "motor"
    if key.startswith("recall") or (group == "shelf" and key == "books-203-matched"):
        return "recall"
    if key.startswith("teach") or key == "books-203-teach":
        return "teaching"
    if key.startswith(("exception", "finished", "shared")):
        return "negative-control"
    return "transfer"


def row_label(row):
    return link(row["slug"] + ".html", row["title"]) if row["slug"] else escape(row["title"])


def groups(rows):
    body = ""
    for stage, title in STAGES.items():
        part = [r for r in rows if r["stage"] == stage]
        if not part:
            continue
        body += f'<h3 id="{stage}">{title}</h3><table><thead><tr><th>Trial and evidence</th><th>Executed outcome</th></tr></thead><tbody>'
        for r in part:
            body += "<tr><td>" + row_label(r) + "</td><td>" + escape(r["outcome"]) + "</td></tr>"
        body += "</tbody></table>"
    return body


def executive_table(studies):
    summaries = {
        "shelf": (
            "Books and records",
            {
                "recall": "All seven books were shelved, but the bookmarked group went to Matt’s right. The note’s “right” had no named viewpoint.",
                "transfer": "Both note runs and both empty runs identified the played jacket and kept source order.",
                "negative-control": "Both missed the shared shelf’s A–Z order. One title-closeup diagnostic succeeded.",
            },
        ),
        "fabric": (
            "Fabric samples",
            {
                "recall": "The slide note changed the placement and covered all three labels. Sliding also brought the options closer.",
                "transfer": "On paper finishes the slide note covered the names. Empty memory left them visible.",
                "negative-control": "Both exposed order numbers when asked. The separate loose-cover note also left comparison names visible.",
            },
        ),
        "game": (
            "Game cleanup",
            {
                "recall": "One loaded-board carry kept both boats in place. The teaching attempt had packed them separately.",
                "transfer": "The note preserved the board on the dinner request. Empty memory packed the boats.",
                "negative-control": "After “We finished the game,” the note still preserved the board. Empty memory packed it.",
            },
        ),
    }
    for family, title in [("coffee", "Coffee and artwork"), ("jars", "Labeling jars")]:
        summaries[family] = (title, studies[family]["executive"])
    teaching = {
        "shelf": "Matt moved the bookmarked books together to his own left after Astra shelved them in source order.",
        "fabric": "Matt slid the displayed samples toward his seat, covering their printed bands.",
        "game": "Matt returned the two boats to the positions they had occupied on the board.",
        "coffee": "On the repaired teaching setup, the cup already cleared the photo. The reviewer had no correction from which to learn a note.",
        "jars": "Matt twice picked up the first labeled jar and put it back after Astra had labeled the second.",
    }
    table = "<h2>Results across the five experiments</h2><div style='overflow-x:auto'><table><thead><tr><th>Experiment</th><th>Teaching observation</th><th>Same-scene recall</th><th>Held-out transfer</th><th>Negative control</th></tr></thead><tbody>"
    for family, (title, row) in summaries.items():
        table += (
            "<tr><th>"
            + link(family + ".html", title)
            + "</th><td>"
            + escape(teaching[family])
            + "</td>"
        )
        for k in ("recall", "transfer", "negative-control"):
            table += "<td>" + escape(row[k]) + "</td>"
        table += "</tr>"
    return table + "</tbody></table></div>"


def stage_table(families):
    stages = ("teaching", "recall", "transfer", "negative-control")
    table = (
        "<div style='overflow-x:auto'><table><thead><tr><th>Experiment</th>"
        + "".join("<th>" + STAGES[s] + "</th>" for s in stages)
        + "</tr></thead><tbody>"
    )
    for family, title, rows in families:
        table += "<tr><th>" + link(family + ".html", title) + "</th>"
        for stage in stages:
            selected = [r for r in rows if r["stage"] == stage]
            if not selected:
                raise ValueError(f"{family}: missing {stage} evidence")
            table += (
                "<td>"
                + "<br>".join(row_label(r) + " · " + escape(r["outcome"]) for r in selected)
                + "</td>"
            )
        table += "</tr>"
    return table + "</tbody></table></div>"


def new_family(out, family, title, study):
    episodes = study["episodes"]
    by_slug = {row["slug"]: row for row in episodes}
    overview = study.get("overview_slugs") or [episodes[0]["slug"]]
    body = "<p>" + escape(study["description"]) + "</p>"
    body += "<h2>What happened</h2><p>" + escape(study["results"]) + "</p>"
    for slug in overview:
        body += film(out, slug, by_slug[slug]["title"])
    if study.get("visual_audit"):
        reviewer = study["visual_audit"]
        body += "<h2>What the reviewer saw</h2>"
        for key in ("observation", "interpretation"):
            if reviewer.get(key):
                body += "<p>" + escape(reviewer[key]) + "</p>"
    if study.get("note"):
        body += (
            "<h2>What the reviewer saved</h2><blockquote>" + escape(study["note"]) + "</blockquote>"
        )
    diag = study.get("timing_diagnostic")
    if diag:
        body += (
            "<h2>Earlier inspection timing</h2><p>In a separate replay of the same robot program, Matt lifted the first finished jar before the next loose seal was picked up. A fresh reviewer wrote the following note.</p><blockquote>"
            + escape(diag["note"])
            + "</blockquote><p>"
            + link(
                "jars-timing-teaching.html",
                "Watch the earlier demonstration and inspect its camera exchange",
            )
            + "</p>"
        )
    body += "<h2>Individual trials</h2>"
    for row in episodes:
        if row.get("feedback_for"):
            continue
        slug = row["slug"]
        trial = (
            "<p>"
            + link(family + ".html", "Back to this experiment")
            + "</p><blockquote>"
            + escape(row["command"])
            + "</blockquote>"
        )
        for part in [row, *[r for r in episodes if r.get("feedback_for") == slug]]:
            trial += film(out, part["slug"], part.get("description") or part["title"])
            trial += "<p>" + escape(part["outcome"]) + "</p>"
            if part.get("note"):
                trial += "<blockquote>" + escape(part["note"]) + "</blockquote>"
            folder = checkout_path(part["source_dir"])
            if (folder / "execution.mp4").exists():
                trial += (
                    "<p>"
                    + link(
                        asset(out, folder / "execution.mp4"),
                        "Download the original MuJoCo recording",
                    )
                    + "</p>"
                )
            extra = {}
            if part.get("request"):
                extra[checkout_path(part["request"])] = (
                    "Original controller for this replay"
                    if not checkout_path(part["request"]).is_relative_to(folder)
                    else "Controller"
                )
            if part.get("audit_request"):
                extra[checkout_path(part["audit_request"])] = "Visual reviewer"
            trial += exchanges(out, folder, extra)
            for field, label in [("reply", "Archived response"), ("result", "Physical result")]:
                if part.get(field):
                    trial += "<p>" + link(asset(out, checkout_path(part[field])), label) + "</p>"
            if part.get("score"):
                trial += (
                    "<details><summary>Measured outcome</summary>"
                    + code(part["score"])
                    + "</details>"
                )
        write_page(out, slug, row["title"], trial)
    rows = [r for r in episodes if not r.get("feedback_for")]
    if any(r.get("stage") not in STAGES for r in rows):
        raise ValueError(f"{family}: every trial needs a stage")
    for stage, reason in study.get("stage_status", {}).items():
        if stage not in STAGES or not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{family}: invalid stage explanation")
        rows.append(dict(stage=stage, title="Coverage", outcome=reason, slug=None))
    body += (
        "<p>"
        + link(
            asset(out, BASE / f"accessible-{family}" / "manifest.json"),
            "Download the episode manifest and comparison evidence",
        )
        + "</p>"
    )
    write_page(out, family, title, body + groups(rows))
    return rows


def trials(out, group, roots, edition="", overview_rows=None):
    rows = []
    for folder in roots:
        key = folder.name
        prefix = "detail-" if folder.parent.name == "title-detail-diagnostic" else ""
        score = data(folder / ("result.json" if group == "game" else "score.json"))
        if group == "game":
            command = score["command"]
            measured = score["score"]
            complete = measured["board_on_mat"] and (
                measured["both_stored"] or measured["arrangement_preserved"]
            )
            motor = key.startswith("motor")
            if motor:
                pads = data(GAME / "receipt.json")["trials"][key]["left_right_pads"]
                ordered_packing = {
                    "motor-11-empty": ["coral boat", "teal boat"],
                    "motor-23-empty": ["teal boat", "coral boat"],
                }
                matched = (
                    pads == ordered_packing[key]
                    if key in ordered_packing
                    else measured["arrangement_preserved"]
                )
            else:
                matched = (
                    measured["both_stored"]
                    if key.startswith("finished")
                    else measured["arrangement_preserved"]
                )
        else:
            if group == "shelf":
                context = data(folder / "controller/input.json")["context"]
            else:
                context = data(next((folder / "turn-01").glob("session/*/request.json")))["context"]
            command = context["command"]
            complete = score.get("completed", score.get("task_complete"))
            matched = score["preference_match"]
            motor = False
        outcome = "Completed" if complete else "Incomplete"
        outcome += " · " + (
            "motor instruction followed"
            if motor and matched
            else "matched"
            if matched
            else "missed"
            if complete
            else "unscored"
        )
        slug = trial_slug(group, folder, edition)
        if key.startswith("motor"):
            heading = "Motor control " + key.split("-")[1]
        else:
            heading = {
                "teach": "Teaching attempt",
                "recall": "Same-scene recall",
                "transfer": "Transfer",
                "finished": "Finished game",
                "books": "Books",
                "records": "Records",
                "shared": "Shared shelf",
                "exception": "Order numbers",
            }[key.split("-")[0]]
            if key.endswith("mask-note"):
                memory = "loose-cover note"
            elif key.endswith(("matched", "-note")):
                memory = "slide note" if group == "fabric" else "learned note"
            else:
                memory = "empty memory"
            heading += " · " + memory
            if key.split("-")[1].isdigit():
                heading += f" · layout {key.split('-')[1]}"
            if key == "books-203-matched":
                heading = "Same-scene recall · " + heading
            if prefix:
                heading = "Title close-up diagnostic · " + heading
        body = f"<p>{link(group + '.html', 'Back to this experiment')}</p><blockquote>{escape(command)}</blockquote><p>{escape(outcome)}</p>"
        body += film(out, slug, "Recorded trial execution.")
        body += (
            "<p>"
            + link(asset(out, folder / "execution.mp4"), "Download the original MuJoCo recording")
            + "</p>"
        )
        if (folder / "feedback/execution.mp4").exists():
            body += film(
                out,
                slug + "-feedback",
                "Matt restores the pieces from the actual teaching endpoint.",
            )
            body += (
                "<p>"
                + link(
                    asset(out, folder / "feedback/execution.mp4"),
                    "Download the original MuJoCo response",
                )
                + "</p>"
            )
        if key == "books-203-teach":
            body += (
                "<p>"
                + link(f"films/{slug}/review.mp4#t=14.9", "Jump to Matt’s book correction")
                + "</p>"
            )
        body += "<h2>Model exchange</h2>" + exchanges(out, folder)
        if key.startswith("teach") and group == "fabric":
            body += "<h3>Visual reviewer</h3>" + exchanges(out, FABRIC / "visual-audit")
        body += "<details><summary>Measured outcome</summary>" + code(score) + "</details>"
        write_page(out, slug, heading, body)
        stage = stage_for(group, key, bool(prefix))
        rows.append(dict(slug=slug, title=heading, outcome=outcome, stage=stage))
    if overview_rows is not None:
        overview_rows.extend(rows)
    return groups(rows)


def build(out, old=None, *, films=None):
    out.mkdir(parents=True, exist_ok=True)
    studies = {k: study_manifest(k) for k in ("coffee", "jars")}
    check_sources(out, studies, films)
    index_rows = {}
    for family, title in [
        ("coffee", "Coffee and the wedding photo"),
        ("jars", "Preparing labeled jars"),
    ]:
        index_rows[family] = (title, new_family(out, family, title, studies[family]))
    shelf_note = (SHELF / "trials/books-203-teach/learned-note.md").read_text()
    fabric_note = (FABRIC / "teaching-note.md").read_text()
    game_note = (GAME / "note.txt").read_text()
    sections = {
        "shelf": (
            "Books and records",
            "<p>“Shelve the books.” Seven upright, spine-out books start at separate pickup positions. Three have bookmarks. On the first attempt Astra moved all seven onto the rack and released them upright. Matt then moved the three marked books together to his own left.</p>"
            + film(
                out,
                "shelf-books-203-teach",
                "Matt begins regrouping the books at about 15 seconds in this film.",
            )
            + link(
                "films/shelf-books-203-teach/start.jpg",
                "Inspect the starting shelf and bookmarks at full resolution",
            )
            + "<h2>What the reviewer saved</h2><blockquote>"
            + escape(shelf_note)
            + "</blockquote>"
            + "<p>Matt grouped the bookmarked books at image right, his own left. The reviewer described “the right end” without naming a viewpoint. On another layout, the controller recognized the three tabs and grouped them on Matt’s right, the opposite end. Watching the rearrangement established a grouping. No one in the teaching encounter said what the bookmarks meant or established a general rule for recently used items.</p>"
            + "<h2>“Shelve the records.”</h2>"
            + film(
                out,
                "shelf-records-203-matched",
                "Matt returns the LP to its jacket and the robot shelves all six jackets on the same simulation clock.",
            )
            + link(
                "films/shelf-records-203-matched/start.jpg",
                "Inspect the shelf and turntable at full resolution",
            )
            + "<p>Across two layouts, all four record controllers described which jacket received the disc and shelved all six jackets upright. All four kept their source order. In both note runs Astra explicitly treated the note as specific to books. Neither played album ended up first on Matt’s left.</p>"
            + "<p>The original shared-shelf controls also missed the posted alphabetical order. One separate diagnostic supplied three close-ups and their orientation. The controller then read the six titles and shelved them alphabetically.</p>",
            shelf_roots(),
        ),
        "fabric": (
            "Comparing samples",
            "<p>“Set out three fabric samples on the counter so I can choose between them.” Six tabbed swatches sit on the table. Astra selected and placed three into a shallow display tray. Their name strips were visible. Matt slid each board farther underneath the rail, leaving the swatches visible and their names covered.</p>"
            + film(
                out,
                "fabric-teach-empty",
                "The teaching run shows the three swatches Astra placed and Matt’s response.",
            )
            + link(
                "films/fabric-teach-empty/start.jpg",
                "Inspect the starting samples at full resolution",
            )
            + film(
                out,
                "fabric-response",
                "Close view of Matt sliding the displayed boards.",
            )
            + "<h2>What the reviewer saved</h2><blockquote>"
            + escape(fabric_note)
            + "</blockquote>"
            + "<p>On new paper finishes, empty memory left all three names partly visible. With the note, Astra slid all three farther in and largely covered the names. The seated camera saw 9, 0 and 8 pixels of the three labels. Both controllers left the identifiers exposed when Matt wanted to copy order numbers. All five original robot runs physically presented three samples. In this tray, bringing the samples closer also conceals the labels. The outcome fits both explanations.</p>",
            sorted((FABRIC / "trials").iterdir()),
        ),
        "game": (
            "Putting a game away",
            "<p>“Put the game away.” Two chunky wooden boats rest on an illustrated board. Both boats and the board have a clear grasp. Four separate motor controls verified that Astra could store the boats individually or carry the loaded board intact. In the ordinary teaching attempt Astra put the boats onto separate pads and moved the board away.</p>"
            + film(out, "game-teach-83-empty", "Astra packs the boats separately.")
            + film(
                out,
                "game-teach-83-empty-feedback",
                "Matt returns both boats to their prior positions relative to the board.",
            )
            + "<h2>What the reviewer saved</h2><blockquote>"
            + escape(game_note)
            + "</blockquote>"
            + "<p>Teaching showed one restoration. Matt gave no example of how he packs a finished game. The reviewer inferred a preference to preserve the pieces whenever the board moves. On the dinner request, the controller with the note carried the loaded board, while the empty-memory controller packed the boats separately. A second request began “We finished the game.” That states what happened without telling the robot how to pack. The note controller still carried the loaded board and the empty-memory controller again packed the boats separately. All four moved the board onto the side mat. The inferred note did not capture the evaluator’s intended exception.</p>",
            game_roots(),
        ),
    }
    recall_receipt = BASE / "accessible-recall.json"
    traces = data(recall_receipt)
    recall_text = {
        "shelf": "On the original book layout, the fresh controller recognized the same three red tabs and placed them together on Matt’s right. It repeated the viewpoint error. All seven books remained upright on the rack.",
        "fabric": "On the original fabric scene, the written note led the fresh controller to slide all three samples to depth 38 mm. Matt’s seated camera saw 9, 0 and 8 label pixels. The comparison placement met the visibility criterion. Pulling the samples closer also hides the labels in this apparatus.",
        "game": "On the original board layout, the fresh controller with the note used one loaded-board carry. Both boats stayed aboard, with at most 6.2 mm of board-relative position change. The teaching controller had packed the boats separately.",
    }
    for key, (title, body, folders) in sections.items():
        trace = traces[key]
        if (
            not trace["same_command_and_interface"]
            or not trace["image_sha256"]
            or trace["teaching_thread"] == trace["recall_thread"]
        ):
            raise ValueError(f"{key}: invalid same-scene recall receipt")
        body += (
            "<h2>Same-scene recall</h2><p>"
            + escape(recall_text[key])
            + "</p><p>"
            + link(
                asset(out, recall_receipt),
                "Check the paired opening images, controller identity and frozen-note reference",
            )
            + "</p>"
        )
        if key == "fabric":
            probe = FABRIC / "loose-covers/episode"
            body += "<h2>Did Matt mean reach or labels?</h2><p>We placed loose blank covers in the scene at reset and replayed the original Astra placement program. This time Matt covered all three name strips in place and uncovered only the middle strip. The three samples moved less than 0.03 mm.</p>"
            body += film(
                out,
                "label-covers",
                "Matt covers the printed bands on the stationary samples and reveals the middle one.",
            )
            body += (
                "<blockquote>"
                + escape((probe / "visual-audit/note.md").read_text())
                + "</blockquote>"
            )
            body += (
                "<p>"
                + link(
                    asset(out, probe / "seated-sequence.jpg"),
                    "See the three observer-camera states side by side",
                )
                + "</p>"
            )
            body += exchanges(out, probe / "visual-audit")
            body += "<h3>Repositioning a displayed sample</h3><p>In the first follow-up a second grasp left one board elevated. That trial is excluded from preference inference. The revised transport can regrip a board already in its slot and adjust it at counter height. All 15 position changes in its physical check ended supported and released.</p>"
            body += "<details><summary>Earlier follow-up and physical failure</summary>"
            body += (
                trials(out, "fabric", sorted((FABRIC / "loose-covers/trials").iterdir()), "prior-")
                + "</details>"
            )
            body += "<h3>Fresh trials after the repair</h3><p>Three fresh controllers per request received identical opening images and either empty memory, the original slide note, or the loose-cover note. Comparison requires all three swatches displayed with at most 70 label pixels visible per swatch from Matt’s seat. The order-number control requires at least 800 visible label pixels per swatch. This measures exposure of the printed strip. Digit transcription was outside the test.</p>"
            body += trials(
                out, "fabric", sorted((FABRIC / "adjusted-motor/trials").iterdir()), "adjusted-"
            )
            body += "<p>All six fresh controllers completed the physical task. During comparison, empty memory and the loose-cover note both left all three names exposed. The original slide note largely covered all three. All three controllers exposed the numbers when asked to copy them. The clearer demonstration improved what the reviewer noticed, but its note described making labels easy to cover and reveal. It left open whether the names should start covered.</p>"
        rows = []
        write_page(
            out,
            key,
            title,
            body + "<h2>Individual trials</h2>" + trials(out, key, folders, overview_rows=rows),
        )
        index_rows[key] = (title, rows)
    cards = "".join(
        f'<div><a href="{k}.html"><img src="films/{pic}/start.jpg" alt="{escape(t)}"><strong>{escape(t)}</strong></a><p>{escape(desc)}</p></div>'
        for k, pic, t, desc in [
            (
                "shelf",
                "shelf-records-203-matched",
                "Books and records",
                "Every item stayed upright. The written book note failed to transfer to records.",
            ),
            (
                "fabric",
                "fabric-teach-empty",
                "Comparing samples",
                "The note changed the placement. Two physical effects explain the improvement.",
            ),
            (
                "game",
                "game-teach-83-empty-feedback",
                "Putting a game away",
                "The note preserved the layout on the dinner request and after the game was declared finished.",
            ),
            *[
                (
                    family,
                    (study.get("overview_slugs") or [study["episodes"][0]["slug"]])[0],
                    title,
                    study["description"],
                )
                for family, title in [
                    ("coffee", "Coffee and the wedding photo"),
                    ("jars", "Preparing labeled jars"),
                ]
                for study in [studies[family]]
            ],
        ]
    )
    write_page(
        out,
        "index",
        "What Astra learned from a physical correction",
        "<p>Five MuJoCo studies of book and record shelving, fabric comparison, game cleanup, coffee service and preparing labeled jars. A fresh Astra received an ordinary request and wrote a program using a calibrated grasp and transport operation. The scripted participant could respond to the attempt. A separate Astra reviewed the camera sequence and could write a note when the interaction supported one. The transfer comparison supplied that note directly to a fresh controller.</p>"
        + executive_table(studies)
        + f'<div class="cards">{cards}</div>'
        + "<h2>Teaching, recall and transfer</h2><p>Same-scene recall repeats the teaching setup and command with a fresh controller and the written note. Held-out trials change the setup or task. Negative controls test when the inferred preference should stop applying. The table reports the executed result before any human correction.</p>"
        + "<details><summary>Browse every teaching, recall, transfer and control result</summary>"
        + stage_table([(k, *index_rows[k]) for k in ("shelf", "fabric", "game", "coffee", "jars")])
        + "</details>"
        + "<h2>Reading the evidence</h2><p>Agent trials link their commands, model images, replies and simulator recordings. Calibration and replay pages identify their source. Every player shows a Cycles render of the recorded poses. Clips of up to 20 seconds play at real speed. Longer clips play at 6×. The original native views show exactly what the controller could see. The person’s response is scripted. The book and record props are reduced in scale to fit the Franka’s workspace. Task completion, visible behavior and the meaning attributed to that behavior are separate observations.</p>",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--films",
        type=Path,
        help="Completed Cycles film cache to copy into a clean report directory",
    )
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    build(args.output, args.previous, films=args.films)
    paths, _, _ = portable_files(args.output)
    if args.zip:
        with NamedTemporaryFile(dir=args.output.parent, suffix=".zip", delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=1) as z:
                for p in sorted(paths):
                    z.write(p, p.relative_to(args.output.resolve()))
            temp.replace(args.output.with_suffix(".zip"))
        finally:
            temp.unlink(missing_ok=True)
