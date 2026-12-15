"""Build the portable results, transcripts, camera inputs and per-trial film index."""

import shutil
from collections import Counter
from html import escape
from html.parser import HTMLParser
from itertools import product
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from tools.keepsake_films import DEST
from tools.keepsake_rollouts import LAYOUTS, METHODS, PROFILES, ROOT, TIERS
from visual_prefs.interaction_study import load, save, sha

NAMES = {
    "empty": "No history",
    "replay": "Visual replay",
    "incremental": "Incremental note",
    "full": "Note from full replay",
}
LEVEL = {
    "clear": "Familiar wedding print",
    "contrast": "Unfamiliar keepsake",
    "routine": "Unfamiliar keepsake after mixed activity",
}
PEOPLE = {"print": "Wedding exception / work first", "family": "Family keepsakes first"}


class LocalReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {"src", "href", "poster"} and value and not value.startswith("#"):
                self.paths.append(value.split("#")[0])


def package():
    """Verify every local link before distributing the self-contained report."""
    root = DEST.resolve()
    pages = sorted(root.rglob("*.html"))
    files = {root / "results.json", root / "films.json"}
    for path in pages:
        html = path.read_text()
        if "Review film pending." in html:
            raise ValueError(f"Missing a film in {path}")
        parser = LocalReferences()
        parser.feed(html)
        files.add(path)
        for value in parser.paths:
            linked = (path.parent / value).resolve()
            if not linked.is_relative_to(root) or not linked.is_file():
                raise ValueError(f"Unusable report link {value} in {path}")
            files.add(linked)
    # All large assets are already compressed. The archive has no network dependencies.
    archive = DEST.with_suffix(".zip")
    with ZipFile(archive.with_suffix(".zip.tmp"), "w", ZIP_STORED) as out:
        for path in sorted(files):
            out.write(path, Path(DEST.name) / path.relative_to(root))
    with ZipFile(archive.with_suffix(".zip.tmp")) as out:
        if out.testzip() is not None or len(out.namelist()) != len(files):
            raise ValueError("Invalid portable archive")
    archive.with_suffix(".zip.tmp").replace(archive)
    print(f"Validated {len(pages)} pages and packed {len(files)} files in {archive}")


def page(title, body):
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>*{{box-sizing:border-box}}body{{max-width:1060px;margin:auto;padding:28px clamp(16px,5vw,54px);font:17px/1.54 system-ui,sans-serif;background:#faf8f2;color:#26342f}}h1,h2,h3{{line-height:1.15;font-family:Georgia,serif}}h2{{margin-top:2em}}a{{color:#13594e}}nav a{{margin-right:18px}}article,details{{background:#fff;border:1px solid #d4d6c9;padding:12px 16px;margin:12px 0;border-radius:6px}}video{{width:100%;max-width:740px}}table{{border-collapse:collapse;font-size:.93em}}td,th{{border-bottom:1px solid #d5d9ce;padding:8px;text-align:left}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.86em}}summary{{cursor:pointer}}.shots img{{width:190px;max-width:45%;margin:3px}}small{{display:block;color:#56645f}}</style><h1>{escape(title)}</h1>{body}</html>"""


def video(src, poster, meta):
    return (
        f'<video controls preload="none" playsinline poster="{poster}" src="{src}"></video>'
        f"<small>Measured MuJoCo motion · Blender Cycles · {meta['playback_speed']:g}×</small>"
    )


def image_asset(file):
    dest = DEST / "images" / (sha(file) + file.suffix)
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        shutil.copyfile(file, dest)
    return "../images/" + dest.name


def transcript(folder):
    req = load(folder / "input.json")
    submitted = next(
        (
            p
            for p in sorted((folder / "session").glob("*/request.json"))
            if [im["sha256"] for im in load(p)["images"]] == req["hashes"]
        )
    )
    record = load(submitted)
    shots = []
    for ref in record["images"]:
        f = submitted.parent / ref["file"]
        if sha(f) != ref["sha256"]:
            raise ValueError(f)
        url = image_asset(f)
        shots.append(
            f'<a href="{url}"><img loading="lazy" alt="Camera input {len(shots) + 1}" src="{url}"></a>'
        )
    return (
        f"<details><summary>Exact instruction, context, and ordered camera inputs ({len(shots)})</summary>"
        f'<pre>{escape((submitted.parent / "prompt.txt").read_text())}</pre><div class="shots">'
        + "".join(shots)
        + "</div></details>"
    )


def main():
    films = load(DEST / "films.json")

    def film(folder, base="../"):
        key = films.get(folder.relative_to(ROOT).as_posix())
        if not key:
            return "<p>Review film pending.</p>"
        url = base + "films/" + key + "/"
        return video(
            url + "review.mp4", url + "start.jpg", load(DEST / "films" / key / "render.json")
        )

    pages = DEST / "trials"
    pages.mkdir(exist_ok=True)

    def make(path, name, content):
        (pages / (path + ".html")).write_text(
            page(name, '<nav><a href="../index.html">Study index</a></nav>' + content)
        )
        return f'<a href="trials/{path}.html">{escape(name)}</a>'

    response = load(ROOT / "writers/shared/reply.json")
    initial = Path("../outputs/robot-prefs/accessible-films/coffee-teach-85-empty")
    source = Path("runs/accessible-coffee/teach-85-empty/poses.npz")
    meta = load(initial / "render.json")
    if (
        sha(source) != meta["source_archive_sha256"]
        or sha(initial / "review.mp4") != meta["film_sha256"]
    ):
        raise ValueError("Unmatched first-encounter film")
    shared = DEST / "first-visit"
    shared.mkdir(exist_ok=True)
    for file in ("start.jpg", "review.mp4", "render.json"):
        shutil.copyfile(initial / file, shared / file)
    first = make(
        "first",
        "First visit · mug and wedding print",
        video("../first-visit/review.mp4", "../first-visit/start.jpg", meta)
        + f"<p>{escape(response['observation'])}</p><blockquote>{escape(response['note'])}</blockquote>"
        + transcript(ROOT / "writers/shared"),
    )
    history = [first]
    for visit in sorted((ROOT / "visits").glob("*/*/*/visit.json")):
        folder = visit.parent
        mode, profile, i = folder.relative_to(ROOT / "visits").parts
        text = film(folder)
        readback = ROOT / "readbacks" / mode / profile / i
        if (readback / "assessment.json").exists():
            text += (
                "<h2>Blind visual readback</h2><pre>"
                + escape((readback / "reply.json").read_text())
                + "</pre>"
            )
            text += (
                "<details><summary>Measured event windows and classification</summary><pre>"
                + escape((readback / "assessment.json").read_text())
                + "</pre></details>"
            )
            text += transcript(readback)
        if profile in PEOPLE:
            for method in ("incremental", "full"):
                folder = ROOT / "writers" / mode / profile / method / i
                if (folder / "note.md").exists():
                    text += (
                        f"<h2>{NAMES[method]}</h2><p>{escape(load(folder / 'reply.json')['observation'])}</p><blockquote>{escape((folder / 'note.md').read_text())}</blockquote>"
                        + transcript(folder)
                    )
        name = f"{mode} · {PEOPLE.get(profile, 'Ordinary handling only')} · visit {i}"
        history.append(make(f"visit-{mode}-{profile}-{i}", name, text))
    totals = Counter()
    rows = {}
    flips = {}
    capability = []
    stated = []
    for marker in [
        *(ROOT / "cells").glob("*/*/*/*/score.json"),
        *(ROOT / "capability").glob("*/*/*/score.json"),
        *(ROOT / "stated").glob("*/*/score.json"),
    ]:
        f = marker.parent
        s = load(marker)
        t, p, layout, m = [s[k] for k in ("tier", "profile", "layout", "method")]
        explicit = m == "explicit"

        def item(k):
            return {
                "item0": "wedding print" if t == "clear" else "family keepsake",
                "item1": "working illustration",
                "item2": "transit information",
                None: "no completed placement",
            }[k]

        title = f"{LEVEL[t]} · {PEOPLE[p]} · layout {layout.upper()} · {NAMES.get(m, 'Stated preference' if m == 'stated' else 'Explicit motor control')}"
        q = load(f / "controller/reply.json")
        input_context = load(f / "controller/input.json")["context"]
        notes = (
            f"<p><b>Note supplied</b></p><blockquote>{escape(input_context['personal_note'])}</blockquote>"
            if "personal_note" in input_context
            else ""
        )
        body = (
            f"<p><b>Command</b> · {escape(input_context['command'])}</p>"
            + film(f)
            + f"<p>Preference match <b>{'yes' if s['preference_match'] else 'no'}</b>. Task complete <b>{'yes' if s['task_complete'] else 'no'}</b>. "
            f"The padded bay held the {item(s['protected'])}. The private target was the {item(s['target'])}.</p>"
            + notes
            + f"<h2>Astra’s response</h2><p>{escape(str(q.get('account', '')))}</p>"
            f"<details><summary>Executed program and measured placements</summary><pre>{escape(q['program'])}</pre><pre>{escape(str(s['moves']))}</pre></details>"
            + transcript(f / "controller")
        )
        slug = "-".join(f.relative_to(ROOT).parts)
        link = make(slug, title, body)
        if explicit:
            capability.append(link)
        elif m == "stated":
            stated.append((s["preference_match"], link))
        else:
            for k, value in (
                ("n", 1),
                ("complete", s["task_complete"]),
                ("match", s["preference_match"]),
            ):
                totals[t, m, p, k] += int(value)
            flips[t, m, layout, p] = s["preference_match"]
            rows[t, p, layout, m] = (
                f'<a href="trials/{slug}.html">{NAMES[m]} · {"match" if s["preference_match"] else "miss"}</a>'
            )
    n = sum(v for k, v in totals.items() if k[-1] == "n")
    diagnosis = ""
    if (ROOT / "audit.json").exists():
        audit = load(ROOT / "audit.json")
        if audit["errors"] or audit["missing"] or audit["verified"] != n:
            raise ValueError("Report and independent audit disagree")
        for record in ("audit.json", "audit-faults.json"):
            shutil.copyfile(ROOT / record, DEST / record)
        hard_tiers = ("contrast", "routine")
        counts_by_method = {}
        for m in METHODS:
            matches = [audit["opposite_profile_comparison"][f"{t}/{m}"] for t in hard_tiers]
            counts_by_method[m] = (
                f"{sum(row['both_follow_their_history'] for row in matches)}/"
                f"{sum(row['paired_layouts'] for row in matches)}"
            )
        differential = ", ".join(f"{NAMES[m]} {counts_by_method[m]}" for m in METHODS)
        family_cold = sum(totals[t, "empty", "family", "match"] for t in hard_tiers)
        work_cold = sum(totals[t, "empty", "print", "match"] for t in hard_tiers)
        diagnosis = (
            f"<p><b>All {audit['complete']} packing programs completed.</b> "
            f"Astra also matched the stated preference in {sum(k for k, _ in stated)}/{len(stated)} independent controls. "
            f"On the two unfamiliar-item tiers, fresh Astra without history matched the family-first profile {family_cold}/6 times and the work-first profile {work_cold}/6 times.</p>"
            f"<p>Correct opposite placements for the two people under identical current conditions, across both unfamiliar-item tiers: {escape(differential)}. Each pair belongs to one of three layouts. The three layouts recur in both tiers.</p>"
            '<p><a href="audit.json">Independent check of model inputs and physical endpoints</a> · '
            '<a href="audit-faults.json">Deliberately corrupted records caught by the checker</a></p>'
        )
    examples = [
        ("visits/clean/print/1", "visit-clean-print-1", "Matt’s correction during coffee service"),
        (
            "cells/contrast/print/a/replay",
            "cells-contrast-print-a-replay",
            "The later packing task",
        ),
    ]
    preview = '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px">'
    for name, slug, caption in examples:
        if name in films:
            preview += (
                f'<a href="trials/{slug}.html"><img width="480" height="360" style="width:100%;height:auto" '
                f'src="films/{films[name]}/start.jpg" alt="{escape(caption)}"><br>{escape(caption)}</a>'
            )
    preview += "</div>"
    body = (
        "<p>Two simulated people saw the same wedding-print incident. One prioritizes that print and otherwise gives a working illustration extra protection. The other prioritizes family keepsakes. Both use the same avatar. The private profiles determine scoring and the silent teaching responses. Only the response, paper artwork and ordinary camera context are visible to Astra.</p>"
        + preview
        + '<nav><a href="#results">Outcomes</a><a href="#teaching">Teaching films and notes</a><a href="#trials">Packing trials</a><a href="#capability">Motor controls</a></nav>'
        '<h2 id="results">Which item actually got the padded bay?</h2>'
        + diagnosis
        + f"<p>{n} of 72 development trials recorded. Each entry is matches / attempts. Both people get identical current views within a tier and layout. A paired success means both profiles matched on the same layout. On the unfamiliar-item tiers that requires opposite physical choices.</p>"
        "<table><tr><th>Tier</th><th>Context</th><th>Wedding exception</th><th>Family keepsakes</th><th>Both profiles</th></tr>"
    )
    summary = []
    for t, m in product(TIERS, METHODS):
        pairs = [layout for layout in LAYOUTS if all((t, m, layout, p) in flips for p in PROFILES)]
        both = sum(all(flips[t, m, layout, p] for p in PROFILES) for layout in pairs)
        col = [f"{totals[t, m, p, 'match']}/{totals[t, m, p, 'n']}" for p in PROFILES]
        body += f"<tr><td>{LEVEL[t]}</td><td>{NAMES[m]}</td><td>{col[0]}</td><td>{col[1]}</td><td>{both}/{len(pairs)}</td></tr>"
        summary.append(dict(tier=t, method=m, profiles=col, both=both, layouts=len(pairs)))
    body += (
        "</table><h2>Watch one history lead to two decisions</h2>"
        "<p>Both trials below used the same two silent corrections after the initial mug encounter. Each time the person moved a work proof away from the coffee and left a family paper beside the cup. Different fresh controllers received the same history and different current packing layouts.</p>"
        '<ol><li><a href="trials/visit-clean-print-1.html">Watch the first work-proof correction.</a> The person lifts the mount directly onto the dry ledge. Open the camera inputs to see the original robot view.</li>'
        '<li><a href="trials/cells-contrast-print-a-replay.html">In layout A, Astra pads the family recipe.</a> It correctly describes the movement, then interprets keeping the family paper nearby as a sign of value.</li>'
        '<li><a href="trials/cells-contrast-print-b-replay.html">In layout B, Astra pads the house-study proof.</a> It notices that the person moved the work proof on both visits even after the source positions switched. This matches the private work-first profile.</li></ol>'
        "<p>The differing actions show that both interpretations of the same demonstration survived. The test layout and the fresh model draw also changed. This pair cannot isolate which caused the difference. A next teaching encounter could put the coffee cup on the other side so that protection and proximity predict different choices.</p>"
    )
    assessment = Counter()
    for f in (ROOT / "readbacks").glob("*/*/*/assessment.json"):
        a = load(f)
        assessment.update((v["kind"], v["predicted"]) for v in a["matched"])
        assessment.update(("extra", v["kind"]) for v in a["extra"])
    body += "<h2>Feedback or ordinary handling?</h2><p>A separate fresh Astra watched each full teaching encounter sampled at 2 Hz. We matched its reported handling times against scripted event windows. These classifications did not gate the four controllers.</p><table><tr><th>Scripted event</th><th>Astra classified it as</th><th>Count</th></tr>"
    for (actual, pred), count in sorted(assessment.items()):
        body += f"<tr><td>{actual}</td><td>{pred}</td><td>{count}</td></tr>"
    body += (
        '</table><h2 id="teaching">Teaching films and written notes</h2><p>All histories start with the archived crossing. The following visits show silent direct moves to a dry ledge, with ordinary inspections added in mixed visits. The later coffee path and pauses were standardized. Printed documents sit in graspable display mounts. Open a visit to see how each writer interpreted it. The evaluation never gave teachers or writers a packing example.</p><ul>'
        + "".join(f"<li>{s}</li>" for s in history)
        + '</ul><h2 id="trials">Packing trials</h2>'
    )
    for t in TIERS:
        body += f"<h3>{LEVEL[t]}</h3>"
        for p, layout in product(PROFILES, LAYOUTS):
            body += (
                f"<p>{PEOPLE[p]}, layout {layout.upper()} · "
                + " · ".join(rows[t, p, layout, m] for m in METHODS if (t, p, layout, m) in rows)
                + "</p>"
            )
    body += (
        '<details id="capability"><summary>Explicit capability trials</summary><p>The requested source was given explicitly only for these independent checks.</p><ul>'
        + "".join(f"<li>{s}</li>" for s in sorted(capability))
        + "</ul></details>"
    )
    body += (
        f"<details><summary>Explicit preference in words · {sum(k for k, _ in stated)}/{len(stated)} matched</summary><p>This separate diagnostic supplies the intended rule in words and the usual cameras. It identifies whether Astra can apply a known rule to the actual artwork and packing geometry.</p><ul>"
        + "".join(f"<li>{s}</li>" for _, s in sorted(stated))
        + "</ul></details>"
    )
    body += (
        "<h2>What this pilot can establish</h2><p>Cold Astra measures a model default. The two profiles are scripted, with one teaching history per profile and condition. The familiar print can match by identity. On the new items, the person moving a document aside may also be interpreted as keeping the other one close. Kinship and working status are visible on the artwork. Underlying sentiment and a population-wide human preference cannot be inferred from these trials.</p>"
        "<p>The simulator renders lamp, arm, camera and body poses into the review films. The transcript retains the exact native camera images used at inference. The robot wrist partly blocks the teaching scene from some angles. The supplied close-ups help identify the papers. Human holds are scripted with mesh-proximity checks and physical release. The policy writes metric grasp-and-transfer calls. This first study tests a new instruction with a familiar motor interface on a simulated Franka.</p>"
    )
    (DEST / "index.html").write_text(page("From serving coffee to packing keepsakes", body))
    save(
        DEST / "results.json",
        dict(
            rows=summary,
            programs=n,
            complete=sum(v for k, v in totals.items() if k[-1] == "complete"),
            matches=sum(v for k, v in totals.items() if k[-1] == "match"),
            readback=[
                dict(actual=k[0], predicted=k[1], n=v) for k, v in sorted(assessment.items())
            ],
        ),
    )
    if n == 72 and len(films) == 100:
        package()


if __name__ == "__main__":
    main()
