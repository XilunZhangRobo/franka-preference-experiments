"""Build the offline visual-history ablation report and audit every paired model request."""

import html
import json
import shutil
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from tools.accessible_films import validate_film
from tools.check_repeated_evidence import verify_turn
from tools.direct_visual_controller import ARMS, OUT, PROMPT, scenes, source_receipts
from tools.preference_scope_pilot import OUT as SCOPE
from tools.preference_scope_pilot import read_archived
from visual_prefs.accessible_shelf import RECORDS
from visual_prefs.interaction_study import load, sha
from visual_prefs.multistep_books import VOLUMES
from visual_prefs.ordering_scenes import FOLDERS, PAINTS, SEEDS

DEST = Path("reports/direct-visual-controller")
LABEL = {"empty": "No history", "note": "Written note", "visual": "Visual history"}
TITLE = {
    "books": "Books",
    "records": "Records",
    "folders": "Project folders",
    "seeds": "Seed packets",
    "paints": "Paint pots",
    "prints": "Wedding photograph",
    "changed-album": "Changed album",
    "shared-shelf": "Shared shelf with a posted order",
}
GOAL = {
    "books": "The three bookmarked books occupy Matt’s first three places.",
    "records": "The album Matt just played is first on his left.",
    "folders": "The two folders with worksheets occupy the first two places on Matt’s left.",
    "seeds": "The two clipped packets occupy the first two places on Matt’s left.",
    "paints": "The two open paint pots occupy the first two places on Matt’s left.",
    "prints": "The wedding photograph occupies the single padded bay.",
    "changed-album": "The album Matt just played is first on his left. Only the played album changes between these two scenes.",
    "shared-shelf": "All six records follow the posted alphabetical order, read from Matt’s left.",
}
CSS = """*{box-sizing:border-box}body{background:#faf9f5;color:#242e2d;font:16px/1.55 system-ui,sans-serif;margin:0}main{max-width:1000px;margin:auto;padding:28px clamp(16px,5vw,50px)}h1,h2{font-family:Georgia,serif;font-weight:500;line-height:1.15}h1{font-size:clamp(30px,5vw,46px)}h2{margin-top:1.6em}p{max-width:80ch}a{color:#0c625c}table{border-collapse:collapse;min-width:80%}th,td{text-align:left;padding:.5em .8em;border-bottom:1px solid #d1d7d3}.scroll{overflow-x:auto}summary{cursor:pointer}details{padding:.6em 0}video{width:min(100%,760px);display:block}pre,blockquote{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f0e9;padding:1em}figure{margin:.3em}figure img{width:100%;display:block}figcaption,small{font-size:.85em;color:#4e5d5b}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:.45em}nav{display:flex;gap:1em;flex-wrap:wrap}td a{white-space:nowrap}.yes{color:#17644c}.no{color:#894323}"""
esc = html.escape


def document(title, body):
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>{esc(title)}</title>'
        f"<style>{CSS}</style><main>{body}</main></html>"
    )


def human_order(r):
    catalog = {
        "books": [v[0] for v in VOLUMES],
        "prints": ["Wedding", "Portrait", "Coast"],
        "folders": FOLDERS,
        "seeds": SEEDS,
        "paints": PAINTS,
    }.get(r["scene"], [v[0] for v in RECORDS])

    def title(key):
        return catalog[int(key.lstrip("abcdefghijklmnopqrstuvwxyz"))]

    if r["scene"] == "prints":
        return f"Padded bay: {title(r['protected']) if r['protected'] else 'empty or incomplete'}"
    return "From Matt’s left: " + " · ".join(title(k) for k in r["order_from_Matts_left"])


def media(file):
    digest = sha(file)
    dest = DEST / "media" / (digest + file.suffix)
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, dest)
    return "../media/" + dest.name


def archive_films():
    result = {}
    for scope in [
        "ordering-curriculum-v1",
        "accessible_shelf",
        "preference-scope-pilot-v1",
        "repeated-five-v1/books",
        "direct-visual-controller-v1",
    ]:
        for p in (Path("runs") / scope).rglob("cycles/render.json"):
            meta = load(p)
            if not meta.get("lead_seconds", 0):
                result[meta["source_archive_sha256"]] = p.parent
    return result


def get_usage(folder, thread):
    for p in folder.glob("session/*/attempt-*/result.json"):
        if load(p)["thread_id"] == thread:
            events = [
                json.loads(line) for line in (p.parent / "events.jsonl").read_text().splitlines()
            ]
            usage = next(e["usage"] for e in events if e["type"] == "turn.completed")
            return usage
    raise ValueError(folder)


def prior_results():
    """Retain the earlier decisions as an inspectable record alongside the fresh runs."""
    evidence = []
    for s in scenes():
        if s.name not in ("paints", "prints", "changed-album"):
            continue
        for arm, stage in (("empty", 0), ("note", s.stage)):
            if s.name == "paints":
                folder = Path(load(SCOPE / "ordering" / f"probe-{s.layout}-{stage}.json")["source"])
            elif s.name == "prints":
                folder = SCOPE / "photos" / f"probe-{s.layout}-{stage}"
            else:
                folder = SCOPE / "playback-control" / f"record-{s.played}-note-{stage}"
            verify_turn(folder / "controller")
            packet = load(folder / "controller/input.json")
            assert packet["hashes"] == load(s.source / "controller/input.json")["hashes"]
            if stage:
                assert (
                    packet["context"]["personal_note"] == (s.writer / "note.md").read_text().strip()
                )
            evidence.append(
                dict(
                    task=s.name,
                    layout=s.layout,
                    arm=arm,
                    source=str(folder),
                    score_sha256=sha(folder / "score.json"),
                    score=load(folder / "score.json"),
                    request=packet,
                    reply=load(folder / "controller/reply.json"),
                )
            )
    return evidence


def gallery(images, caption):
    parts = []
    for number, path in enumerate(images, 1):
        target = media(path)
        parts.append(
            f'<figure><a href="{target}"><img loading="lazy" src="{target}" alt="Camera image {number}"></a><figcaption>{number}</figcaption></figure>'
        )
    return f'<details><summary>{esc(caption)} ({len(images)} images)</summary><div class="gallery">{"".join(parts)}</div></details>'


def trial_page(s, arm, film_catalog, threads, draw):
    root = OUT if draw == 1 else OUT / "repeat"
    f = root / f"{s.name}-{s.layout}" / arm
    controller = f / "controller"
    r = load(f / "score.json")
    packet = load(controller / "input.json")
    baseline = load(s.source / "controller/input.json")
    current = baseline["hashes"]
    n = len(current)
    thread, total = verify_turn(controller)
    assert thread not in threads and thread == r["thread"]
    threads.add(thread)
    assert packet["instruction"] == PROMPT and packet["hashes"][-n:] == current
    original = baseline["context"]
    expected = dict(original, current_visit_images=n)
    prior = load(s.writer / "input.json") if s.stage else {}
    if arm == "note":
        expected["personal_note"] = (s.writer / "note.md").read_text().strip()
        assert expected["personal_note"] == load(s.writer / "reply.json")["note"].strip()
    if arm == "visual":
        expected["earlier_visits"] = prior["context"]["visits"]
    history_hashes = prior["hashes"] if arm == "visual" else []
    assert packet["context"] == expected and packet["hashes"] == history_hashes + current
    assert total == r["current_images"] + r["historical_images"]
    images = read_archived(controller)
    reply = load(controller / "reply.json")
    usage = get_usage(controller, thread)
    movie = film_catalog.get(sha(f / "poses.npz"))
    if movie:
        meta = validate_film(movie, f / "poses.npz")
        video = media(movie / "review.mp4")
        poster = media(movie / "start.jpg")
        caption = f"Cycles replay of this exact trajectory at {meta['playback_speed']:g}×."
        attr = ""
    else:
        video = media(f / "execution.mp4")
        poster = media(f / "before/agent.jpg")
        attr = ' onloadedmetadata="if(this.duration>20)this.playbackRate=6"'
        caption = "Recorded simulator camera. Clips longer than 20 seconds open at 6×."
    slug = f"{s.name}-{s.layout}-{arm}-{draw}"
    place = DEST / "trials"
    place.mkdir(exist_ok=True, parents=True)
    (place / f"{slug}.json").write_text(
        json.dumps(dict(request=packet, response=reply, score=r, usage=usage), indent=2)
    )
    status = "Matched Matt’s preference" if r["preference_match"] else "Missed Matt’s preference"
    layout = RECORDS[s.played][0] if s.played >= 0 else "layout " + s.layout.upper()
    title = f"{TITLE[s.name]} · {layout} · {LABEL[arm]} · draw {draw}"
    body = (
        f'<nav><a href="../index.html#trials">All trials</a> <a href="{slug}.json">Exact request, reply and score</a></nav>'
        f"<h1>{esc(title)}</h1><p><b>{status}.</b> Physical task {'complete' if r['task_complete'] else 'incomplete'}.</p>"
        f"<p><b>Command</b> “{esc(original['command'])}”</p><p><b>Measured arrangement</b> {esc(human_order(r))}.</p>"
        f"<p><b>Scoring criterion</b> {esc(GOAL[s.name])} All objects must be supported after release.</p>"
        f'<video controls playsinline preload="metadata" src="{video}" poster="{poster}"{attr}></video><small>{caption}</small>'
        f"<h2>What informed the move</h2><p>{len(history_hashes)} earlier camera images · {n} current images · {usage['input_tokens']:,} reported input tokens.</p>"
    )
    if "personal_note" in expected:
        body += "<blockquote>" + esc(expected["personal_note"]) + "</blockquote>"
    if arm == "visual":
        for visit in expected["earlier_visits"]:
            body += gallery(
                images[visit["first"] - 1 : visit["last"]], "Earlier visit · " + visit["request"]
            )
    body += gallery(images[-n:], "Current visit")
    body += (
        f"<h2>Astra’s account</h2><p>{esc(reply.get('account', ''))}</p><details><summary>Program executed by MuJoCo</summary>"
        f"<pre>{esc(reply['program'])}</pre></details>"
    )
    (place / f"{slug}.html").write_text(document(title, body))
    return dict(
        slug=slug,
        match=r["preference_match"],
        complete=r["task_complete"],
        inputs=usage["input_tokens"],
        images=n,
        history=len(history_hashes),
        order=human_order(r),
        film="Cycles" if movie else "simulator",
    )


class Targets(HTMLParser):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def handle_starttag(self, tag, attrs):
        for key, val in attrs:
            if key in ("href", "src", "poster") and val and not val.startswith("#"):
                assert (self.base / val.split("#")[0]).is_file(), (self.base, val)


def main():
    design = load(OUT / "registration.json")
    repeat = load(OUT / "repeat/registration.json")
    assert design["source_sha256"] == repeat["source_sha256"] == source_receipts()
    film_catalog = archive_films()
    threads = set()
    rows = []
    groups = defaultdict(lambda: defaultdict(list))
    all_results = []
    for s in scenes():
        descriptor = f"{TITLE[s.name]} · " + (
            RECORDS[s.played][0] if s.played >= 0 else s.layout.upper()
        )
        line = [esc(descriptor)]
        for arm in ARMS:
            if s.stage == 0 and arm != "empty":
                line.append("Same clean start")
                continue
            links = []
            draws = (1, 2) if [s.name, s.layout, arm] in repeat["jobs"] else (1,)
            for draw in draws:
                trial = trial_page(s, arm, film_catalog, threads, draw)
                groups[s.name][arm].append(trial)
                all_results.append(dict(task=s.name, layout=s.layout, arm=arm, draw=draw, **trial))
                label = "Match" if trial["match"] else "Miss"
                links.append(
                    f'<a class="{"yes" if trial["match"] else "no"}" href="trials/{trial["slug"]}.html">{draw}. {label} ↗</a>'
                )
            line.append(" · ".join(links))
        rows.append("<tr>" + "".join(f"<td>{col}</td>" for col in line) + "</tr>")
    assert len(threads) == len(design["jobs"]) + len(repeat["jobs"]) == len(all_results)
    totals = []
    for name, arms in groups.items():
        cells = [TITLE[name]] + [
            f"{sum(t['match'] for t in outcomes)}/{len(outcomes)}"
            if (outcomes := arms.get(a))
            else "—"
            for a in ARMS
        ]
        totals.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")

    def table(rows):
        head = "".join(f"<th>{col}</th>" for col in ["Task", *LABEL.values()])
        return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'

    paints = groups["paints"]
    caption = []
    for arm in ARMS:
        tt = paints[arm]
        caption.append(f"{LABEL[arm]} {sum(t['match'] for t in tt)} of {len(tt)}")
    body = (
        '<h1>Does Astra need the written preference?</h1><nav><a href="#trials">Watch each trial</a> '
        '<a href="results.json">Measurements</a> <a href="registration.json">Registered comparison</a></nav>'
        "<h2>First transfer to paint</h2><p>"
        + " · ".join(caption)
        + ". All three controllers received the same current scene. "
        "At this stage direct replay supplied 69 earlier images, and the note controller received one paragraph.</p>"
        "<h2>Preference matches</h2>"
        + table(totals)
        + f"<p>{sum(t['complete'] for t in all_results)} of {len(all_results)} programs completed the physical task. Each link is a fresh controller. "
        "Records, paint and changed-album controls have two draws per layout. The other tasks have one. The repeats used identical model inputs, and they add no independent teaching sequences.</p>"
        "<h2>Where the note made a difference</h2><p>On the first transfer from books to records, one note reader identified Night Train as the played album but preserved pickup order because the book note referred to red tabs. "
        "With the same note, footage and layout, a second reader put Night Train first. The direct-history controllers matched on both draws of both layouts. This shows a plausible loss during compression and variation in how a controller applies the same words. "
        "One differing decision gives little evidence about which format would win across households.</p>"
        "<p>The later note described recent use across several kinds of items. With either that paragraph or the original demonstrations, Astra put the open paints first in every draw. "
        "It also switched the first sleeve when Matt played Daybreak or High Tide. On paint, about 14,100 total controller input tokens with the note achieved the same placements as about 40,300 with replay. "
        "Only the latter required all 69 historical images at decision time. The printed-photo trials likewise succeeded with either form of history.</p>"
        "<p>On the shared shelf, every arm physically sorted A–Z from the camera’s left. The scorer expected A–Z from Matt’s left; the visible sign named alphabetical order and did not specify a viewpoint. "
        "All three recognized the posted rule, so the physical miss alone says little about inappropriate application of memory. Paint still leaves a separate ambiguity: the open, in-use pots were also the most visually distinctive.</p>"
        "<h2>What Astra saw</h2><p>Books started with empty memory. Each subsequent test added one archived teaching visit in order: "
        "books, records, folders, then seeds. A fresh controller either saw the earlier images directly, read the frozen note the writer produced from those visits and the previous note, or received only the current scene. "
        "The two paint layouts arrived before any paint teaching. The separate print-packing comparison used three earlier visits: a mug crossing a photograph and two tray rearrangements. "
        "The changed-album and shared-shelf checks used the full ordering history.</p><p>Each arm received the same general instruction, household request, calibration and current images, including playback during the current record visit. "
        "Only the history format varied. The visual controller got chronological visit boundaries and past requests. No writer conclusions, personal note, feedback on probe outcomes or ideal action were supplied to it. "
        "The same recorded demonstrations served each counterfactual controller. These runs measure the usefulness of the supplied evidence at decision time, with no live clarification or adaptive choice of demonstrations.</p>"
        "<p>Reported tokens cover the controller call. Creating or updating a note also consumes a writer call. The experiments do not measure lifetime cost or clarify whether Astra inferred personal significance outside the tested choices.</p>"
        '<h2 id="trials">Watch each trial</h2>'
        + table(rows)
        + "<h2>Earlier note results</h2><p>The previous writer chain and scores were preserved by hash. The earlier final-note controllers matched both paint layouts and both print-packing layouts. "
        "Their empty controls missed all four. Earlier final-note controllers missed both changed-album tests; the fresh note readers here succeeded on all four attempts. "
        "The common instruction in this experiment explicitly asks Astra to infer preferences from any available history. Both the wording and the controller draw changed from the older runs. Their individual effects remain unresolved.</p>"
        '<p><a href="prior-results.json">Original scores, notes and controller replies</a> · '
        '<a href="repeat-registration.json">Repeat comparison</a></p>'
    )
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / "index.html").write_text(document("Do controllers need a preference note?", body))
    (DEST / "results.json").write_text(json.dumps(all_results, indent=2))
    (DEST / "prior-results.json").write_text(json.dumps(prior_results(), indent=2))
    shutil.copyfile(OUT / "registration.json", DEST / "registration.json")
    shutil.copyfile(OUT / "repeat/registration.json", DEST / "repeat-registration.json")
    for p in DEST.rglob("*.html"):
        Targets(p.parent).feed(p.read_text())
    archive = DEST.with_suffix(".zip")
    with ZipFile(archive, "w", compression=ZIP_STORED) as z:
        for p in sorted(DEST.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(DEST))
    with ZipFile(archive) as z:
        assert z.testzip() is None
    print(
        f"{len(threads)} verified independent rollouts; {len(list(DEST.rglob('*.html')))} linked pages."
    )


if __name__ == "__main__":
    main()
