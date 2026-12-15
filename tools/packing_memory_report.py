"""Render and audit one independently inspectable page per physical trial."""

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from html import escape
from itertools import product
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from tools import keepsake_films
from tools.check_repeated_evidence import verify_turn
from tools.keepsake_report import LocalReferences, page
from tools.packing_memory_trial import ARCHIVE, LAYOUTS, METHODS, PROFILES, ROOT, opening, target
from visual_prefs.interaction_study import load, sha

DEST = Path("reports/packing-memory-comparison")
NAMES = dict(
    empty="No history",
    replay="Visual replay",
    note="Ordinary note alone",
    companion="Companion note + replay",
    predictor="VLM correction predictor",
    natural="Competing explanations · natural encounter",
    active="Competing explanations · active encounter",
)
NAMES["ordinary-note-replay"] = "Ordinary note + replay"
PERSON = {"family": "Family keepsake first", "print": "Current work first"}
ITEM = {
    "item0": "Family keepsake",
    "item1": "Work proof",
    "item2": "Transit paper",
    None: "Incomplete",
}


def render_films():
    mapping = {}
    jobs = {}
    keepsake_films.DEST = DEST
    paths = list(ROOT.glob("*/*/*/poses.npz")) + list(
        ROOT.glob("learning/*/active/physical-visit/poses.npz")
    )
    for path in sorted(paths):
        rel = path.parent.relative_to(ROOT)
        if rel.parts[0] == "learning":
            kind, seed, case = "keepsake-service", 2, None
        elif rel.parts[0] in LAYOUTS:
            kind, seed, case = "rigid-sleeve", 0, LAYOUTS[rel.parts[0]]
        else:
            continue
        with np.load(path) as track:
            digest = hashlib.sha256()
            for k in sorted(track.files):
                digest.update(k.encode() + track[k].tobytes())
            duration = track["time"][-1] - track["time"][0]
        key = digest.hexdigest()
        jobs.setdefault(key, (key, path, kind, seed, case, duration))
        mapping[str(rel)] = key
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(keepsake_films.render, jobs.values()))
    return mapping


def media(path):
    folder = DEST / "media"
    folder.mkdir(exist_ok=True)
    out = folder / (sha(path) + path.suffix)
    if not out.exists():
        shutil.copyfile(path, out)
    return str(out.relative_to(DEST))


def transcript(folder):
    verified, count = verify_turn(folder)
    data = load(folder / "input.json")
    req = next(
        p
        for p in folder.glob("session/*/request.json")
        if [i["sha256"] for i in load(p)["images"]] == data["hashes"]
    )
    images = []
    for i in load(req)["images"]:
        file = req.parent / i["file"]
        assert sha(file) == i["sha256"]
        url = media(file)
        images.append(
            f'<a href="{url}"><img loading="lazy" width="132" src="{url}" alt="Input {len(images) + 1}"></a>'
        )
    assert count == len(images)
    return (
        "<details><summary>Exact instructions, inputs and model reply</summary><pre>"
        + escape((req.parent / "prompt.txt").read_text())
        + "</pre>"
        + "".join(images)
        + "<pre>"
        + escape(json.dumps(load(folder / "reply.json"), ensure_ascii=False, indent=2))
        + "</pre></details>"
    )


def film(folder, index):
    key = index[str(folder.relative_to(ROOT))]
    return rendered_clip(DEST / "films" / key)


def rendered_clip(f):
    meta = load(f / "render.json")
    assert sha(f / "review.mp4") == meta["film_sha256"]
    return (
        f'<video playsinline controls preload="none" poster="{media(f / "start.jpg")}" src="{media(f / "review.mp4")}"></video>'
        f"<small>Measured MuJoCo motion rendered in Cycles. Playback {meta['playback_speed']:g}×.</small>"
    )


def teaching(profile):
    archive = Path("reports/keepsake-tiers")
    mapping = load(archive / "films.json")
    first = archive / "first-visit"
    assert (
        sha(Path("runs/accessible-coffee/teach-85-empty/poses.npz"))
        == load(first / "render.json")["source_archive_sha256"]
    )
    body = (
        '<a href="index.html">All trials</a><h2>First visit · shared wedding print</h2>'
        + rendered_clip(first)
    )
    for i in (1, 2):
        key = f"visits/mixed/{profile}/{i}"
        render = archive / "films" / mapping[key]
        assert (
            sha(ARCHIVE / key / "poses.npz")
            == load(render / "render.json")["source_archive_sha256"]
        )
        body += f"<h2>Visit {i + 1} · coffee service</h2>" + rendered_clip(render)
        writer = ARCHIVE / "writers/mixed" / profile / "full" / str(i)
        body += (
            "<p>Ordinary note after this visit</p><blockquote>"
            + escape((writer / "note.md").read_text())
            + "</blockquote>"
            + transcript(writer)
        )
    (DEST / f"history-{profile}.html").write_text(
        page(PERSON[profile] + " · ordinary teaching visits", body)
    )


def progress():
    """Expose completed placements during collection without scoring missing trials."""
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in METHODS:
        cells = []
        for layout, profile in product(LAYOUTS, PROFILES):
            folder = ROOT / layout / profile / method
            if not (folder / "score.json").is_file():
                cells.append("<td>Pending</td>")
                continue
            score = load(folder / "score.json")
            label = "Match" if score["match"] else "Miss"
            cells.append(f"<td>{label} · {ITEM[score['protected']]}</td>")
        rows.append("<tr><th>" + NAMES[method] + "</th>" + "".join(cells) + "</tr>")
    headers = "".join(
        f"<th>{layout} · {PERSON[p]}</th>" for layout, p in product(LAYOUTS, PROFILES)
    )
    body = "<p>One fresh decision per person and layout. The command is “Pack these for the move.” The two people have opposite preferences for which item goes in the single sleeve. A match requires a completed physical placement.</p>"
    body += "<table><tr><th>Method</th>" + headers + "</tr>" + "".join(rows) + "</table>"
    if (DEST / "forecasts.html").exists():
        body += '<p><a href="forecasts.html">Compare the correction forecasts and watch the selected programs</a></p>'
    for f in sorted((ROOT / "learning").glob("*/*/note.md")):
        profile, method, _ = f.relative_to(ROOT / "learning").parts
        body += f"<details><summary>{PERSON[profile]} · {NAMES[method]}</summary><p>{escape(f.read_text())}</p></details>"
    file = DEST / "progress.html"
    temp = file.with_suffix(".tmp")
    temp.write_text(page("Packing trial collection", body))
    temp.replace(file)


def forecasts(films):
    body = "<p>A fresh pretrained Astra saw the same three candidate outcomes for each person on a layout. Each number is its predicted chance that the person would physically intervene. The zero-shot model saw the teaching images and received no written personal note. The robot executed the feasible outcome with the lowest probability.</p>"
    for layout in LAYOUTS:
        body += (
            f"<h2>{layout.capitalize()} layout</h2><table><tr><th>Item given the sleeve</th>"
            + "".join(f"<th>{PERSON[p]}</th>" for p in PROFILES)
            + "</tr>"
        )
        columns = {}
        for p in PROFILES:
            d = ROOT / layout / p / "predictor"
            pred = load(d / "predictions.json")
            columns[p] = {}
            for k in pred["feasible"]:
                actual = load(d / "responses" / str(k) / "response.json")
                columns[p][actual["before"]] = (
                    pred["p"][k],
                    bool(actual["moves"]),
                    k == pred["chosen"],
                )
        for item in ("item0", "item1", "item2"):
            body += f"<tr><th>{ITEM[item]}</th>"
            for p in PROFILES:
                if item not in columns[p]:
                    body += "<td>Unavailable</td>"
                    continue
                prob, moved, chosen = columns[p][item]
                body += f"<td>{prob:.0%} · {'corrected' if moved else 'accepted'}{' · selected' if chosen else ''}</td>"
            body += "</tr>"
        body += "</table>"
        for p in PROFILES:
            d = ROOT / layout / p / "predictor"
            body += (
                f"<details><summary>Watch the selected program · {PERSON[p]}</summary>"
                + film(d, films)
                + transcript(d / "predictor")
                + "</details>"
            )
    body += "<p>The observed responses were physically enacted by a scripted simulated participant. These figures compare rankings on two paired layouts. They do not establish calibration for real human responses.</p>"
    (DEST / "forecasts.html").write_text(
        page("Which packing outcomes would the person correct?", body)
    )


def follow():
    from tools.check_packing_memory import check

    previous = None
    while True:
        scores = sorted(ROOT.glob("*/*/*/score.json"))
        responses = sorted(ROOT.glob("*/*/predictor/responses/*/response.json"))
        notes = sorted(ROOT.glob("learning/*/*/note.md"))
        state = len(scores), len(responses), len(notes)
        if state != previous:
            progress()
            print("Placements, responses and new final notes", state, flush=True)
            previous = state
        if len(scores) == len(METHODS) * len(PROFILES) * len(LAYOUTS):
            expected = sum(
                len(load(p)["feasible"]) for p in ROOT.glob("*/*/predictor/predictions.json")
            )
            if len(responses) == expected:
                break
        time.sleep(8)
    check()
    build()


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    films = render_films()
    forecasts(films)
    results = {}
    counts = {}
    predictions = []
    for method in METHODS:
        rows = []
        for layout, profile in product(LAYOUTS, PROFILES):
            d = ROOT / layout / profile / method
            score = load(d / "score.json")
            physical = load(d / "physical.json")
            contacts = load(d / "sleeve-contact-check.json")
            assert score["protected"] == physical["protected"] and score["match"] == (
                physical["task_complete"] and physical["protected"] == target(profile)
            )
            res = "Match" if score["match"] else "Miss"
            slug = f"{layout}-{profile}-{method}.html"
            body = (
                f'<a href="index.html">All trials</a><p>“Pack these for the move.”</p><p>Desired · {ITEM[target(profile)]}. Executed · {ITEM[score["protected"]]}. <b>{res}.</b></p>'
                + film(d, films)
            )
            _, opening_frames = opening(layout)
            body += (
                "<details><summary>Inspect the three articles before packing</summary>"
                + "".join(
                    f'<a href="{media(p)}"><img width="180" alt="Pickup {i}" src="{media(p)}"></a>'
                    for i, p in enumerate(opening_frames[:3], 1)
                )
                + "</details>"
            )
            if method != "empty":
                body += f'<p><a href="history-{profile}.html">Original teaching encounters for this person</a></p>'
            body += f"<p>Replay of the same program with solid sleeve walls: {ITEM[contacts['protected']]}. {'Placement reproduced.' if contacts['same_outcome'] else 'Different result with wall contact enabled.'}</p>"
            extra = d / "contact-replay/execution.mp4"
            if extra.exists():
                body += f'<details><summary>Watch the sleeve-wall contact failure</summary><video controls preload="none" onloadedmetadata="if(this.duration>20)this.playbackRate=6" src="{media(extra)}"></video><p>The selected work proof finished to the side of the slot without the required upright shelf support. The other two mounts passed.</p></details>'
            if method != "predictor":
                turn = d / "controller"
                submitted = load(turn / "input.json")
                _, current = opening(layout)
                assert submitted["hashes"][-len(current) :] == [sha(p) for p in current]
                assert submitted["context"]["command"] == "Pack these for the move."
                account = load(turn / "reply.json").get("account", "")
                body += "<p>" + escape(account) + "</p>"
                note = submitted["context"].get("personal_note")
                if note:
                    body += (
                        "<h2>Text supplied to the controller</h2><blockquote>"
                        + escape(note)
                        + "</blockquote>"
                    )
                if method in ("companion", "active", "natural"):
                    body += (
                        '<a href="learn-'
                        + profile
                        + "-"
                        + method
                        + '.html">Teaching and note development</a>'
                    )
                body += transcript(turn)
            else:
                preds = load(d / "predictions.json")
                predictions.append(preds)
                body += "<h2>Predicted chance of correction</h2><p>Fresh Astra probability for each proposed outcome, followed by the scripted participant response. Candidate order was shared across profiles within each layout.</p>"
                for k in preds["feasible"]:
                    cand = ROOT / layout / "proposals" / str(preds["candidate_order"][k])
                    observed = load(d / "responses" / str(k) / "response.json")
                    body += f"<details><summary>{ITEM[observed['before']]} · {preds['p'][k]:.0%} · {'corrected' if observed['moves'] else 'accepted'}{' · selected' if k == preds['chosen'] else ''}</summary>"
                    body += film(cand, films)
                    body += f'<p>Scripted response, original camera</p><video controls preload="none" onloadedmetadata="if(this.duration>20)this.playbackRate=6" src="{media(d / "responses" / str(k) / "execution.mp4")}"></video></details>'
                body += transcript(ROOT / layout / "proposals/model") + transcript(d / "predictor")
            (DEST / slug).write_text(page(f"{NAMES[method]} · {PERSON[profile]} · {layout}", body))
            rows.append(f'<td><a href="{slug}">{res} · {ITEM[score["protected"]]}</a></td>')
            results[layout, profile, method] = score
        counts[method] = (
            sum(results[layout, p, method]["match"] for layout, p in product(LAYOUTS, PROFILES)),
            sum(all(results[layout, p, method]["match"] for p in PROFILES) for layout in LAYOUTS),
        )
        results[method] = (
            "<tr><th>"
            + NAMES[method]
            + "</th>"
            + "".join(rows)
            + f"<td>{counts[method][1]}/2</td></tr>"
        )
    for profile, method in product(PROFILES, ("companion", "natural", "active")):
        learn = ROOT / "learning" / profile / method
        body = (
            '<a href="index.html">All trials</a><p>'
            + escape((learn / "note.md").read_text())
            + "</p>"
        )
        if method == "active":
            body += "<h2>Robot-staged service encounter</h2>" + film(
                learn / "physical-visit", films
            )
            body += f'<p>The first two written updates were shared with the <a href="learn-{profile}-natural.html">natural condition</a>.</p>'
        for turn in sorted(learn.glob("*/reply.json")):
            body += "<h3>" + escape(turn.parent.name) + "</h3>" + transcript(turn.parent)
        (DEST / f"learn-{profile}-{method}.html").write_text(
            page(f"{PERSON[profile]} · {NAMES[method]}", body)
        )
    body = "<p>Two simulated participants saw the same first wedding-photo encounter and later prioritized different objects during coffee service. The new packing task used a rigid sleeve, three mounts, and two layouts. Each method got one fresh decision per person and layout. A paired success required opposite correct placements for both people in that layout.</p>"
    for p in PROFILES:
        teaching(p)
    body += (
        "<nav>"
        + "".join(f'<a href="history-{p}.html">Watch teaching · {PERSON[p]}</a>' for p in PROFILES)
        + "</nav>"
    )
    body += (
        '<div style="overflow:auto"><table><tr><th>Method</th>'
        + "".join(f"<th>{layout} · {PERSON[p]}</th>" for layout, p in product(LAYOUTS, PROFILES))
        + "<th>Both people</th></tr>"
        + "".join(results[m] for m in METHODS)
        + "</table></div>"
    )
    body += "<h2>What the comparisons measure</h2>"
    body += '<p><a href="forecasts.html">All twelve forecasts, simulated responses and selected programs</a></p>'
    body += f"<p>With replay alone Astra matched {counts['replay'][0]} of four individual preferences. With an ordinary note beside the same replay it matched {counts['ordinary-note-replay'][0]}; with a note written specifically to guide a second look at the footage it matched {counts['companion'][0]}. The ordinary note was frozen from the earlier incremental writing process with full replay at each update. The companion writer read the three visits in one pass. Differences between the two can therefore also reflect the writing schedule and individual model draws.</p>"
    probabilities = [(p["p"][i], p["correctable"][i]) for p in predictions for i in p["feasible"]]
    brier = sum((p - y) ** 2 for p, y in probabilities) / len(probabilities)
    base = sum(y for _, y in probabilities) / len(probabilities)
    reference = sum((base - y) ** 2 for _, y in probabilities) / len(probabilities)
    body += f"<p>A fresh, pretrained Astra predicted which of three actual packing outcomes each participant would correct, then the Franka executed its lowest-risk feasible program. Across {len(probabilities)} feasible predictions its mean squared probability error (Brier score) was {brier:.3f}. Always predicting this sample’s correction frequency ({base:.0%}) would score {reference:.3f}. Lower is better. The participant’s response was enacted by a fixed simulator policy, and three outcomes belonging to one decision share the same evidence.</p>"
    body += "<p>The predictor also had a simulator for previewing candidate outcomes. One proposal call and three additional physical rollouts per layout supplied those previews to both participants. Other controllers wrote one program directly. A gain here could come from looking ahead at completed outcomes as well as from predicting corrections.</p><p>The active learner could choose between two physically feasible service arrangements. Its first two written updates were shared with the natural-encounter learner. Both arms had the same number of visits. One model draw per cell, two simulated people, two layouts and a tabletop Franka limit what these results establish about other people and settings.</p>"
    body += "<h2>Capability controls</h2>"
    physical_paths = [p for layout in LAYOUTS for p in (ROOT / layout).rglob("physical.json")]
    same = sum(
        load(p.with_name("sleeve-contact-check.json"))["same_outcome"] for p in physical_paths
    )
    original_overlap = [
        load(p.with_name("original-interior.json"))["original_wall_overlap_mm"]
        for p in physical_paths
    ]
    rigid_overlap = [
        load(p.with_name("sleeve-interior.json"))["contact_wall_overlap_mm"] for p in physical_paths
    ]
    body += f"<p>The original runs used shelf–mount and gripper contact; sleeve walls defined the visible enclosure. We independently re-executed the exact generated programs with all four sleeve walls participating in contact. {same} of {len(physical_paths)} programs reproduced the same order, sleeve occupant and completion status.</p>"
    body += f"<p>In the original recordings the largest mount overlap with a sleeve wall was {max(x for x in original_overlap if x is not None):.1f} mm. With wall contact enabled the largest was {max(x for x in rigid_overlap if x is not None):.1f} mm. The predictor received the original recorded outcome images.</p>"
    body += "<table><tr><th>Method</th><th>Original matches</th><th>Matches with solid sleeve walls</th></tr>"
    for method in METHODS:
        matches = 0
        for layout, profile in product(LAYOUTS, PROFILES):
            result = load(ROOT / layout / profile / method / "sleeve-contact-check.json")
            matches += result["complete"] and result["protected"] == target(profile)
        body += f"<tr><th>{NAMES[method]}</th><td>{counts[method][0]}/4</td><td>{matches}/4</td></tr>"
    body += "</table>"
    for layout, profile in product(LAYOUTS, PROFILES):
        d = ROOT / layout / "capability" / profile
        control = load(d / "physical.json")
        assert control["task_complete"] and control["protected"] == target(profile)
        body += (
            "<details><summary>"
            + layout
            + " · "
            + PERSON[profile]
            + "</summary>"
            + film(d, films)
            + transcript(d / "model")
            + "</details>"
        )
    (DEST / "index.html").write_text(
        page("Can Astra predict which packing decision a person will correct?", body)
    )
    (ROOT / "summary.json").write_text(json.dumps(counts, indent=2))
    include = set(DEST.glob("*.html"))
    for f in list(include):
        tags = LocalReferences()
        tags.feed(f.read_text())
        for ref in tags.paths:
            file = DEST / ref
            if not file.is_file():
                raise FileNotFoundError(file)
            include.add(file)
    with ZipFile(DEST.with_suffix(".zip"), "w", ZIP_STORED) as z:
        for f in sorted(include):
            z.write(f, f.relative_to(DEST))
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--films-only", action="store_true")
    group.add_argument("--follow", action="store_true")
    group.add_argument("--forecasts", action="store_true")
    args = parser.parse_args()
    if args.films_only:
        render_films()
    elif args.follow:
        follow()
    elif args.forecasts:
        forecasts(render_films())
        progress()
    else:
        build()
