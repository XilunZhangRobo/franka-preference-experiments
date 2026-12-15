"""Audit the registered design; publish paired generalization outcomes and trial films."""

import csv
import json
import math
import os
import re
import subprocess
from collections import Counter
from html import escape
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np

from tools import encounter_transfer as e
from tools import encounter_transfer_scenes as s
from tools.check_encounter_transfer_inputs import verify_chooser, verify_row
from tools.check_repeated_evidence import verify_turn
from tools.keepsake_report import page
from visual_prefs.interaction_study import load, save, sha

OUT = Path("reports/encounter-transfer")
NAMES = dict(
    books="Shelf → desk",
    packing="Coffee service → packing",
    batch="Jars → invitations",
    material="Upholstery → stationery",
    surface="Caddy delivery → work light",
)
METHODS = dict(
    empty="No history",
    replay="Visual replay",
    ordinary="Ordinary note",
    structured="Competing explanations",
    companion="Companion note + replay",
    predictor="VLM correction predictor",
    preview="Direct choice with previews",
)
CASE = dict(
    books="The recently handled book and the book with a red tab can differ. "
    "At a new desk Matt handles one notebook, puts it back, and asks for the desk to be set up. "
    "One profile wants the handled notebook on the mat, the other wants the marked one.",
    packing="Both people protect the wedding photo. When a family keepsake and a work proof "
    "are both present during coffee service they protect different items. Later one rigid sleeve is available.",
    batch="Both people inspect a single finished jar. In a longer run they inspect the first "
    "or last jar. The new decision is whether to present the first invitation or load the next blank.",
    material="Both people hide a label when choosing a color. When choosing upholstery one "
    "keeps labels hidden and the other exposes them. They later choose paper finishes.",
    surface="Both people clear the drawing surface when the caddy arrives. With an assembly on the "
    "bench, one moves the caddy close and the other uses a separate stand. The new object is a work light.",
)


def ratio(v):
    return f"{sum(v)}/{len(v)}"


def table(head, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{c}</th>" for c in head)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
        + "</tbody></table>"
    )


def href(path):
    return escape(os.path.relpath(path, OUT), quote=True)


def link(path, label):
    return f'<a href="{href(path)}">{escape(str(label))}</a>'


def verify_position(folder, row):
    if row["family"] not in ("books", "packing") or not row["complete"]:
        return False
    with np.load(folder / "poses.npz") as z:
        poses = z["qpos"][[0, -1], 9:].reshape(2, -1, 7)
    source = np.argsort(poses[0, :, 0])
    xyz = poses[1, source, :3]
    if row["family"] == "packing":
        order, sleeve, _ = s.PACK[row["layout"]]
        ids = [f"item{i}" for i in order]
        goal = [(-0.255, 0, 0.255)[sleeve], 0.05, 0.767]
    else:
        ids = ["volume1", "volume0"] if row["layout"] % 2 == 0 else ["volume0", "volume1"]
        goal = [0.070, 0.060, 0.750]
    inside = (np.linalg.norm(xyz[:, :2] - goal[:2], axis=1) < 0.034) & (
        abs(xyz[:, 2] - goal[2]) < 0.005
    )
    if sum(inside) != 1 or ids[int(np.flatnonzero(inside)[0])] != row["choice"]:
        raise ValueError(f"Independent trajectory score disagrees at {folder}")
    return True


def audit():
    rows = []
    receipts = {}
    reconstructions = set()
    for section in (
        "learning",
        "replication",
        "cross-task",
        "cross-direct",
        "book-color",
        "book-color-final",
        "new-history",
        "repeat-1",
        "repeat-2",
    ):
        for f in sorted((e.ROOT / section).rglob("score.json")):
            row = load(f)
            folder = Path(row.get("same_execution", str(f.parent)))
            if row["target"] != s.target(row["family"], row["layout"], row["profile"]):
                raise ValueError(f"Wrong target at {f}")
            physical = load(folder / "physical.json")
            assert (
                row["choice"] == physical["choice"] and row["complete"] == physical["task_complete"]
            )
            assert row["match"] == bool(
                physical["task_complete"] and physical["choice"] == row["target"]
            )
            controller = folder / "controller"
            if controller not in receipts:
                receipts[controller] = verify_turn(controller)[0]
            if verify_position(folder, row):
                reconstructions.add(folder)
            verify_row(row, folder)
            if row["note_key"]:
                writer = e.ROOT / "writers" / row["note_key"]
                if writer not in receipts:
                    receipts[writer] = verify_turn(writer)[0]
            rows.append(dict(row, folder=str(folder), source=str(f.parent)))
    assert len(set(receipts.values())) == len(receipts)
    for f in (e.ROOT / "selection").glob("*/*/selection.json"):
        verify_turn(f.parent)
        verify_chooser(f.parent)
    return rows, dict(
        method_and_writer_turns=len(receipts), position_reconstructions=len(reconstructions)
    )


def index(rows):
    return {
        (r["study"], r["family"], r["layout"], r["suffix"], r["method"], r["profile"]): r
        for r in rows
    }


def pair(db, section, family, layout, suffix, method):
    rows = [db[section, family, layout, suffix, method, p] for p in ("a", "b")]
    assert rows[0]["target"] != rows[1]["target"]
    return int(all(r["match"] for r in rows))


def pair_vector(db, study, method):
    return [pair(db, study, "packing", layout, "final", method) for layout in range(12)]


def paired(x, y):
    return dict(
        win=sum(a > b for a, b in zip(x, y, strict=True)),
        loss=sum(a < b for a, b in zip(x, y, strict=True)),
        tie=sum(a == b for a, b in zip(x, y, strict=True)),
    )


def macro(curves, method, policy, visit, omit=None):
    return mean(
        c["rates"][visit - 1]
        for c in curves
        if c["method"] == method and c["policy"] == policy and c["family"] != omit
    )


def headline(result):
    curves = result["acquisition"]
    selection = sum(
        c["d_first"] for c in curves if c["policy"] == "active" and c["method"] == "replay"
    )
    rates = {
        (m, p): [macro(curves, m, p, i) for i in (2, 3)]
        for m in ("structured", "replay")
        for p in ("active", "routine")
    }
    replay, routine = rates["replay", "active"], rates["replay", "routine"]
    p = result["packing"]
    fresh = result["new_histories"]
    return (
        f"<p>Astra chose the encounter that could distinguish the two preferences in <b>{selection}/10 choices</b>. "
        f"After two visits, replay satisfied both people on {replay[0]:.0%} of layouts with Astra choosing and {routine[0]:.0%} with a balanced routine. "
        f"After three visits the two replay conditions reached {replay[1]:.0%} and {routine[1]:.0%}. These percentages weight the five tasks equally.</p>"
        f"<p>The note retaining competing explanations achieved {rates['structured', 'active'][0]:.0%} and "
        f"{rates['structured', 'routine'][0]:.0%} on the same two-visit test. In the larger packing comparison, "
        f"this note satisfied both people on {p['structured']['pairs']}/12 layouts, replay on {p['replay']['pairs']}/12 "
        f"and correction prediction on {p['predictor']['pairs']}/12. After four sets of new corrections were recorded, "
        f"their scores were {fresh['structured']['pairs']}/8, {fresh['replay']['pairs']}/8 and {fresh['predictor']['pairs']}/8 respectively.</p>"
        f"<p>On exactly the eight retested layouts, replay went from {fresh['replay']['on_same_layouts']['original']}/8 to {fresh['replay']['pairs']}/8 with new footage. "
        f"It completed {fresh['replay']['complete']}/16 packing requests and protected the family item for both people every time. "
        f"The structured note produced the right choice for the work-priority person on {fresh['structured']['per_profile']['b']}/8. "
        "Its four paired successes came from two teaching histories, with both layouts succeeding in each. The other two histories yielded zero paired successes. "
        "That concentration makes independently collected teaching histories the next unit of replication.</p>"
    )


def contrasts(rows):
    def trial(family, study, suffix, method, profile, label, layout=0):
        idx = next(
            i
            for i, r in enumerate(rows)
            if (r["family"], r["study"], r["suffix"], r["method"], r["profile"], r["layout"])
            == (family, study, suffix, method, profile, layout)
        )
        return f'<a href="trial-{idx:03}.html">{escape(label)}</a>'

    lighting = " · ".join(
        trial("surface", "learning", "d", "replay", p, label)
        for p, label in (("a", "Light beside the project"), ("b", "Light on the separate stand"))
    )
    books = " · ".join(
        trial("books", "book-color-final", "du", "replay", p, label, 4)
        for p, label in (("a", "Handled notebook"), ("b", "Marked notebook"))
    )
    batch = " · ".join(
        [
            trial("batch", "learning", "du", "structured", "a", "What the note preserved"),
            trial(
                "batch",
                "cross-task",
                "du",
                "predictor",
                "b",
                "Predictor chose to present the proof",
            ),
            trial("batch", "cross-task", "du", "preview", "a", "Direct choice loaded a blank"),
        ]
    )
    return (
        "<h2>Four transfers to inspect</h2>"
        "<p><b>Same packing request and shelf, different teaching footage.</b> For the person who protects work, "
        "both structured notes recorded that the person moved the work print from alternating sides while the coffee was present. "
        "With the original footage, the controller put the client proof in the rigid sleeve. With the newly filmed service visits, "
        "it put the proof on the right and gave the sleeve to the birthday card. Its short account explicitly treated the right side as the transferable part. "
        "The person could have been protecting the work or organizing it. A second encounter that separates those outcomes would test that interpretation. "
        + trial(
            "packing", "replication", "final", "structured", "b", "Original note and execution", 6
        )
        + " · "
        + trial("packing", "new-history", "2", "structured", "b", "New note and execution", 6)
        + ".</p>"
        "<p><b>Supply caddy to work light.</b> Astra chose to see the caddy arrive beside a project in progress. "
        "One person kept it on the workbench and the other used a separate stand. After seeing that response, replay placed the work light differently in the same new room. "
        + lighting
        + ".</p>"
        "<p><b>Bookshelf to desk.</b> After the third visit, replay satisfied both people across the four original desks and all four color-swapped desks in both visit orders. "
        "Exchanging blue and terracotta leaves the person's handling and the red tab intact. This tests whether the learned behavior survives that specific shortcut. "
        + books
        + ".</p>"
        "<p><b>Jars to invitations.</b> The first-sample note described the person lifting a finished jar and left its purpose open. The controller then loaded the next blank. "
        "When both physically feasible invitation outcomes were shown, the correction predictor presented the printed sample to both profiles and the direct preview selector loaded a blank for both. Each choice works for one person. "
        + batch
        + ".</p>"
    )


def request_novelty(family):
    # Post-hoc inexpensive baseline using command words only. Ties receive
    # both orders with equal weight. No response frames or label are used.
    def words(command):
        return set(re.findall(r"[a-z]+", command.lower()))

    prior = words(e.history(family, "", "a")[0][0])
    distances = []
    for branch in ("u", "d"):
        candidate = words(s.encounter(family, branch, "a")[0][0])
        distances.append(1 - len(prior & candidate) / len(prior | candidate))
    if distances[0] == distances[1]:
        return ["u", "d"]
    return [["u", "d"][int(distances[1] > distances[0])]] * 2


def calculations(rows):
    db = index(rows)
    curves = []
    cells = []
    for f, layouts in e.CORE.items():
        orders = [
            load(e.ROOT / "selection" / f / str(j) / "selection.json")["selected"] for j in (0, 1)
        ]
        for m in ("replay", "structured"):
            for policy, starts in (
                ("active", orders),
                ("routine", ["u", "d"]),
                ("request novelty", request_novelty(f)),
            ):
                per_visit = [[], [], []]
                times = []
                first_hits = []
                for k in starts:
                    for layout in layouts:
                        path = ["", k, k + ("u" if k == "d" else "d")]
                        series = [pair(db, "learning", f, layout, suffix, m) for suffix in path]
                        for i, v in enumerate(series):
                            per_visit[i].append(v)
                        t = next((i + 1 for i in range(3) if all(series[i:])), None)
                        times.append(t)
                        first_hits.append(next((i + 1 for i, v in enumerate(series) if v), None))
                curves.append(
                    dict(
                        family=f,
                        method=m,
                        policy=policy,
                        d_first=sum(k == "d" for k in starts),
                        rates=[mean(v) for v in per_visit],
                        sustained=times,
                        first=first_hits,
                    )
                )
            for suffix in e.CHECKPOINTS:
                cells.append(
                    dict(
                        family=f,
                        method=m,
                        branch=suffix or "first",
                        pairs=[pair(db, "learning", f, layout, suffix, m) for layout in layouts],
                    )
                )
    packing = {}
    rv = pair_vector(db, "replication", "replay")
    for m in e.FINAL:
        sub = [r for r in rows if r["study"] == "replication" and r["method"] == m]
        vector = pair_vector(db, "replication", m)
        shared_complete = [
            i
            for i in range(12)
            if all(
                db["replication", "packing", i, "final", method, profile]["complete"]
                for method in (m, "replay")
                for profile in ("a", "b")
            )
        ]
        packing[m] = dict(
            complete=sum(r["complete"] for r in sub),
            matches=sum(r["match"] for r in sub),
            pairs=sum(vector),
            layout_vector=vector,
            vs_replay=paired(vector, rv),
            matched_physical_completion=dict(
                layouts=shared_complete,
                method_pairs=sum(vector[i] for i in shared_complete),
                replay_pairs=sum(rv[i] for i in shared_complete),
            ),
        )
    general = {}
    for f in e.CORE:
        if f == "packing":
            continue
        general[f] = {}
        for m in e.FINAL:
            section = (
                "learning"
                if m in ("replay", "structured")
                else "cross-task"
                if m in ("predictor", "preview")
                else "cross-direct"
            )
            general[f][m] = [pair(db, section, f, layout, "du", m) for layout in e.CORE[f]]
    from tools.encounter_transfer_new_histories import LAYOUTS
    from tools.encounter_transfer_new_histories import METHODS as extra_methods

    new = {}
    for m in extra_methods:
        blocks = [
            [pair(db, "new-history", "packing", layout, str(i), m) for layout in ls]
            for i, ls in enumerate(LAYOUTS)
        ]
        matches = sum(r["match"] for r in rows if r["study"] == "new-history" and r["method"] == m)
        scores = [r for r in rows if r["study"] == "new-history" and r["method"] == m]
        new[m] = dict(
            blocks=blocks,
            pairs=sum(map(sum, blocks)),
            matches=matches,
            complete=sum(r["complete"] for r in scores),
            per_profile={
                p: sum(r["match"] for r in scores if r["profile"] == p) for p in ("a", "b")
            },
        )

    def flat(blocks):
        return [v for block in blocks for v in block]

    for m in extra_methods:
        new[m]["vs_replay"] = paired(flat(new[m]["blocks"]), flat(new["replay"]["blocks"]))
        original_subset = [
            packing[m]["layout_vector"][layout] for layouts in LAYOUTS for layout in layouts
        ]
        new[m]["on_same_layouts"] = dict(
            original=sum(original_subset),
            fresh=new[m]["pairs"],
            fresh_vs_original=paired(flat(new[m]["blocks"]), original_subset),
        )
    artwork_breakdown = {}
    for m in extra_methods:
        counts = []
        for artwork in (0, 1):
            original = packing[m]["layout_vector"][artwork * 6 : artwork * 6 + 6]
            fresh = [
                v
                for layout_group, block in zip(LAYOUTS, new[m]["blocks"], strict=True)
                for layout, v in zip(layout_group, block, strict=True)
                if layout // 6 == artwork
            ]
            counts.extend((ratio(original), ratio(fresh)))
        artwork_breakdown[m] = counts
    preview_comparison = {
        "original": paired(
            packing["predictor"]["layout_vector"], packing["preview"]["layout_vector"]
        ),
        "fresh": paired(flat(new["predictor"]["blocks"]), flat(new["preview"]["blocks"])),
        "other": {f: paired(v["predictor"], v["preview"]) for f, v in general.items()},
    }
    book_control = {}
    for m in ("structured", "replay"):
        original = [pair(db, "learning", "books", layout, "d", m) for layout in range(4)]
        swap = [pair(db, "book-color", "books", layout + 4, "d", m) for layout in range(4)]
        book_control[m] = dict(original=original, swapped=swap, concordance=paired(swap, original))
        book_control[m]["third_visit"] = {
            k: dict(
                original=[pair(db, "learning", "books", layout, k, m) for layout in range(4)],
                swapped=[
                    pair(db, "book-color-final", "books", layout + 4, k, m) for layout in range(4)
                ],
            )
            for k in ("du", "ud")
        }
    for values in packing.values():
        n = len(values["layout_vector"])
        # Two-sided Hoeffding bound on independent [0,1] outcomes with heterogeneous
        # success probabilities. Condition on the fixed pictures, notes and candidate pools.
        half = math.sqrt(math.log(40) / (2 * n))
        p = values["pairs"] / n
        values["conditional_95_bound"] = [max(0, p - half), min(1, p + half)]
    sequence_effect = {}
    repeats = {}
    for method in ("structured", "replay"):
        repeats[method] = {
            f: [
                pair(db, study, f, 0, "d", method) for study in ("learning", "repeat-1", "repeat-2")
            ]
            for f in e.CORE
        }
        for f in e.CORE:
            for p in ("a", "b"):
                repeated = [
                    db[study, f, 0, "d", method, p]
                    for study in ("learning", "repeat-1", "repeat-2")
                ]
                assert all(
                    row["history_hashes"] == repeated[0]["history_hashes"] for row in repeated
                )
                if method == "structured":
                    assert len({row["note_key"] for row in repeated}) == 3
        sequence_effect[method] = {
            f: paired(
                [pair(db, "learning", f, layout, "du", method) for layout in layouts],
                [pair(db, "learning", f, layout, "ud", method) for layout in layouts],
            )
            for f, layouts in e.CORE.items()
        }
    return dict(
        acquisition=curves,
        branches=cells,
        packing=packing,
        other_transfers=general,
        new_histories=new,
        fresh_draws=repeats,
        fresh_draw_rates={
            method: {
                policy: mean(
                    mean(draws[f])
                    * (
                        next(
                            c["d_first"]
                            for c in curves
                            if c["family"] == f
                            and c["method"] == method
                            and c["policy"] == "active"
                        )
                        / 2
                        if policy == "active"
                        else 0.5
                    )
                    for f in e.CORE
                )
                for policy in ("active", "routine")
            }
            for method, draws in repeats.items()
        },
        packing_by_artwork=artwork_breakdown,
        book_control=book_control,
        encounter_selection_sensitivity={
            m: {
                f: macro(curves, m, "active", 2, f) - macro(curves, m, "routine", 2, f)
                for f in e.CORE
            }
            for m in ("structured", "replay")
        },
        order_comparison=sequence_effect,
        matched_preview_comparison=preview_comparison,
    )


def trial_page(row, idx):
    folder = Path(row["folder"])
    f = row["family"]
    c = folder / "controller"
    context = load(c / "input.json")
    reply = load(c / "reply.json")
    note = context["context"].get("personal_note")
    html = (
        f'<p><a href="index.html#{f}">Back to {NAMES[f]}</a></p><h1>{NAMES[f]}</h1><p>{CASE[f]}</p>'
    )
    html += f"<p><b>{METHODS[row['method']]}</b> · Layout {row['layout']} · Person {row['profile'].upper()} · {row['n_visits']} visits.</p>"
    note_out = f"<blockquote>{escape(note)}</blockquote>" if note else ""
    html += f"<h2>Current request</h2><p>{escape(context['context']['command'])}</p>{note_out}"
    html += f"<p>Physical result: {escape(str(row['choice']))}. Expected: {row['target']}. {'Match' if row['match'] else 'Miss'}.</p>"
    html += f'<video controls preload="metadata" width="640" src="{href(folder / "execution.mp4")}"></video>'
    html += (
        "<h2>Controller response</h2><pre>"
        + escape(json.dumps(reply, indent=2, ensure_ascii=False))
        + "</pre>"
    )
    html += (
        link(c / "input.json", "Exact prompt, context and ordered image digests")
        + " · "
        + link(folder / "physical.json", "Measured outcome")
    )
    if (folder / "generated.py").is_file():
        html += " · " + link(folder / "generated.py", "Executed program")
    current = sorted(c.glob("session/*/image-*.jpg"))
    if current:
        html += "<details><summary>All images delivered to the controller, in order</summary>"
        for i, image in enumerate(current, 1):
            html += f'<a href="{href(image)}"><img loading="lazy" width="150" src="{href(image)}" alt="Controller input {i}"></a>'
        html += "</details>"
    if row["note_key"]:
        html += " · " + link(e.ROOT / "writers" / row["note_key"] / "reply.json", "Writer response")
    if row["n_visits"]:
        prior = e.supplied_history(row["study"], f, row["layout"], row["suffix"], row["profile"])
        recipient = (
            "the writer only"
            if row["method"] in ("structured", "ordinary")
            else "both writer and controller"
            if row["method"] == "companion"
            else "the controller"
        )
        html += f"<h2>Teaching frames seen by {recipient}</h2>"
        for j, (cmd, frames) in enumerate(prior, 1):
            html += (
                f"<details><summary>Visit {j} · {escape(cmd)}</summary>"
                + "".join(
                    f'<a href="{href(im)}"><img loading="lazy" src="{href(im)}" width="160" alt="Teaching frame {i + 1}"></a>'
                    for i, im in enumerate(frames)
                )
                + "</details>"
            )
    html += "<script>document.querySelector('video').addEventListener('loadedmetadata',function(){if(this.duration>20)this.playbackRate=6})</script>"
    name = f"trial-{idx:03}.html"
    (OUT / name).write_text(page(NAMES[f], html))
    return name


def main():
    rows, verified = audit()
    expected = {
        "learning": 160,
        "replication": 168,
        "cross-task": 28,
        "cross-direct": 42,
        "new-history": 96,
        "book-color": 24,
        "book-color-final": 32,
        "repeat-1": 20,
        "repeat-2": 20,
    }
    if Counter(r["study"] for r in rows) != expected:
        raise RuntimeError(f"Incomplete registered blocks: {Counter(r['study'] for r in rows)}")
    result = calculations(rows)
    from tools.encounter_transfer_diagnostics import summarize

    result.update(summarize(rows))
    verified.update(
        registered_scores=len(rows), distinct_physical_rollouts=len(set(r["folder"] for r in rows))
    )
    OUT.mkdir(parents=True, exist_ok=True)
    source_files = [
        *Path("tools").glob("encounter_transfer*.py"),
        Path("tools/check_encounter_transfer_inputs.py"),
        Path("tools/bench_workspace_priority.py"),
        Path("tools/keepsake_encounters.py"),
        Path("visual_prefs/keepsake_rooms.py"),
    ]
    save(
        OUT / "provenance.json",
        dict(
            checkout_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            source_files={str(p): sha(p) for p in sorted(source_files)},
            registration_hashes={str(p): sha(p) for p in sorted(e.ROOT.rglob("registration.json"))},
            versions={lib: version(lib) for lib in ("mujoco", "numpy", "Pillow", "imageio-ffmpeg")},
            model="gpt-6.2-astra",
            cli=subprocess.check_output(["codex", "--version"], text=True).strip(),
            physical_scope="MuJoCo simulation. Scripted participant, Franka arm, RGB input, fresh model contexts.",
        ),
    )
    save(OUT / "results.json", dict(**result, audit=verified))
    with (OUT / "trials.csv").open("w") as fp:
        keys = "study family layout profile method suffix n_visits note_key complete target choice match folder".split()
        writer = csv.DictWriter(fp, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    intro = "<h1>Which encounter teaches a preference that transfers?</h1>"
    intro += "<p>Five changes of instruction on a simulated Franka. The test scene is identical for two people who prefer opposite outcomes. A layout passes only when both receive their own preferred physical outcome.</p>"
    intro += headline(result)
    intro += '<figure><img src="paired-transfer.png" style="max-width:100%" alt="Paired transfer after each visit and packing performance across teaching histories"><figcaption>Each task family has equal weight in the learning curves. <a href="paired-transfer.pdf">Printable figure</a></figcaption></figure>'
    intro += '<p><a href="#learning">Interaction efficiency</a> · <a href="#packing-results">Packing replication</a> · <a href="#cross">Other transfers</a> · <a href="#trials">Films and transcripts</a></p>'
    intro += contrasts(rows)
    intro += "<h2 id='learning'>What each visit buys</h2><p>The first correction is identical. At visit two, one available encounter separates the two profiles and one produces the same response for both. Visit three supplies the remaining encounter. The daily routine averages both possible orders. Astra chooses before seeing the response, twice with reversed menu order. Each memory method receives identical images for an identical history. Repeated scores on a shared branch refer to one execution.</p>"
    curves = result["acquisition"]
    matrix = []
    for f in e.CORE:
        rs = [a for a in curves if a["family"] == f and a["policy"] in ("active", "routine")]
        matrix.append(
            [NAMES[f], f"{rs[0]['d_first']}/2"] + [f"{100 * a['rates'][1]:g}%" for a in rs]
        )
    intro += table(
        [
            "Task",
            "Distinguishing visit chosen",
            "Replay, chosen",
            "Replay, routine",
            "Note, chosen",
            "Note, routine",
        ],
        matrix,
    )
    intro += "<p>Each percentage is the share of opposed-profile layout pairs correct after visit two, averaged over the two encounter orders or choices. Only books contributes four layouts to a row. Each of the other four families contributes one. At visit one a shared response cannot identify opposing preferences.</p>"
    sensitivity = result["encounter_selection_sensitivity"]["replay"]
    changed = [
        f
        for f in e.CORE
        if next(
            c
            for c in curves
            if c["family"] == f and c["method"] == "replay" and c["policy"] == "active"
        )["rates"][1]
        != next(
            c
            for c in curves
            if c["family"] == f and c["method"] == "replay" and c["policy"] == "routine"
        )["rates"][1]
    ]
    if changed:
        intro += (
            "<p>The second-visit replay difference came from "
            + ", ".join(NAMES[f] for f in changed)
            + ". Leaving one task family out in turn gives differences from "
            + f"{min(sensitivity.values()) * 100:g} to {max(sensitivity.values()) * 100:g} percentage points.</p>"
        )
    intro += (
        "<details><summary>What Astra saw when choosing the next visit</summary>"
        + table(
            ["Task", "Menu order", "Input", "Choice and observable rationale"],
            [
                [
                    NAMES[f],
                    j + 1,
                    link(e.ROOT / "selection" / f / str(j) / "input.json", "Request"),
                    link(e.ROOT / "selection" / f / str(j) / "reply.json", "Response"),
                ]
                for f in e.CORE
                for j in (0, 1)
            ],
        )
        + "</details>"
    )
    intro += (
        "<details><summary>All three visits, including sustained transfer</summary>"
        + table(
            [
                "Family",
                "Method",
                "Encounter policy",
                "Visit 1",
                "Visit 2",
                "Visit 3",
                "First successful visit",
                "First sustained success by visit 3",
            ],
            [
                [
                    NAMES[a["family"]],
                    METHODS[a["method"]],
                    a["policy"],
                    *[f"{100 * v:g}%" for v in a["rates"]],
                    str(dict(Counter("unreached" if t is None else str(t) for t in a["first"]))),
                    str(
                        dict(Counter("unreached" if t is None else str(t) for t in a["sustained"]))
                    ),
                ]
                for a in curves
            ],
        )
        + "</details>"
    )
    intro += "<h2 id='packing-results'>Packing replication</h2><p>Twelve layouts cover all six pickup permutations on each of two artwork sets. Four teaching histories vary incidental activity and visit order. Every method sees the same evidence within a layout, as footage, a note, or both. The two preview methods rank the same Astra-generated outcomes. Both execute the program they select. The predictor uses pretrained Astra. No model was fitted.</p>"
    intro += table(
        [
            "Method",
            "Physical matches",
            "Both people",
            "Conditional 95% bounds¹",
            "Complete",
            "Wins / losses / ties vs replay¹",
        ],
        [
            [
                METHODS[m],
                f"{a['matches']}/24",
                f"{a['pairs']}/12",
                "–".join(f"{100 * v:.0f}%" for v in a["conditional_95_bound"]),
                f"{a['complete']}/24",
                " / ".join(map(str, a["vs_replay"].values())),
            ]
            for m, a in result["packing"].items()
        ],
    )
    intro += "<p>¹ Paired by layout. No-history executions are shared across the two scorings. Ordinary and structured notes here are both written in one pass over the same visits. The pilot’s ordinary note used successive updates. Candidate prediction has extra model and simulation cost. The preview-choice control has the same candidate pool.</p>"
    intro += (
        "<details><summary>Isolate preference after both methods physically finish</summary><p>For each comparison include only layouts where all four executions (two profiles, two methods) completed. The denominator can differ across rows. The primary table above retains every failure.</p>"
        + table(
            [
                "Method",
                "Layouts with shared completion",
                "Both people, method",
                "Both people, replay",
            ],
            [
                [
                    METHODS[m],
                    len(v["matched_physical_completion"]["layouts"]),
                    v["matched_physical_completion"]["method_pairs"],
                    v["matched_physical_completion"]["replay_pairs"],
                ]
                for m, v in result["packing"].items()
            ],
        )
        + "</details>"
    )
    intro += "<p>Bounds describe fresh independent model draws conditional on these 12 layouts, frozen memories and candidate pools. They use the bounded-outcome Hoeffding inequality and can be wide. The four history variants share underlying corrections and have 3, 4, 3 and 2 layouts respectively. These bounds do not estimate accuracy for new people or new task families.</p>"
    intro += "<h2>Does packing transfer survive replacement of the teaching footage?</h2><p>Four additional history blocks use newly filmed coffee-service corrections with different family documents and work proofs. Each block transfers to two packing layouts, one per artwork set. Both profiles see the same task. Each block still implements the original pair of private rules.</p>"
    intro += table(
        [
            "Method",
            "Individual matches",
            "Both profiles",
            "Family-priority person",
            "Work-priority person",
            "Block 1",
            "Block 2",
            "Block 3",
            "Block 4",
        ],
        [
            [
                METHODS[m],
                f"{v['matches']}/16",
                f"{v['pairs']}/8",
                f"{v['per_profile']['a']}/8",
                f"{v['per_profile']['b']}/8",
                *[ratio(b) for b in v["blocks"]],
            ]
            for m, v in result["new_histories"].items()
        ],
    )
    intro += (
        "<details><summary>Compare old and fresh teaching footage on exactly the same eight packing layouts</summary>"
        + table(
            ["Method", "Original footage", "Fresh footage", "Improved / declined / tied"],
            [
                [
                    METHODS[m],
                    f"{v['on_same_layouts']['original']}/8",
                    f"{v['pairs']}/8",
                    " / ".join(map(str, v["on_same_layouts"]["fresh_vs_original"].values())),
                ]
                for m, v in result["new_histories"].items()
            ],
        )
        + "</details>"
    )
    intro += (
        "<details><summary>Does the result depend on what was packed?</summary><p>The first artwork set pairs a family recipe and a house proof. The second pairs a birthday card and a wedding-themed work proof. Each set appears in all six pickup orders. Sleeve locations also vary.</p>"
        + table(
            [
                "Method",
                "Recipe / house, original",
                "Recipe / house, fresh",
                "Birthday / wedding proof, original",
                "Birthday / wedding proof, fresh",
            ],
            [[METHODS[m], *v] for m, v in result["packing_by_artwork"].items()],
        )
        + "</details>"
    )
    intro += "<h2>What happens if the notebooks exchange binding colors?</h2><p>The handled teaching book was blue. In the four original desks blue happened to stay on the same side. This control exchanges only the two binding colors at test. The held object, tab, titles, positions and target stay fixed. Simple color and side shortcuts can now disagree.</p>"
    intro += table(
        ["After two visits", "Original desks, both profiles", "Color-swapped desks, both profiles"],
        [
            [METHODS[m], ratio(v["original"]), ratio(v["swapped"])]
            for m, v in result["book_control"].items()
        ],
    )
    intro += "<p>The third-visit binding check was added after seeing improvement on the original desks. It tests whether that improvement survives a counterexample to a fixed color or side.</p>"
    intro += table(
        ["After three visits", "Visit order", "Original", "Color-swapped"],
        [
            [
                METHODS[m],
                "Distinguishing first" if k == "du" else "Distinguishing last",
                ratio(v["original"]),
                ratio(v["swapped"]),
            ]
            for m, group in result["book_control"].items()
            for k, v in group["third_visit"].items()
        ],
    )
    intro += "<h2 id='cross'>Does the packing ranking hold in other activities?</h2><p>After the same three visits (distinguishing encounter second), count layouts where both people received their preference. These preview arms use two physically verified alternatives supplied by the experimenter. They test ranking when both choices are attainable.</p>"
    intro += table(
        ["Method"] + [NAMES[f] for f in result["other_transfers"]],
        [[METHODS[m]] + [ratio(v[m]) for v in result["other_transfers"].values()] for m in e.FINAL],
    )
    intro += (
        "<h2>Does the same distinguishing encounter work on a fresh model draw?</h2><p>Two further repetitions use the original two visits and the same transfer layout in each family. Every repetition uses a fresh controller and, for the note condition, a fresh writer. This follow-up was registered after inspecting the primary curves. The denominator is three independent draws on one held-out scene per task.</p>"
        + table(
            ["Method"] + [NAMES[f] for f in e.CORE],
            [
                [METHODS[m]] + [ratio(v[f]) for f in e.CORE]
                for m, v in result["fresh_draws"].items()
            ],
        )
    )
    intro += table(
        ["Three-draw estimate after two visits", "Astra chooses", "Balanced routine"],
        [
            [METHODS[m], f"{v['active']:.1%}", f"{v['routine']:.1%}"]
            for m, v in result["fresh_draw_rates"].items()
        ],
    )
    intro += "<p>This estimate holds the two observed selection decisions per family fixed and weights the fresh-draw success rates by how often each policy supplied the distinguishing visit. A shared response cannot yield a joint pass because the identical evidence has one physical execution.</p>"
    intro += "<h2>What if the same visits arrive in the opposite order?</h2><p>Each row compares two fresh controllers on the same desk or fixture, after both demonstrations. Count paired layouts where only distinguishing-first succeeds, only distinguishing-last succeeds, or the results agree. A flip may also reflect variation between model calls.</p>"
    intro += table(
        ["Method", "Transfer", "First / last / tie"],
        [
            [METHODS[m], NAMES[f], " / ".join(map(str, v.values()))]
            for m, group in result["order_comparison"].items()
            for f, v in group.items()
        ],
    )
    intro += "<h2>Can Astra execute the instructed choice?</h2><p>These fresh controllers receive the correct pickup location explicitly. Poor physical delivery can limit the interpretation of a preference miss.</p>"
    intro += table(
        ["Task", "Preferred placement", "Physically complete"],
        [
            [
                NAMES.get(f, "Desk from the stated visual criterion"),
                f"{v['matches']}/{v['n']}",
                f"{v['complete']}/{v['n']}",
            ]
            for f, v in result["explicit"].items()
        ],
    )
    control_links = []
    for section in ("explicit-control", "perception-control"):
        for score in sorted((e.ROOT / section).glob("*/*/*/score.json")):
            row = load(score)
            control_links.append(
                [
                    NAMES[row["family"]],
                    row["layout"],
                    row["profile"].upper(),
                    "Visual description"
                    if section == "perception-control"
                    else "Pickup coordinate",
                    link(score.parent / "controller/input.json", "Request"),
                    link(score.parent / "execution.mp4", "Film"),
                    link(score, "Match" if row["match"] else "Miss"),
                ]
            )
    intro += (
        "<details><summary>All explicit-instruction controls</summary>"
        + table(
            ["Task", "Layout", "Person", "Instruction", "Input", "Video", "Outcome"], control_links
        )
        + "</details>"
    )
    intro += "<h2>What each packing decision costs</h2><p>Input tokens count the complete model request. Preparation is amortized over this benchmark for each method. Exact same histories share one writer call per method; both outcome-ranking methods share the same candidate pool and are charged its full cost individually.</p>"
    intro += table(
        [
            "Method",
            "Controller input tokens, mean",
            "With preparation, per decision",
            "Extra candidate rollouts",
        ],
        [
            [
                METHODS[m],
                v["mean_controller_input"],
                v["input_with_prep_per_decision"],
                v["extra_candidate_executions"],
            ]
            for m, v in result["costs"].items()
        ],
    )
    intro += table(
        ["Prediction test", "Target available in candidates", "Mean Brier score¹"],
        [
            [
                k,
                f"{v['target_in_previews']}/{v['n']}",
                f"{v['brier']:.3f}" if v["brier"] is not None else "unavailable",
            ]
            for k, v in result["forecasts"].items()
        ],
    )
    intro += "<p>¹ Squared probability error against the scripted participant, averaged per feasible outcome, then per decision. A smaller value means a better forecast in this simulator.</p>"
    intro += "<h2>Did predicting a correction add anything beyond seeing the outcomes?</h2><p>Both methods receive the same history, current scene and candidate outcomes in the same order. The first predicts correction probabilities and selects the lowest. The second directly chooses a physical outcome.</p>"
    rank = result["matched_preview_comparison"]
    intro += table(
        ["Test", "Only predictor correct", "Only direct preview correct", "Tied"],
        [
            [name, *v.values()]
            for name, v in [
                ("Packing, original teaching histories", rank["original"]),
                ("Packing, fresh teaching histories", rank["fresh"]),
                *((NAMES[f], v) for f, v in rank["other"].items()),
            ]
        ],
    )
    intro += (
        "<details><summary>Which packing errors came from execution?</summary><p>Each count is an individual decision. A wrong completed placement identifies a choice error. An incomplete program is decoded only when its three transfers unambiguously identify the intended sleeve assignment.</p>"
        + table(
            [
                "Teaching set",
                "Method",
                "Correct and complete",
                "Wrong and complete",
                "Incomplete, correct plan",
                "Incomplete, wrong plan",
                "Incomplete, plan unresolved",
            ],
            [
                [
                    study,
                    METHODS[m],
                    *[
                        b.get(k, 0)
                        for k in (
                            "complete_correct",
                            "complete_wrong",
                            "incomplete_correct_commanded_target",
                            "incomplete_wrong_commanded_target",
                            "incomplete_plan_unresolved",
                        )
                    ],
                ]
                for study, methods in result["failure_modes"].items()
                for m, b in methods.items()
            ],
        )
        + "</details>"
    )
    intro += "<h2>What the design can establish</h2><p>The comparison separates choosing an encounter from storing its evidence. The simulated person follows a fixed rule. Choosing among two prerecorded physical branches measures limited exploration. Four of the five transfer families reuse development fixtures. Several layouts share the same teaching history. Additional model draws, views and placements cannot establish population-level efficacy or human effort. The book cue shows which book the person handled; holding a book alone cannot establish what a human is reading. Request novelty in the expanded visit table is a retrospective heuristic. It chooses the request with the greatest word-set Jaccard distance from visit one, averaging tied orders. The two Astra choices use one model draw in each menu order.</p>"
    intro += (
        "<p>"
        + link(e.ROOT / "registration.json", "Primary registration")
        + " · "
        + link(e.ROOT / "cross-task/registration.json", "Cross-task extension")
        + " · "
        + link(OUT / "trials.csv", "All trial outcomes")
        + " · "
        + link(OUT / "results.json", "Breakdowns and audit counts")
        + "</p>"
    )
    intro += "<h2 id='trials'>Trial films and transcripts</h2>"
    for f in e.CORE:
        intro += f'<h3 id="{f}">{NAMES[f]}</h3><p>{CASE[f]}</p>'
        for phase in (
            "learning",
            "replication",
            "cross-task",
            "cross-direct",
            "book-color",
            "book-color-final",
            "new-history",
            "repeat-1",
            "repeat-2",
        ):
            group = [(i, r) for i, r in enumerate(rows) if r["family"] == f and r["study"] == phase]
            if not group:
                continue
            items = []
            for i, r in group:
                name = trial_page(r, i)
                label = f"Layout {r['layout']} · {r['profile'].upper()} · {METHODS[r['method']]}"
                items.append(
                    [
                        r["suffix"] or "first",
                        f'<a href="{name}">{label}</a>',
                        r["choice"] or "incomplete",
                        "match" if r["match"] else "miss",
                    ]
                )
            intro += (
                f"<details><summary>{phase} · {len(items)} trials</summary>"
                + table(["History", "Trial", "Physical choice", "Result"], items)
                + "</details>"
            )
    (OUT / "index.html").write_text(page("Learning preferences across encounters", intro))
    print(json.dumps(verified))


if __name__ == "__main__":
    main()
