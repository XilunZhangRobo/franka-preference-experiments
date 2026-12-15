"""Score physical choices against both the cold controller and the one-visit controller."""

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from html import escape
from pathlib import Path
from statistics import median
from zipfile import ZIP_STORED, ZipFile

from tools.check_repeated_evidence import verify_turn
from tools.keepsake_report import LocalReferences, page
from tools.replay_load import BLOCKS, LOADS, ROOT, TASKS, current, history, target
from tools.replay_load_visits import FAMILIES
from visual_prefs.interaction_study import load, sha

DEST = Path("reports/replay-load")
NAMES = {
    "packing": "Packing a keepsake or a work proof",
    "material": "Presenting paper samples",
    "batch": "Continuing an invitation print run",
    "workspace": "Setting up the desk",
    "surface": "Positioning the work light",
}
SCENES = {
    "packing": (
        "During coffee, the person moves one of two papers away from the mug.",
        "One rigid sleeve and three papers. A wants the birthday card protected. B wants the current work proof protected.",
    ),
    "material": (
        "The person changes how names are presented during an upholstery comparison.",
        "Two paper finishes for invitations. A wants to compare appearance with labels covered. B wants to see the identities.",
    ),
    "batch": (
        "The person reacts during a three-jar labeling job.",
        "The first invitation is ready. A wants to inspect a finished sample. B wants the robot to load the next blank.",
    ),
    "workspace": (
        "The person rearranges workbooks during a shelving task.",
        "One writing mat and two notebooks. The pottery notebook is the target for A and the gardening notebook for B.",
    ),
    "surface": (
        "The person moves a supply caddy during a prior setup.",
        "Place a light for upcoming work. A wants it on the bench and B on the stand.",
    ),
}


def levels(data):
    extra = {int(row["dose"]) for row in data.values() if row["dose"].isdigit()}
    return sorted(set(LOADS) | extra)


def choices(root=None, references=None):
    results = {}
    for f in sorted((root or ROOT / "trials").glob("*/*/*/*/score.json")):
        s = load(f)
        for p in ("a", "b") if s["profile"] == "shared" else (s["profile"],):
            result = s["physical"]
            desired = target(s["task"], p)
            row = dict(
                task=s["task"],
                profile=p,
                block=s["block"],
                dose=s["dose"],
                choice=result["choice"],
                complete=bool(result["task_complete"]),
                target=desired,
                match=bool(result["task_complete"] and result["choice"] == desired),
                images=s["images"],
                input_tokens=s["tokens"],
                source=str(f.parent),
            )
            results[s["task"], p, s["block"], s["dose"]] = row
    for (t, p, b, d), s in results.items():
        comparison = references if references is not None else results
        cold = comparison.get((t, p, b, "cold"))
        clean = comparison.get((t, p, b, "0"))
        if cold:
            s["same_cold"] = cold["choice"] == s["choice"] and cold["complete"] == s["complete"]
            s["harm_vs_cold"] = cold["match"] and not s["match"]
            s["rescue_vs_cold"] = not cold["match"] and s["match"]
            s["different_wrong"] = not s["same_cold"] and not s["match"] and not cold["match"]
        if clean:
            s["lost_clean"] = clean["match"] and not s["match"]
    return results


def grouped(data, t, d):
    return [v for (task, _, _, dose), v in data.items() if (task, dose) == (t, d)]


def score(rows):
    return sum(r["match"] for r in rows)


def breakdown(data, t):
    clean = grouped(data, t, "0")
    if len(clean) != 6:
        return "One-visit baseline pending"
    if score(clean) < 5:
        return "One-visit baseline below the prerequisite (5/6)"
    flags = []
    for n in levels(data)[1:]:
        rows = grouped(data, t, str(n))
        if len(rows) != 6:
            continue
        losers = {r["block"] for r in rows if r.get("lost_clean", False)}
        if score(clean) - score(rows) >= 2 and len(losers) >= 2:
            flags.append(n)
    if flags:
        return f"First flagged at +{flags[0]}; " + (
            "also observed at " + ", ".join(f"+{n}" for n in flags[1:])
            if len(flags) > 1
            else "no higher-load confirmation"
        )
    return "No flagged drop among completed loads"


def charts(data, randomized):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loads = levels(data)

    def draw(ax, t):
        cold = grouped(data, t, "cold")
        if len(cold) == 6:
            ax.axhline(score(cold), ls="--", color="#747981", lw=1.15)
        numbers = []
        values = []
        for i, n in enumerate(loads):
            row = grouped(data, t, str(n))
            if len(row) == 6:
                numbers.append(i)
                values.append(score(row))
        ax.plot(numbers, values, marker="o", color="#0b6456", lw=2.5)
        random_x, random_y = [], []
        for i, n in enumerate(loads):
            rr = grouped(randomized if n else data, t, str(n))
            if len(rr) == 6:
                random_x.append(i)
                random_y.append(score(rr))
        if len(random_x) > 1:
            ax.plot(
                random_x, random_y, color="#6850a0", ls=":", lw=2.2, marker="s", mfc="none", ms=8
            )
        background = grouped(data, t, "background")
        if len(background) == 6:
            ax.scatter(
                loads.index(100), score(background), marker="x", s=62, color="#ae4f24", zorder=4
            )
        for x, y in zip(numbers, values):
            ax.annotate(
                str(y), (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9
            )
        ax.set_title(NAMES[t], loc="left", fontsize=12)
        ax.set_xticks(range(len(loads)), list(map(str, loads)))
        ax.set_xlim(-0.3, len(loads) - 0.7)
        ax.set_ylim(-0.35, 6.9)
        ax.set_yticks(range(7))
        ax.grid(axis="y", alpha=0.17)
        ax.spines[["right", "top"]].set_visible(False)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.9), sharey=True, layout="constrained")
    for t, ax in zip(TASKS, axes.flat):
        draw(ax, t)
        single, line = plt.subplots(figsize=(6, 3.8), layout="constrained")
        draw(line, t)
        line.set_xlabel("Additional corrections from other tasks")
        line.set_ylabel("Physical matches out of six")
        single.savefig(DEST / f"{t}.png", dpi=160)
        plt.close(single)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.02,
        0.8,
        "Green circles · first, middle, last\nPurple squares · randomized slots\nGray dashes · no history\nOrange × · 100 unrelated visits only\n\nTwo profiles × three backgrounds\nSix physical decisions per point",
        va="top",
        fontsize=12,
        transform=axes.flat[-1].transAxes,
    )
    fig.supxlabel("Additional corrections from other tasks (tested levels)", fontsize=12)
    fig.supylabel("Preference-matched physical outcomes, out of six", fontsize=12)
    fig.savefig(DEST / "five-tasks.png", dpi=165)
    fig.savefig(DEST / "five-tasks.pdf")
    plt.close(fig)


def use_media(path):
    folder = DEST / "media"
    folder.mkdir(exist_ok=True)
    dest = folder / (sha(path) + path.suffix)
    if not dest.is_file():
        try:
            os.link(path, dest)
        except OSError:
            shutil.copyfile(path, dest)
    return str(dest.relative_to(DEST))


def trial_page(folder, prefix="", position=None):
    record = load(folder / "score.json")
    physical = record["physical"]
    turn = folder / "controller"
    th, n = verify_turn(turn)
    assert record["thread"] == th and record["images"] == n
    packet = load(turn / "input.json")
    man = load(folder / "manifest.json")
    t, p, b, d = [record[k] for k in ("task", "profile", "block", "dose")]
    assert man["order"] == history(t, p, b, d, position)
    ctx, opening, _ = current(t)
    wanted = [ROOT / "visits" / k / "visit.jpg" for k in man["order"]] + opening
    assert packet["hashes"] == man["hashes"] == [sha(f) for f in wanted]
    assert (
        packet["context"]["command"] == ctx["command"] and "personal_note" not in packet["context"]
    )
    answer = load(turn / "reply.json")
    request = next(
        q.parent / "prompt.txt"
        for q in sorted(turn.glob("session/*/request.json"))
        if [i["sha256"] for i in load(q)["images"]] == packet["hashes"]
        and load(q)["context"] == packet["context"]
    )
    text = f'<a href="{t}.html">Task results</a><p>“{escape(ctx["command"])}”</p><p>Measured choice · {escape(str(physical["choice"]))}. Physical completion · {physical["task_complete"]}. Input · {record["images"]} images, {record["tokens"]} tokens.</p>'
    if position is not None:
        text += f"<p>Randomized placement · relevant visit {position + 1} of {len(man['order'])}. The block name identifies the original background order.</p>"
    video = folder / "execution.mp4"
    if video.is_file():
        text += f'<video controls preload="metadata" onloadedmetadata="if(this.duration>20)this.playbackRate=6" src="{use_media(video)}"></video>'
    text += (
        "<p>"
        + escape(str(answer.get("account", "")))
        + "</p><details><summary>Program and measured result</summary><pre>"
        + escape(str(answer.get("program", "")) + "\n" + json.dumps(physical, indent=2))
        + "</pre></details>"
    )
    text += (
        "<details><summary>Exact request and all images in delivery order</summary><pre>"
        + escape(request.read_text())
        + "</pre>"
    )
    for i, f in enumerate(wanted, 1):
        link = use_media(f)
        text += (
            f'<a href="{link}"><img width="120" loading="lazy" src="{link}" alt="Image {i}"></a>'
        )
    text += "</details>"
    slug = f"{prefix}{t}-{d}-{b}-{p}.html"
    (DEST / slug).write_text(page(NAMES[t] + f" · {d} · {b} · {p}", text))
    return slug


def examples(data, task, high):
    """Use the first block/profile satisfying each comparison, in the registered order."""
    if not high:
        return ""
    candidates = [
        (
            data.get((task, p, b, str(high))),
            data.get((task, p, b, "0")),
            data.get((task, p, b, "cold")),
        )
        for b in BLOCKS
        for p in ("a", "b")
    ]
    comparisons = (
        (
            "A previously correct replay returns to a wrong cold choice",
            lambda r, prev: prev["match"] and not r["match"] and r["same_cold"],
        ),
        ("A correct cold choice becomes a miss", lambda r, prev: r["harm_vs_cold"]),
        ("History corrects a cold miss", lambda r, prev: r["rescue_vs_cold"]),
    )
    details = []
    seen = set()
    for title, matches in comparisons:
        for r, prev, cold in candidates:
            if not (r and prev and cold) or r["source"] in seen or not matches(r, prev):
                continue
            seen.add(r["source"])
            links = []
            for label, row in (("No history", cold), ("One relevant visit", prev), (f"+{high}", r)):
                folder = Path(row["source"])
                t, d, b, p = folder.parts[-4:]
                links.append(
                    f'<a href="{t}-{d}-{b}-{p}.html">{label} · {escape(str(row["choice"]))}</a>'
                )
            details.append(
                f"<p><b>{title}</b><br>Profile {r['profile'].upper()}, {r['block']} block. "
                + " → ".join(links)
                + ".</p>"
            )
            break
    return "<h2>Compare the same decision</h2>" + "".join(details) if details else ""


def matched_pairs(data, doses):
    text = "<h2>Did the histories distinguish the two people?</h2><table><tr><th>History</th><th>Both targets matched</th><th>Same physical choice</th><th>Targets reversed</th><th>Other or incomplete</th></tr>"
    for d in doses:
        counts = [0, 0, 0, 0]
        for t in TASKS:
            for b in BLOCKS:
                a, z = (data.get((t, p, b, d)) for p in ("a", "b"))
                if not a or not z:
                    continue
                if a["match"] and z["match"]:
                    index = 0
                elif not a["complete"] or not z["complete"]:
                    index = 3
                elif a["choice"] == z["choice"]:
                    index = 1
                elif a["choice"] == z["target"] and z["choice"] == a["target"]:
                    index = 2
                else:
                    index = 3
                counts[index] += 1
        label = {
            "cold": "No history",
            "background": "100 unrelated only",
            "0": "Relevant visit only",
        }.get(d, f"+{d}")
        text += f"<tr><th>{label}</th>" + "".join(f"<td>{v}</td>" for v in counts) + "</tr>"
    return (
        text
        + "</table><p>Each row has up to 15 pairs across five tasks and three order blocks. In a loaded pair the current scene and all background visits are identical. Only the relevant teaching sheet changes. For no-history and unrelated-only controls, one choice is shared by both people by construction.</p>"
    )


def gallery():
    bank = {}
    for f in sorted((ROOT / "visits").glob("*/visit.json")):
        visit = load(f)
        if "seed" in visit:
            bank.setdefault(visit["family"], {}).setdefault(visit["image"], f)
    text = '<a href="index.html">Results</a><p>These are simulated corrections to the Franka. Each sheet shows the original camera evidence in reading order. Below each example, the private action labels are provided for inspection. Astra received the command and images.</p>'
    for fam in FAMILIES:
        path = next(iter(bank[fam].values()))
        visit = load(path)
        link = use_media(path.with_name("visit.jpg"))
        text += f'<h2>{escape(fam.replace("-", " ").title())}</h2><p>“{escape(visit["command"])}”</p><a href="{link}"><img style="width:100%;max-width:520px" alt="Four frames of the physical correction" src="{link}"></a><p>Robot choice · {escape(visit["robot_choice"])}. Participant correction · {escape(visit["expected"])}. {len(bank[fam])} distinct sheets across the full bank.</p>'
    text += "<h2>Composition of a long history</h2><p>In addition to four archived encounters from other transfer families, these scripts recur in different seeded arrangements. The table gives the actual counts for packing, middle position, at the largest completed load. Every included image is byte-distinct.</p>"
    files = [
        f for f in (ROOT / "trials/packing").glob("*/middle/b/score.json") if f.parts[-4].isdigit()
    ]
    if files:
        selected = max(files, key=lambda f: int(f.parts[-4]))
        counts = Counter(
            load(ROOT / "visits" / key / "visit.json").get("family", "archived task visits")
            for key in load(selected.parent / "manifest.json")["order"]
            if key != "packing-b"
        )
        text += (
            "<table><tr><th>Other-task visits</th><th>Count</th></tr>"
            + "".join(f"<tr><td>{escape(k)}</td><td>{v}</td></tr>" for k, v in counts.most_common())
            + "</table>"
        )
    (DEST / "visits.html").write_text(page("What did the additional history show?", text))


def packing_refinement():
    source = ROOT / "packing-refinement/trials/packing"
    text = '<a href="index.html">Five-task study</a> · <a href="packing.html">Original packing trials</a><p>The original packing run went from 6/6 matches with one relevant visit to 3/6 at +8, then 5/6 at +32. This prompted an independent set of controller draws at smaller increments. The inputs at +0 and +8 are exact repeats. All other inputs use prefixes of those same backgrounds. These trials are separate from the main figure.</p>'
    text += "<table><tr><th>Additional visits</th><th>Family keepsake</th><th>Current work proof</th><th>All matches</th><th>Original</th></tr>"
    links = []
    for n in (0, 1, 2, 4, 8):
        scores = {"a": [], "b": []}
        originals = []
        entries = []
        for f in sorted((source / str(n)).glob("*/*/score.json")):
            result = load(f)
            p, b = result["profile"], result["block"]
            physical = result["physical"]
            ok = physical["task_complete"] and physical["choice"] == target("packing", p)
            scores[p].append(ok)
            if n in (0, 8):
                old = load(ROOT / "trials/packing" / str(n) / b / p / "score.json")["physical"]
                originals.append(old["task_complete"] and old["choice"] == target("packing", p))
            slug = trial_page(f.parent, "repeat-")
            entries.append(f'<a href="{slug}">{b} · {p} · {"match" if ok else "miss"}</a>')
        records = [scores["a"], scores["b"], scores["a"] + scores["b"], originals]
        text += (
            f"<tr><th>+{n}</th>"
            + "".join(f"<td>{sum(rr)}/{len(rr)}</td>" if rr else "<td>—</td>" for rr in records)
            + "</tr>"
        )
        links.append(f"<p><b>+{n}</b> · " + " · ".join(entries) + "</p>")
    text += "</table><h2>Fresh programs and input histories</h2>" + "".join(links)
    (DEST / "packing-refinement.html").write_text(
        page("Packing between zero and eight additional corrections", text)
    )


def camera_only():
    text = '<a href="index.html">Five-task study</a><p>In the main experiment, Astra received the command from each historical visit. These can help it find a relevant image in a long history. Here only the numeric visit boundaries and camera sheets remain. Each comparison uses the same images, current request and motor interface. Each cell is two people with opposing preferences and a single fresh draw per person, with the relevant visit midway through the history.</p>'
    text += "<table><tr><th>Task</th><th>One visit · with commands</th><th>One visit · images only</th><th>+420 · with commands</th><th>+420 · images only</th></tr>"
    links = []
    total = [0] * 4
    for t in TASKS:
        counts = []
        for d in ("0", "420"):
            for plain in (False, True):
                base = ROOT / ("camera-only/trials" if plain else "trials")
                matches = []
                for p in ("a", "b"):
                    folder = base / t / d / "middle" / p
                    physical = load(folder / "score.json")["physical"]
                    matches.append(physical["task_complete"] and physical["choice"] == target(t, p))
                    slug = trial_page(folder, "image-") if plain else f"{t}-{d}-middle-{p}.html"
                    links.append(
                        f'<li><a href="{slug}">{NAMES[t]} · +{d} · {"images only" if plain else "with commands"} · {p.upper()} · {"match" if matches[-1] else "miss"}</a></li>'
                    )
                counts.append(sum(matches))
        total = [a + b for a, b in zip(total, counts, strict=True)]
        text += f"<tr><th>{NAMES[t]}</th>" + "".join(f"<td>{x}/2</td>" for x in counts) + "</tr>"
    text += (
        "<tr><th>Across tasks</th>" + "".join(f"<td>{x}/10</td>" for x in total) + "</tr></table>"
    )
    text += "<h2>Compare each input and rollout</h2><ul>" + "".join(links) + "</ul>"
    (DEST / "camera-only.html").write_text(page("Does the historical task command help?", text))
    return total


def build(final=False):
    DEST.mkdir(parents=True, exist_ok=True)
    data = choices()
    randomized = choices(ROOT / "random-position/trials", references=data)
    charts(data, randomized)
    total = len({r["source"] for r in data.values()})
    loads = levels(data)
    doses = ("cold", *map(str, loads), "background")
    text = f"<p>{total} fresh Astra programs in the five-task comparison. Each task gives two simulated people the same scene and command. Only their earlier response differs. Every solid-line point keeps that response and adds other physical corrections, with the relevant visit early, midway or last. The simulator scores the released objects. The primary trials include the ordinary household request accompanying each historical visit.</p>"
    text += '<img style="width:100%;height:auto" src="five-tasks.png" alt="Five curves of matched physical choices by number of unrelated corrections"><p><a href="five-tasks.pdf">Printable figure</a> · <a href="observations.csv">Five-task scores (CSV)</a></p>'
    if final:
        from tools.replay_load_position_report import position_report

        text += position_report(data, randomized)
    completed = [n for n in loads if all(len(grouped(data, t, str(n))) == 6 for t in TASKS)]
    if completed:
        n = max(completed)
        high = [r for r in data.values() if r["dose"] == str(n)]
        clean = [r for r in data.values() if r["dose"] == "0"]
        text += f"<h2>What changed at +{n}</h2><p>Across the five tasks, Astra matched the person in {score(high)}/30 decisions with the longer history and {score(clean)}/{len(clean)} with the single relevant visit. Against the same task’s cold decision, it kept the same physical outcome in {sum(r.get('same_cold', False) for r in high)}/30, changed a correct default to a miss in {sum(r.get('harm_vs_cold', False) for r in high)}, and changed a cold miss to a match in {sum(r.get('rescue_vs_cold', False) for r in high)}. {sum(r.get('different_wrong', False) for r in high)} changed to another wrong outcome. Each comparison uses independent model draws. Matching a cold action does not reveal whether Astra internally ignored the history.</p>"
        tokens = [r["input_tokens"] for r in high if r["input_tokens"] is not None]
        if tokens:
            text += f"<p>At +{n}, the actual requests used {min(tokens):,}–{max(tokens):,} input tokens including images, task text and system overhead. Those outcomes came from programs the simulator executed. Delivery alone says little about how well Astra used an individual correction.</p>"
    rows = []
    for t in TASKS:
        tasktext = (
            '<a href="index.html">Study overview</a><p>' + escape(breakdown(data, t)) + "</p>"
        )
        tasktext += f'<p>{escape(" ".join(SCENES[t]))}</p><p>Current request · “{escape(current(t)[0]["command"])}”</p><img style="width:100%;max-width:620px" src="{t}.png" alt="Physical matches at each load"><p>The dashed line is the cold baseline. The orange cross marks the 100-visit background-only control.</p>'
        tasktext += "<table><tr><th>Added visits</th><th>Matched</th><th>Both profiles correct</th><th>Same outcome as cold</th><th>Cold correct → wrong</th><th>Cold wrong → correct</th><th>Changed, both wrong</th><th>Incomplete</th><th>Median input tokens</th></tr>"
        vals = []
        for d in doses:
            rr = grouped(data, t, d)
            lbl = (
                "No history"
                if d == "cold"
                else ("100, relevant visit removed" if d == "background" else f"+{d}")
            )
            s = f"{score(rr)}/{len(rr)}" if rr else "—"
            vals.append(s)
            if not rr:
                continue
            paired = [[r for r in rr if r["block"] == b] for b in BLOCKS]
            met = [
                s,
                str(sum(len(pair) == 2 and all(r["match"] for r in pair) for pair in paired))
                + "/"
                + str(sum(len(pair) == 2 for pair in paired)),
            ] + [
                str(sum(r.get(k, False) for r in rr))
                for k in ("same_cold", "harm_vs_cold", "rescue_vs_cold", "different_wrong")
            ]
            met += [
                str(sum(not r["complete"] for r in rr)),
                f"{median(r['input_tokens'] for r in rr):,.0f}"
                if all(r["input_tokens"] is not None for r in rr)
                else "unavailable",
            ]
            tasktext += f"<tr><th>{lbl}</th>" + "".join(f"<td>{k}</td>" for k in met) + "</tr>"
        tasktext += "</table>"
        tasktext += "<details><summary>Where the relevant correction appeared</summary><table><tr><th>Added visits</th><th>First</th><th>Middle</th><th>Last</th></tr>"
        for n in loads:
            groups = [[r for r in grouped(data, t, str(n)) if r["block"] == b] for b in BLOCKS]
            tasktext += (
                f"<tr><th>+{n}</th>"
                + "".join(
                    f"<td>{score(rr)}/{len(rr)}</td>" if rr else "<td>—</td>" for rr in groups
                )
                + "</tr>"
            )
        tasktext += "</table><p>Each column scores two people. Each position block also has its own background order. With one visit, all three columns use identical inputs for a given person.</p></details>"
        if final:
            tasktext += f'<p><a href="randomized.html#{t}">Randomized positions and paired rollouts for this task</a>.</p>'
            tasktext += examples(data, t, max(loads))
            if t == "packing":
                tasktext += '<p><a href="packing-refinement.html">Fresh follow-up at 0, 1, 2, 4 and 8 added visits</a>.</p>'
                tasktext += '<h2>Two ways the +8 packing run went wrong</h2><p>In the <a href="packing-8-middle-b.html">middle-position work-first trial</a>, Astra described the chair proof between the mug and the family postcard. It interpreted this as protecting family keepsakes and put the birthday card in the sleeve. In the <a href="packing-8-late-b.html">last-position trial</a>, its account identified the proof on the pad and explicitly assigned the new client mark-up to the sleeve. Its Python moved the center pickup to the left sleeve. The center pickup was the birthday card. Both received the same physical miss, but the second account and program disagree. The <a href="packing-0-late-b.html">one-visit comparison</a> shows the correct placement with the same apparatus.</p>'
            tasktext += "<h2>Physical trials</h2>"
            for d in doses:
                tasktext += f"<details><summary>{d} · individual decisions</summary><ul>"
                for source in sorted({r["source"] for r in grouped(data, t, d)}):
                    f = Path(source)
                    slug = trial_page(f)
                    rr = [r for r in grouped(data, t, d) if r["source"] == source]
                    s = rr[0]
                    tasktext += (
                        f'<li><a href="{slug}">{s["block"]} · '
                        + ", ".join(
                            f"{x['profile']} {'match' if x['match'] else 'miss'}" for x in rr
                        )
                        + f" · {s['choice']}</a></li>"
                    )
                tasktext += "</ul></details>"
        (DEST / f"{t}.html").write_text(page(NAMES[t], tasktext))
        rows.append(
            f'<tr><th><a href="{t}.html">{NAMES[t]}</a></th>'
            + "".join(f"<td>{s}</td>" for s in vals)
            + "<td>"
            + escape(breakdown(data, t))
            + "</td></tr>"
        )
    text += (
        "<table><tr><th>Transfer task</th>"
        + "".join(
            f"<th>{s}</th>"
            for s in (
                "Cold",
                "Only relevant",
                *(f"+{n}" for n in loads if n),
                "Only background",
                "Load sensitivity",
            )
        )
        + "</tr>"
        + "".join(rows)
        + "</table>"
    )
    text += matched_pairs(data, doses)
    background = [r for r in data.values() if r["dose"] == "background" and r["profile"] == "a"]
    if len(background) == 15:
        changed = [r for r in background if not r["same_cold"]]
        text += f"<p>With only 100 unrelated corrections, {len(changed)} of the 15 physical choices differed from the matched no-history choice. The opposite profiles receive identical inputs in this control. A switch between the two allowed placements therefore helps one person and hurts the other. The paired total alone hides these switches.</p>"
    text += "<p>Every added visit shows the simulated participant responding physically after a robot action. The pool includes handoffs, gift finishing, scent, food texture, lighting, approach side and material order, plus four visits drawn from the other transfer-task families. We sampled four frames per visit. Different layouts can repeat the same underlying preference. This is a constructed history. The task templates, people, and repeated position blocks limit population-level claims.</p>"
    text += "<p>The threshold was specified before examining loaded outcomes. A task first needs five of six matches with one relevant visit. A flagged load loses at least two net matches in at least two placement blocks. The cold column scores each of three decisions twice against opposite profiles. Compare gains and losses per person to determine what happened when methods share an aggregate score. A mechanical failure is separately identified. A request that could not be delivered does not produce a physical decision.</p>"
    text += "<p>The five tasks each have one current layout. Position and background order vary together across three blocks. Judges use the released, settled objects. Both people see the same unrelated visits within a block. Four camera frames summarize each encounter, and the earlier household simulator and the five task fixtures have different visual styles. These measurements describe the tested replay encoding and action interfaces.</p>"
    if (ROOT / "extension-design.json").is_file():
        text += "<p>The original schedule ended at +200. A capacity probe reported 126,637 input tokens at that load, so a supplementary near-window condition was scheduled using the same histories as prefixes. The supplementary length was selected using input size.</p>"
    if final:
        gallery()
        packing_refinement()
        total_control = camera_only()
        with (DEST / "followups.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(
                (
                    "study",
                    "task",
                    "dose",
                    "profile",
                    "block",
                    "choice",
                    "target",
                    "complete",
                    "match",
                    "input_tokens",
                    "trial",
                )
            )
            for study, prefix in (("packing-refinement", "repeat"), ("camera-only", "image")):
                for file in sorted((ROOT / study / "trials").glob("*/*/*/*/score.json")):
                    row = load(file)
                    t, d, b, p = file.parent.parts[-4:]
                    result = row["physical"]
                    wanted = target(t, p)
                    w.writerow(
                        (
                            study,
                            t,
                            d,
                            p,
                            b,
                            result["choice"],
                            wanted,
                            result["task_complete"],
                            result["task_complete"] and result["choice"] == wanted,
                            row["tokens"],
                            f"{prefix}-{t}-{d}-{b}-{p}.html",
                        )
                    )
        text += '<p><a href="followups.csv">Both follow-up experiments (CSV)</a>.</p>'
        text += f'<p>Removing the historical task commands gave {total_control[3]}/10 preference matches in the middle-position comparison at +420, versus {total_control[2]}/10 with the commands present. With only the relevant visit, these scores were {total_control[1]}/10 and {total_control[0]}/10. <a href="camera-only.html">Inspect the controlled image-only comparison</a>.</p>'
        text += '<p><a href="packing-refinement.html">Packing follow-up with 30 additional fresh decisions at shorter lengths</a>.</p>'
        text += '<p><a href="visits.html">Inspect the household corrections and the composition of a long history</a>.</p>'
        audit_path = ROOT / "audit.json"
        if audit_path.is_file():
            shutil.copyfile(audit_path, DEST / "audit.json")
            text += '<p><a href="audit.json">Verified input and physical replay checks</a>.</p>'
    write_outputs(data, text)
    if final:
        archive()
    print(f"{total} unique scored decisions in {DEST}", flush=True)


def write_outputs(data, body):
    keys = (
        "task",
        "profile",
        "block",
        "dose",
        "choice",
        "target",
        "complete",
        "match",
        "same_cold",
        "harm_vs_cold",
        "rescue_vs_cold",
        "different_wrong",
        "lost_clean",
        "images",
        "input_tokens",
        "source",
    )
    with (DEST / "observations.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(data.values())
    out = DEST / "index.tmp"
    out.write_text(page("When does a long history of corrections change Astra’s decision?", body))
    out.replace(DEST / "index.html")


def archive():
    files = {*DEST.glob("*.html")}
    for p in list(files):
        refs = LocalReferences()
        refs.feed(p.read_text())
        for link in refs.paths:
            dest = DEST / link
            assert dest.is_file(), dest
            files.add(dest)
    out = DEST.with_suffix(".zip")
    temp = out.with_suffix(".zip.tmp")
    with ZipFile(temp, "w", ZIP_STORED) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(DEST))
    with ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(out)
    print("Verified and bundled", len(files), "files.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    build(args.final)
