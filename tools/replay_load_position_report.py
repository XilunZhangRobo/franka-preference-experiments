"""Summarize matched physical controllers under the pre-generated randomized assignments."""

import csv
import shutil
from collections import Counter

from tools.replay_load_positions import DEST as RUN
from tools.replay_load_positions import LEVELS
from tools.replay_load_report import DEST, NAMES, TASKS, grouped, load, page, score, trial_page


def position_report(fixed, randomized):
    assignments = load(RUN / "design.json")["assignments"]
    shutil.copyfile(RUN / "design.json", DEST / "slot-assignments.json")
    content = '<a href="index.html">Study overview</a><p>Before running these controllers, we randomly assigned three background orders to the first, middle and final thirds of each history. Within each third we drew a slot uniformly. Slot 1 means the first historical visit. People A and B share a slot and identical background images. Each fixed/random pair changes the position of the relevant visit and uses fresh model draws.</p><p><a href="slot-assignments.json">Prospective position assignments and seed</a> · <a href="randomized.csv">Per-trial results and matched cold choices</a></p>'
    overview = (
        "<h2>Randomizing where the relevant visit appears</h2><p>The second sweep adds 150 fresh trials. Each cell below is six choices, two people with opposite preferences across three randomly assigned slots. The plotted purple line shares the original single-visit endpoint.</p><table><tr><th>Transfer task</th>"
        + "".join(f"<th>+{n}</th>" for n in LEVELS)
        + "</tr>"
    )
    with (DEST / "randomized.csv").open("w") as out:
        csvout = csv.writer(out)
        csvout.writerow(
            (
                "task",
                "additional_visits",
                "profile",
                "background_order",
                "slot_one_based",
                "band",
                "target",
                "physical_choice",
                "complete",
                "match",
                "cold_choice",
                "same_cold",
                "harm_vs_cold",
                "rescue_vs_cold",
                "original_fixed_slot",
                "original_fixed_choice",
                "input_tokens",
                "rollout",
            )
        )
        for t in TASKS:
            content += f'<h2 id="{t}">{NAMES[t]}</h2><table><tr><th>Added visits</th><th>Relevant slot (of total visits)</th><th>Profile A</th><th>Profile B</th><th>Original fixed-position choices (A, B)</th></tr>'
            overview += f'<tr><th><a href="randomized.html#{t}">{NAMES[t]}</a></th>'
            for n in LEVELS:
                rows = grouped(randomized, t, str(n))
                overview += f"<td>{score(rows)}/{len(rows)}</td>"
                for row in sorted(
                    (r for r in assignments if r["task"] == t and r["added"] == n),
                    key=lambda r: r["slot"],
                ):
                    b, slot = row["background_block"], row["slot"]
                    cells = []
                    originals = []
                    for p in ("a", "b"):
                        k = t, p, b, str(n)
                        r = randomized[k]
                        original = fixed[k]
                        slug = trial_page(RUN / "trials" / t / str(n) / b / p, "random-", slot - 1)
                        cells.append(
                            f'<td><a href="{slug}">{r["choice"]} · {"match" if r["match"] else "miss"}</a></td>'
                        )
                        originals.append(f'<a href="{t}-{n}-{b}-{p}.html">{original["choice"]}</a>')
                        original_slot = {"early": 1, "middle": n // 2 + 1, "late": n + 1}[b]
                        csvout.writerow(
                            (
                                t,
                                n,
                                p,
                                b,
                                slot,
                                row["band"],
                                r["target"],
                                r["choice"],
                                r["complete"],
                                r["match"],
                                fixed[t, p, b, "cold"]["choice"],
                                r["same_cold"],
                                r["harm_vs_cold"],
                                r["rescue_vs_cold"],
                                original_slot,
                                original["choice"],
                                r["input_tokens"],
                                slug,
                            )
                        )
                    content += (
                        f"<tr><th>+{n}</th><td>{slot} of {n + 1}</td>"
                        + "".join(cells)
                        + "<td>"
                        + ", ".join(originals)
                        + "</td></tr>"
                    )
            content += "</table>"
            overview += "</tr>"
    overview += "</table>"
    summary = "<h2>Does placement change which person Astra gets right?</h2><table><tr><th>Added visits</th><th>Correct in both runs</th><th>Correct only at fixed slot</th><th>Correct only at random slot</th><th>Miss in both</th><th>Matches with relevant visit in each random third (early / middle / late)</th></tr>"
    for n in LEVELS:
        pairs = Counter()
        bands = [0, 0, 0]
        for row in assignments:
            if row["added"] != n:
                continue
            for p in ("a", "b"):
                k = row["task"], p, row["background_block"], str(n)
                first, new = fixed[k]["match"], randomized[k]["match"]
                pairs[first, new] += 1
                bands[row["band"] - 1] += new
        summary += (
            f"<tr><th>+{n}</th>"
            + "".join(
                f"<td>{pairs[pat]}</td>"
                for pat in ((True, True), (True, False), (False, True), (False, False))
            )
            + "<td>"
            + " / ".join(str(x) for x in bands)
            + " (each out of 10)</td></tr>"
        )
    content += (
        summary
        + "</table><p>Each matched pair uses fresh model draws. The small number of slots per task limits how precisely we can estimate a position effect.</p>"
    )
    high = [r for r in randomized.values() if r["dose"] == str(max(LEVELS))]
    counts = Counter(
        {
            k: sum(r[k] for r in high)
            for k in ("same_cold", "harm_vs_cold", "rescue_vs_cold", "different_wrong")
        }
    )
    overview += f'<p>At +420, randomized replay matched {score(high)}/30 preferences. Compared with the cold rollout, {counts["same_cold"]}/30 kept the same physical outcome, {counts["harm_vs_cold"]} changed a correct choice to a miss, {counts["rescue_vs_cold"]} changed a miss to a match, and {counts["different_wrong"]} changed between two wrong outcomes. <a href="randomized.html">Exact slots and paired videos</a>.</p>'
    (DEST / "randomized.html").write_text(page("Randomized demonstration positions", content))
    return overview + "<h2>Original fixed-position comparison</h2>"
