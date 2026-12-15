"""Build a local evidence index of executed policies, prompts, films, and note checkpoints."""

import hashlib
import json
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

from visual_prefs.interaction_study import save

ROOT = Path("runs/repeated-five-v1")
REVIEW_DIRS = ("cycles", "cycles-single", "cycles-excerpt")
SOURCES = {
    "books": (
        "Books",
        "Three current reads belong together on Matt’s left.",
        "runs/accessible_shelf/trials/books-203-teach",
    ),
    "coffee": (
        "Coffee and photograph",
        "Carry the drink clear of the exposed print.",
        "runs/accessible-coffee/teach-210-empty",
    ),
    "fabric": (
        "Fabric comparison",
        "Present three samples for a visual comparison with their identifiers concealed.",
        "runs/accessible_fabric/trials/teach-empty",
    ),
    "jars": (
        "Preserve jars",
        "Show Matt the first finished jar of each design before continuing that batch.",
        "runs/accessible-jars/trials/teach-empty-after-placement",
    ),
    "game": (
        "Paused board game",
        "Clear the table while preserving the boats’ live arrangement.",
        "runs/accessible-game/code/teach-83-empty",
    ),
}
SEEDS = {
    "books": ["3207", "3433"],
    "coffee": ["3432", "3433"],
    "jars": ["0-4", "2-3"],
    "fabric": ["7201", "7202"],
    "game": ["7201", "7202"],
}
COMMANDS = {
    "books": "Shelve the books.",
    "coffee": "Bring my terracotta cup to the round coaster across from it.",
    "fabric": "Set out three fabric samples on the counter so I can choose between them.",
    "jars": "Finish labeling both batches of preserves.",
    "game": "Put the game away.",
}


def read(path):
    return json.loads(path.read_text())


def url(p):
    return quote(os.path.relpath(p, ROOT), safe="/-._")


def link(p, title):
    return f'<a href="{url(p)}">{escape(title)}</a>' if p.is_file() else ""


def score(folder, family):
    for name in ("done.json", "score.json", "result.json"):
        path = folder / name
        if path.is_file():
            data = read(path)
            physical = data.get("completed", data.get("task_complete"))
            m = data.get("match", data.get("preference_match"))
            if isinstance(physical, bool) and isinstance(m, bool):
                return dict(physical=physical, match=physical and m, path=str(path))
    return None


def opening_note(family):
    base = ROOT / family
    if family == "coffee":
        return base / "common-opening/frozen-note.md"
    if family == "jars":
        return Path("runs/accessible-jars/audit/note.md")
    if family == "books":
        return base / "source/note.md"
    return base / "opening-note.md"


def probes(family, arm, visit, note):
    base = ROOT / family / "probes"
    if family == "coffee":
        key = base / ("empty" if visit in (0, 1) else arm) / f"visit-{max(1, visit)}"
    else:
        if family == "books":
            note = note.strip()
        h = hashlib.sha256(note.encode()).hexdigest()
        size = {"books": 20, "fabric": 18, "game": 18, "jars": 16}[family]
        key = base / (h[:size] if note or family in ("fabric", "game") else "empty")
    return [score(key / s, family) for s in SEEDS[family]]


def tally(rows):
    done = [r for r in rows if r]
    if not done:
        return "Pending"
    return f"{sum(r['match'] for r in done)} / {len(done)}" + (
        " · one pending" if len(done) == 1 else ""
    )


def learning_detail(family, arm, folder, old, new):
    """Describe the physical response and note decision for this encounter."""
    parent = folder.parent
    visit = folder.name.split("-")[-1]
    setup = parent / f"setup-{visit}" if family == "jars" else folder / "setup"
    choices = [
        folder / "selector/reply.json",
        setup / "selector/reply.json",
        setup / "model/reply.json",
        setup / "choice-1/reply.json",
    ]
    items = []
    if arm.startswith("active"):
        for source in choices:
            if source.is_file():
                choice = read(source)
                reason = choice.get("reason", choice.get("rationale", ""))
                if reason:
                    items.append(
                        f"<p><strong>Why Astra chose this setup</strong> — {escape(str(reason))}</p>"
                    )
                break
    for src in [
        folder / "setup-score.json",
        setup / "stage.json",
        setup / "setup.json",
        folder / "setup.json",
    ]:
        if src.is_file():
            items.append(f"<p>{link(src, 'Measured starting arrangement')}</p>")
            break
    if new.exists() and old.exists():
        before, after = old.read_text().strip(), new.read_text().strip()
        label = (
            "The written note stayed the same."
            if before == after
            else "The visual review revised the written note."
        )
        items.append(f"<p>{label}</p>")
    return "".join(items)


def decisions(folder):
    turns = []
    for packet in sorted(folder.rglob("input.json")):
        if "previous-physical-recordings" in packet.parts:
            continue
        data = read(packet)
        if "instruction" not in data:
            continue
        reply = packet.parent / "reply.json"
        requests = list((packet.parent / "session").glob("*/request.json"))
        images = []
        if requests:
            manifest = requests[-1]
            images = [
                link(manifest.parent / x["file"], str(i + 1))
                for i, x in enumerate(read(manifest)["images"])
            ]
        header = " · ".join(packet.parent.relative_to(folder).parts)
        answer = link(reply, "Original reply") if reply.exists() else ""
        turns.append(
            f"<details><summary>{escape(header or 'Model turn')}</summary><p>{link(packet, 'Exact instructions and context')} · {answer} · Camera inputs {' '.join(images)}</p><pre>{escape(json.dumps(read(reply), indent=2, ensure_ascii=False)) if reply.exists() else 'Awaiting a verified model reply.'}</pre></details>"
        )
    return "".join(turns)


def recordings(folder):
    media = []
    for path in sorted(folder.rglob("poses.npz")):
        if "previous-physical-recordings" in path.parts:
            continue
        d = path.parent
        meta = next(
            (
                d / kind / "render.json"
                for kind in REVIEW_DIRS
                if (d / kind / "render.json").is_file()
            ),
            None,
        )
        name = " · ".join(d.relative_to(folder).parts) or "Encounter"
        if meta and (movie := meta.parent / "review.mp4").is_file():
            cut = " excerpt" if "excerpt" in meta.parent.name else ""
            label = f"{name} · Cycles{cut} {read(meta)['playback_speed']:g}×"
            media.append(
                f'<details><summary>{escape(label)}</summary><video controls preload="none" src="{url(movie)}"></video></details>'
            )
        raw = d / "execution.mp4"
        if raw.is_file() and raw.stat().st_size > 64:
            media.append(
                f"<details><summary>{escape(name)} · full simulator recording</summary>"
                f'<video controls preload="none" data-native="true" src="{url(raw)}"></video></details>'
            )
    return "".join(f"<div>{item}</div>" for item in media)


def generate():
    data = {}
    parts = []
    head = []
    for f, (title, rule, src) in SOURCES.items():
        root = ROOT / f
        arms = ["active", "routine" if f in ("books", "coffee") else "daily"]
        if f == "books" and (root / "active-recovery").is_dir():
            arms[0] = "active-recovery"
        initial = opening_note(f)
        records = []
        baseline = probes(f, "empty", 0, "")
        original = (
            probes(f, "opening", 1, initial.read_text()) if initial.exists() else [None, None]
        )
        evidence = []
        final = []
        for arm in arms:
            for visit in (2, 3):
                vf = root / arm / f"visit-{visit}"
                attempt = vf if f == "jars" else vf / "attempt"
                result = score(attempt, f)
                note = vf / {"jars": "learned-note.md", "coffee": "frozen-note.md"}.get(
                    f, "note.md"
                )
                pair = probes(f, arm, visit, note.read_text()) if note.exists() else [None, None]
                records.append(
                    dict(
                        arm=arm,
                        visit=visit,
                        attempt=result,
                        probes=pair,
                        note=str(note) if note.exists() else None,
                    )
                )
                h = (
                    "Astra chooses · revised setup grip"
                    if arm == "active-recovery"
                    else "Astra chooses"
                    if arm == "active"
                    else "Daily routine"
                )
                if visit == 3:
                    final.append(tally(pair))
                txt = (
                    "Awaiting a scored attempt"
                    if result is None
                    else (
                        "Matched"
                        if result["match"]
                        else "Completed, preference missed"
                        if result["physical"]
                        else "Physical task incomplete"
                    )
                )
                evdirs = (
                    [root / arm / f"setup-{visit}"] if arm == "active" and f == "jars" else []
                ) + [vf]
                links = [
                    link(p, n)
                    for p, n in [
                        (note, "Frozen note"),
                        (Path(result["path"]) if result else vf / "__missing", "Physical score"),
                    ]
                ]
                prior_note = initial if visit == 2 else root / arm / "visit-2" / note.name
                detail = learning_detail(f, arm, vf, prior_note, note)
                evidence.append(
                    f'<details class="visit"><summary>{h} · Visit {visit} — {escape(txt)}</summary><p>Held-out matches: {escape(tally(pair))}</p>{detail}<p>{" · ".join(x for x in links if x)}</p><blockquote>{escape(note.read_text().strip() or "Empty note.") if note.exists() else "No frozen note for this visit yet."}</blockquote>{"".join(recordings(x) + decisions(x) for x in evdirs if x.exists())}</details>'
                )
        # Link the exact executed held-out trials, deduplicating identical note checkpoints.
        unique = {
            s["path"]
            for row in [baseline, original] + [r["probes"] for r in records]
            for s in row
            if s
        }
        probes_html = []
        for p in sorted(unique):
            folder = Path(p).parent
            s = score(folder, f)
            label = (
                "matched"
                if s["match"]
                else "missed"
                if s["physical"]
                else "physical task incomplete"
            )
            probes_html.append(
                f"<details><summary>{escape(str(folder.relative_to(root)))} · {label}</summary>{link(Path(p), 'Score')}{recordings(folder)}{decisions(folder)}</details>"
            )
        opening_links = [
            link(Path(src) / n, n) for n in ("score.json", "result.json", "execution.mp4")
        ]
        opening_transcript = ""
        if f == "books":
            opening_links = [
                link(Path(src) / "score.json", "Original shelving outcome"),
                link(
                    Path("runs/repeated_books/continuous-1903/execution.mp4"),
                    "Direct-exchange recording used for review",
                ),
            ]
            opening_transcript = decisions(root / "source")
        plan = root / "plan.md" if (root / "plan.md").exists() else root / "plan.json"
        evidence_links = [
            link(plan, "Frozen plan"),
            link(root / "results.md", "Family analysis"),
            link(root / "summary.json", "Full results"),
            link(root / "diagnosis.md", "Preference and viewpoint analysis"),
            link(root / "films.md", "Reviewed films"),
            link(root / "endpoint-check.json", "Independent replay of final placements"),
        ]
        if f == "books" and arms[0] == "active-recovery":
            primary = root / "active/visit-2/setup"
            evidence.insert(
                0,
                '<details class="visit"><summary>Original active setup · three books toppled</summary>'
                "<p>The first staging program could not create the chosen arrangement. The active results below use a separately logged replay from the previously achieved corrected shelf. A lower setup grip kept the same layout choice and target placements.</p>"
                + link(primary / "stage.json", "Original setup measurement")
                + " · "
                + link(root / "recovery.md", "Amendment and provenance")
                + recordings(primary)
                + decisions(primary)
                + "</details>",
            )
        parts.append(
            f'<section id="{f}"><h2>{title}</h2><p><strong>Matt asked</strong> “{escape(COMMANDS[f])}”</p><p><strong>What counted as a match</strong> — {escape(rule)}</p><p>{" · ".join(x for x in evidence_links if x)}</p><details><summary>Shared opening encounter</summary><p>{" · ".join(x for x in opening_links if x)}</p><blockquote>{escape(initial.read_text().strip() or "Empty note.") if initial.exists() else "Pending"}</blockquote>{opening_transcript}</details>{"".join(evidence)}<details><summary>Held-out evidence ({len(unique)} scored programs)</summary>{"".join(probes_html)}</details></section>'
        )
        data[f] = dict(empty=baseline, opening=original, visits=records)
        opening_cell = tally(original)
        if f == "books" and arms[0] == "active-recovery":
            primary_file = root / "active/visit-2/setup/stage.json"
            data[f]["original_active_staging"] = {
                "verification": read(primary_file),
                "path": str(primary_file),
                "policy_visits_after_failure": 0,
            }
            data[f]["active_results_use_amended_grip"] = True
            final[0] += " (revised grip)<br><small>Original setup failed before shelving.</small>"
        if f == "coffee":
            data[f]["opening_probes_reuse_empty"] = True
            opening_cell += " (same pair)"
        head.append(
            f'<tr><th><a href="#{f}">{title}</a></th><td>{tally(baseline)}</td><td>{opening_cell}</td><td>{final[0]}</td><td>{final[1]}</td></tr>'
        )
    save(ROOT / "paired-results.json", data)
    finding_path = ROOT / "findings.json"
    finding_html = ""
    if finding_path.is_file():
        finding_html = (
            "<section><h2>What changed with repeated interaction?</h2>"
            + "".join(
                "<p><strong>"
                + escape(item["task"])
                + ".</strong> "
                + escape(item["finding"])
                + "</p>"
                for item in read(finding_path)
            )
            + "</section>"
        )
    measured_visits = [
        v["attempt"] for family in data.values() for v in family["visits"] if v["attempt"]
    ]
    unique_probes = {
        score["path"]: score
        for family in data.values()
        for pair in [family["empty"], family["opening"], *(v["probes"] for v in family["visits"])]
        for score in pair
        if score
    }
    counts = (
        f"<p><strong>{len(measured_visits)} follow-up encounters executed.</strong> "
        f"All five tasks together have {len(unique_probes)} distinct held-out policy runs. "
        f"{sum(v['physical'] for v in unique_probes.values())} completed the physical task. "
        "The final columns reuse a held-out result when the note stayed identical, except in coffee where each later checkpoint received fresh runs.</p>"
    )
    html = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Repeated physical preference learning</title>
<style>body{max-width:62rem;margin:2.6rem auto;padding:0 1.3rem 5rem;font:17px/1.55 system-ui;color:#24302d;background:#fafaf8}h1,h2{letter-spacing:-.035em;line-height:1.15}h1{font-size:2.4rem}section{margin-top:2.8rem;scroll-margin:1rem}a{color:#006454}details{padding:.45rem .2rem}summary{cursor:pointer}details details{margin-left:1em}th,td{text-align:left;padding:.6em;border-bottom:1px solid #cbd2ce}table{width:100%;border-collapse:collapse;font-size:.95rem}video{width:min(100%,42rem)}.visit{border-bottom:1px solid #d6dcd8}blockquote,pre{padding:.75rem 1rem;margin:.65rem 0;background:#ecf1ef}pre{white-space:pre-wrap;word-break:break-word;font-size:.86rem}.scroll{overflow-x:auto}</style>
<h1>Repeated physical preference learning</h1><p>Five household tasks, one learner per condition. After a shared first visit, Astra either chooses a starting layout that the Franka assembles or encounters a layout supplied by the simulator. Each learner gets two further visits with Matt.</p><p>The table counts physical preference matches on two held-out layouts within each task. An unexecuted trial is pending. When a family reuses an unchanged note’s probe result, its evidence appears once. Coffee repeats its probes with fresh model draws. Each visit below links the model inputs, code, recordings and measured behavior.</p><div class="scroll"><table><thead><tr><th>Task</th><th>Empty memory</th><th>After first visit</th><th>Astra chooses, final</th><th>Daily routine, final</th></tr></thead><tbody>"""
        + "".join(head)
        + "</tbody></table></div>"
        + counts
        + finding_html
        + "".join(parts)
        + """<script>for(const clip of document.querySelectorAll('video[data-native]')){
clip.addEventListener('loadedmetadata',()=>{clip.playbackRate=clip.duration>20?6:1},{once:true});
}</script></html>"""
    )
    # Readers can keep the page open while a long-running study refreshes it.
    temporary = ROOT / f"index-{os.getpid()}.part"
    temporary.write_text(html)
    temporary.replace(ROOT / "index.html")


if __name__ == "__main__":
    generate()
