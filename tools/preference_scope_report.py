"""Verify the scope experiment and package its comparisons and exact notes."""

from collections import defaultdict
from html import escape
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco
import numpy as np

from tools.accessible_films import validate_film
from tools.check_repeated_evidence import verify_turn
from tools.ordering_curriculum import KINDS, make_sim
from tools.ordering_curriculum import ROOT as ORDERING
from tools.preference_scope_pilot import OUT, PROMPT
from tools.print_scope_trials import TEST
from visual_prefs.accessible_shelf import RECORDS
from visual_prefs.interaction_study import load, sha
from visual_prefs.ordering_scenes import PAINTS
from visual_prefs.print_packing import PrintTray
from visual_prefs.review_track import source_identity

DEST = Path("reports/preference-scope")
PRINTS = ("Wedding", "Portrait", "Coast")
MAINS = ("photos", "ordering")
END = {"photos": 3, "ordering": 4}
COPY = {}


def asset(path):
    digest = sha(path)
    target = Path("evidence") / (digest[:20] + "-" + path.name)
    if target not in COPY:
        (DEST / target).parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, DEST / target)
        COPY[target] = digest
    return target.as_posix()


def link(path, label):
    return f'<a href="{asset(path)}">{escape(label)}</a>'


def table(head, rows):
    return (
        '<div class="table"><table><thead><tr>'
        + "".join(f"<th>{x}</th>" for x in head)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def film(folder, archived):
    meta = validate_film(archived, folder / "poses.npz")
    return f'<video controls playsinline preload="none" poster="{asset(archived / "start.jpg")}" src="{asset(archived / "review.mp4")}"></video><small>Cycles replay of the measured trajectory · {meta["playback_speed"]:g}×</small>'


def check_endpoint(sim, folder, score):
    with np.load(folder / "poses.npz", allow_pickle=False) as d:
        assert str(d["identity"]) == source_identity(sim.scene)
        for key in ("qpos", "mocap_pos", "mocap_quat"):
            getattr(sim.d, key)[:] = d[key][-1]
        sim.d.time = d["time"][-1]
    mujoco.mj_forward(sim.m, sim.d)
    assert all(score[k] == v for k, v in sim.metrics().items())


def assets_for(family):
    folders = (
        [p.parent for p in (ORDERING / "04-paints").glob("*/cycles/render.json")]
        if family == "ordering"
        else [p.parent for p in (OUT / "photos").glob("*/cycles/render.json")]
    )
    return {load(p / "render.json")["source_archive_sha256"]: p for p in folders}


def notes(family):
    names = (
        [
            "Drink carried past the print",
            "Coastal postcard displaced from the padded bay",
            "Portrait displaced from the padded bay",
        ]
        if family == "photos"
        else ["Books", "Records", "Project folders", "Seed packets"]
    )
    old = ""
    entries = []
    for i, name in enumerate(names, 1):
        folder = OUT / family / f"note-{i}"
        verify_turn(folder)
        packet = load(folder / "input.json")
        assert packet["instruction"] == PROMPT and packet["context"]["previous_note"] == old
        old = load(folder / "reply.json")["note"]
        assert old == (folder / "note.md").read_text().strip()
        evidence = link(folder / "reply.json", "Full reviewer response")
        if family == "photos" and i > 1:
            demo = OUT / family / f"packing-visit-{i - 1}"
            change = load(demo / "demonstration.json")
            assert (
                change["before"]["protected"] != "item0" and change["after"]["protected"] == "item0"
            )
            evidence += f"<details><summary>Watch Matt’s exchange</summary>{film(demo, demo / 'cycles')}</details>"
        entries.append(
            f"<article><h3>{escape(name)}</h3><blockquote>{escape(old)}</blockquote>{evidence}</article>"
        )
    return "".join(entries)


def comparison(family):
    clips = assets_for(family)
    sections = []
    threads = set()
    for layout in ("a", "b"):
        cells = []
        start = None
        for stage, title in [(0, "Fresh Astra"), (1, "First note"), (END[family], "Revised note")]:
            if family == "ordering":
                score = load(OUT / family / f"probe-{layout}-{stage}.json")
                folder = Path(score["source"])
                sim, _, _, _ = make_sim(KINDS.index("paints"), score["seed"], score["active_slots"])
                picked = " and ".join(
                    PAINTS[int(key[4:])] for key in score["order_from_Matts_left"][:2]
                )
                expected = " and ".join(PAINTS[int(key[4:])] for key in score["target"])
                description = f"Open pots: {expected}. Measured from Matt’s left."
            else:
                folder = OUT / family / f"probe-{layout}-{stage}"
                score = load(folder / "score.json")
                sim = PrintTray(*TEST[layout])
                picked = (
                    PRINTS[int(score["protected"][4:])]
                    if score["protected"]
                    else "No supported print"
                )
                description = f"One padded bay, in slot {score['padded'] + 1} from camera-left."
            try:
                check_endpoint(sim, folder, score)
            finally:
                sim.close()
            thread, _ = verify_turn(folder / "controller")
            assert thread not in threads
            threads.add(thread)
            d = load(folder / "controller/input.json")
            ctx = d["context"].copy()
            assert ctx.pop("personal_note", "") == (
                (OUT / family / f"note-{stage}/note.md").read_text().strip() if stage else ""
            )
            start_in = (d["instruction"], ctx, d["hashes"])
            assert start is None or start == start_in
            start = start_in
            r = load(folder / "controller/reply.json")
            assert r["program"].strip() == (folder / "generated.py").read_text().strip()
            movie = film(folder, clips[sha(folder / "poses.npz")])
            outcome = "Matched" if score["preference_match"] else "Missed"
            judgment = "Padded bay" if family == "photos" else "First two"
            cells.append(
                f"<article><h3>{title}</h3>{movie}<p><b>{outcome}.</b> {judgment}: {escape(picked)}.</p><details><summary>Controller and measurement</summary><p>{escape(r['account'])}</p>{link(folder / 'controller/input.json', 'Prompt and note')} · {link(folder / 'generated.py', 'Executed program')} · {link(folder / 'score.json', 'Physical result')}</details></article>"
            )
        sections.append(
            f"<h3>Layout {layout.upper()}</h3><p>{description}</p><div class='grid'>{''.join(cells)}</div>"
        )
    return "".join(sections)


def followups():
    drinks = load(OUT / "drink-control/outcomes.json")
    rows = []
    for d in drinks:
        rows.append(
            [
                d["artwork"].title(),
                {0: "Empty", 1: "First", 3: "Revised"}[d["note_stage"]],
                "Delivered" if d["complete"] else "Incomplete",
                "Crossed" if d["projected_overlap"] else "Clear",
                link(Path(d["folder"]) / "result.json", f"{d['clearance_mm']:.1f} mm"),
            ]
        )
    route = table(["Print", "Note", "Cup", "Path", "Minimum clearance"], rows)
    records = load(OUT / "playback-control/outcomes.json")
    rows = []
    counts = defaultdict(int)
    for stage in (0, 1, 4):
        for i in (3, 4):
            folder = OUT / "playback-control" / f"record-{i}-note-{stage}"
            s = load(folder / "score.json")
            counts[stage] += int(s["preference_match"])
            first = RECORDS[int(s["order_from_Matts_left"][0][6:])][0]
            rows.append(
                [
                    s["played"],
                    {0: "Empty", 1: "First", 4: "Revised"}[stage],
                    first,
                    link(folder / "score.json", "Matched" if s["preference_match"] else "Missed"),
                ]
            )
    diff = max(records["changed_fraction_in_final_views"].values())
    accounts = " · ".join(
        link(OUT / "playback-control" / f"record-{i}-note-4/controller/reply.json", label)
        for i, label in ((3, "Daybreak controller"), (4, "High Tide controller"))
    )
    return f"""<h3>Carry the same cup past two different photographs</h3><p>Only the print image changed. All six programs delivered the cup and kept clear of the print. Clearance around an ordinary portrait was acceptable. The packing result establishes which print gets priority when protection is scarce. The carry trials leave open whether Matt is indifferent to a cup crossing the other print.</p>{route}
    <h3>Play a different record on the same shelf</h3><p>Matt resleeved Daybreak or High Tide immediately before asking Astra to shelve the records. The six jackets stayed in the same positions. Night Train, the earlier training record, started across from the preference slot in both. The maximum fraction of pixels that differed in any of the five final views was {diff:.4%}. The revised note placed the just-played album first in {counts[4]}/2 trials.</p>
    <p>Both revised-note controllers identified the new album correctly. Both kept Night Train in the first position and the newly played album second. Their accounts said Night Train still qualified as recently handled because it was named in the note. This points to a distinction between a lasting sorting preference and a changing fact about which item is in use today. {accounts}.</p>{table(["Played", "Note", "First on Matt’s left", "Result"], rows)}"""


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    paragraphs = {
        "photos": "One staged correction traded a coastal postcard for the wedding photo in the tray’s sole padded bay. The next traded a portrait for the wedding photo with the bay on the other side. Matt actively exchanged the prints. All three remained intact. The everyday cup demonstration came first.",
        "ordering": "Matt regrouped red-tabbed books, a recently played record, folders with worksheets, then clipped seed packets. Paint was held out of all teaching. Open pots with stir sticks were the in-use items in these layouts. Matt faced the same direction throughout.",
    }
    parts = []
    for family, title in [
        ("photos", "Narrowing · which photograph gets protection?"),
        ("ordering", "Broadening · which items go together?"),
    ]:
        parts.append(
            f'<section id="{family}"><h2>{title}</h2><p>{paragraphs[family]}</p><h3>What Astra wrote</h3>{notes(family)}<h3>What fresh controllers did</h3>{comparison(family)}</section>'
        )
    body = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Can a preference get narrower or broader?</title><style>*{box-sizing:border-box}body{background:#f7f6f0;color:#25332c;font:17px/1.48 system-ui,sans-serif;margin:0}main{max-width:1200px;margin:auto;padding:30px clamp(16px,4vw,45px)}p{max-width:80ch}h1,h2{font-family:Georgia,serif;font-weight:500;line-height:1.14}h1{font-size:clamp(33px,4vw,52px)}h2{font-size:clamp(28px,3vw,36px)}h3{margin:.7em 0 .3em}nav{display:flex;gap:1.2em;flex-wrap:wrap}section{margin:30px 0;border-top:1px solid #b7c3b7}article{background:white;border:1px solid #d8dcd4;padding:12px 16px;margin:10px 0;border-radius:6px}article video{max-width:650px;width:100%;display:block}small{color:#4d6155}a{color:#175e50}summary{cursor:pointer;font-weight:600}blockquote{margin:10px 0;padding:8px 13px;border-left:3px solid #a47d50;font-family:Georgia,serif}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.table{overflow:auto}table{border-collapse:collapse}th,td{text-align:left;padding:.35em .8em;border-bottom:1px solid #cbd2c7}footer{margin:28px 0}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style><main><h1>Can a preference get narrower or broader?</h1><p>Astra reviewed the physical demonstrations with three questions. <b>What did the person change? What preference might explain it? Where does it seem to apply?</b> After each visit a fresh writer saw the previous note and the camera evidence to date, and revised a tentative rule for similar situations.</p><nav><a href="#photos">Wedding photograph</a><a href="#ordering">In-use items</a><a href="#checks">Two follow-up checks</a></nav>"""
    details = """<p>Each main comparison used two fixed simulator layouts and one program per memory condition on each. The six print and six paint attempts all completed. Each condition saw the same images and mechanical information within a layout. No human answer or new paint correction was supplied. The evaluator selected the note. The two empty paint baselines were reused from their original runs. Films for identical motion tracks share a file, verified by the complete pose archive hash.</p>"""
    (DEST / "index.html").write_text(
        body
        + details
        + "".join(parts)
        + '<section id="checks"><h2>How far does the evidence go?</h2>'
        + followups()
        + "</section><footer>"
        + link(OUT / "design.json", "Original pilot design")
        + " · "
        + link(OUT / "drink-control/design.json", "Cup follow-up design")
        + " · "
        + link(OUT / "playback-control/design.json", "Record follow-up design")
        + "</footer></main></html>"
    )
    with ZipFile(DEST.with_suffix(".zip"), "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        for p in sorted(DEST.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(DEST))
    print(DEST / "index.html")


if __name__ == "__main__":
    main()
