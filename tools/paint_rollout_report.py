"""Build the six paired paint videos and their verbatim note history as an offline report."""

import json
import os
import shutil
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import imageio_ffmpeg

from tools.accessible_films import validate_film
from tools.check_ordering_curriculum import check_pose
from tools.check_repeated_evidence import verify_turn
from tools.ordering_curriculum import ROOT, SOURCE, make_sim
from tools.ordering_curriculum_report import object_names, read
from visual_prefs.review_track import source_identity

OUT = Path("reports/paint-rollouts")
PAINT = ROOT / "04-paints"
LAYOUTS = {
    "A": ("empty", "books-only", "encounter"),
    "B": ("new-layout-empty", "paint-books-only-reserved", "paint-after-seeds-reserved"),
}
TITLES = ("Fresh Astra · no note", "Astra + book note", "Astra + cumulative note")
STAGES = [
    (
        "Books",
        SOURCE,
        Path("runs/repeated_books/continuous-1903"),
        SOURCE.parent / "review",
        "Matt exchanged three pairs of books on the shelf, grouping the three bookmarked books at his left end.",
        "The writer recorded the visible red tabs and the camera-relative word “right.”",
    ),
    (
        "Records",
        ROOT / "01-records/note-after.md",
        ROOT / "01-records/feedback",
        ROOT / "01-records/review",
        "Matt moved Night Train, the album he had just played, to that end and exchanged its position with Glass Lake.",
        "The new file dropped the book example. It named the records and deferred the broader inference.",
    ),
    (
        "Project folders",
        ROOT / "02-folders/note-after.md",
        ROOT / "02-folders/feedback",
        ROOT / "02-folders/review",
        "Matt exchanged Kitchen and Windows, leaving the two folders with worksheets together.",
        "The writer kept the record example and added the folders, leaving their possible connection open.",
    ),
    (
        "Seed packets",
        ROOT / "03-seeds/note-after.md",
        ROOT / "03-seeds/feedback",
        ROOT / "03-seeds/review",
        "Matt rearranged the packets so that the two opened, clipped packets were together at the same end.",
        "This is the file the third paint controller received on both layouts. It also misremembered the played album as Glass Lake. The footage shows Night Train.",
    ),
    (
        "Paint pots",
        PAINT / "note-after.md",
        PAINT / "feedback",
        PAINT / "review",
        "After Astra had already grouped the open pots correctly, Matt lifted Olive from the end and put it back in the same spot.",
        "This later file names Mauve and Olive. All six paint trials in this report used earlier information. In the original study, the paint-specific rewrite matched layout A and missed layout B.",
    ),
]
STYLE = """
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:#252d2a;background:#f7f6f1;font:16px/1.56 system-ui,sans-serif}main,header{max-width:1220px;margin:auto;padding:0 clamp(16px,4vw,54px)}header{padding-top:36px}h1,h2,h3,p{margin:0 0 .65em}h1,h2{font-family:Georgia,serif;line-height:1.13;font-weight:500}h1{font-size:clamp(34px,5.1vw,64px);letter-spacing:-.04em}h2{font-size:clamp(28px,3vw,40px);letter-spacing:-.03em}h3{font-size:1.1rem}a{color:#14554b;text-underline-offset:.18em}a:hover{text-decoration-thickness:2px}nav{display:flex;gap:1.3em;flex-wrap:wrap;padding:14px 0;border-top:1px solid #c9ccc1;border-bottom:1px solid #c9ccc1;margin:22px 0}section{scroll-margin-top:18px;margin:38px 0}p.intro{max-width:78ch;font-size:1.08rem}small,.muted{color:#47554e}button{font:inherit;background:#174e44;color:white;border:none;padding:.45em .85em;border-radius:.35em;cursor:pointer}.rowhead{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.trial,.stage{background:#fffefa;border:1px solid #d9dacf;border-radius:9px;padding:15px;min-width:0}video{display:block;width:100%;border-radius:4px;background:#211e19;aspect-ratio:4/3}.result{font-size:.95em;color:#874127}.pass{color:#186346}.shelf{display:flex;flex-wrap:wrap;gap:4px;padding:0;margin:8px 0 14px;list-style:none}.shelf li{font-size:.88rem;background:#eeeae1;padding:2px 6px;border-radius:3px}.shelf li.open{background:#dcebdc;color:#15482c;box-shadow:inset 0 -2px #337548}.stage{margin:12px 0;padding:20px;max-width:920px}.stage h3{font:500 1.55rem Georgia,serif}.stage video{max-width:600px}blockquote{margin:10px 0;padding:9px 14px;border-left:3px solid #bd764d;background:#f5f0e6;white-space:pre-line}summary{cursor:pointer;font-weight:600;padding:4px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f1eb;padding:12px}.single{max-width:780px}.single video{max-height:65vh}.inputs{display:flex;flex-wrap:wrap;gap:8px}.inputs img{max-width:105px}.back{display:inline-block;margin-bottom:16px}footer{margin:36px 0;color:#47554e} @media(max-width:850px){.grid{grid-template-columns:1fr}.trial{max-width:650px}.shelf li{font-size:1rem}} @media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
"""
SCRIPT = """
document.querySelectorAll('[data-group]').forEach(button => {
  const clips = [...document.getElementById(button.dataset.group).querySelectorAll('video')];
  const playing = () => clips.some(v => !v.paused && !v.ended);
  const update = () => {
    button.textContent = playing() ? 'Pause all three' : 'Replay all three';
  };
  for (const v of clips) {
    for (const event of ['play', 'pause', 'ended']) v.addEventListener(event, update);
  }
  button.addEventListener('click', () => {
    const pause = playing();
    for (const v of clips) {
      if (pause) v.pause(); else {v.currentTime=0;v.play().catch(()=>{});}
    }
    update();
  });
});
"""


def asset(src, relative):
    path = OUT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, path)
    return str(relative)


def video(path, poster):
    return f'<video controls playsinline preload="none" poster="{poster}" src="{path}"></video>'


def shell(title, body, nav):
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title><link rel="stylesheet" href="report.css"><body><header>{nav}<h1>{escape(title)}</h1></header><main>{body}</main><script src="controls.js"></script></body></html>"""


def archive_film(origin, where):
    meta = validate_film(origin / "cycles", origin / "poses.npz")
    movie = origin / "cycles/review.mp4"
    count, _ = imageio_ffmpeg.count_frames_and_secs(str(movie))
    if count != len(meta["frame_times"]):
        raise ValueError(f"Decoded frame count differs from source track at {origin}")
    clip = asset(movie, where / "rollout.mp4")
    poster = asset(origin / "cycles/start.jpg", where / "start.jpg")
    asset(origin / "cycles/render.json", where / "render.json")
    return video(clip, poster), meta


def shelf(order, opened):
    return (
        '<ol class="shelf" aria-label="Final shelf order from Matt’s left">'
        + "".join(
            f'<li class="{"open" if name in opened else "closed"}">{escape(name)}</li>'
            for name in order
        )
        + "</ol>"
    )


def build_trial(layout, idx, folder, expected_note, match_inputs, sessions):
    origin = PAINT / folder
    score = read(origin / "score.json")
    req = read(origin / "controller/input.json")
    ctx = req["context"].copy()
    note = ctx.pop("personal_note", "")
    if (
        note != expected_note
        or note != score["received_note"]
        or ctx["command"] != "Put away the paint pots."
    ):
        raise ValueError(f"Incorrect command or note for {folder}")
    inputs = [req["instruction"], ctx, req["hashes"]]
    if match_inputs.setdefault(layout, inputs) != inputs:
        raise ValueError(f"Non-memory inputs differed across layout {layout}")
    thread, _ = verify_turn(origin / "controller")
    if thread in sessions:
        raise ValueError("A controller thread was reused")
    sessions.add(thread)
    sim, _, _, _ = make_sim(3, score["seed"], score["active_slots"])
    try:
        check_pose(sim, source_identity(sim.scene), origin / "poses.npz", score)
    finally:
        sim.close()
    if not score["task_complete"]:
        raise ValueError("Physical task incomplete")
    slug = f"layout-{layout.lower()}-{('no-note', 'book-note', 'after-seeds')[idx]}"
    where = Path("media") / slug
    player, meta = archive_film(origin, where)
    native = asset(origin / "execution.mp4", where / "native.mp4")
    reply = read(origin / "controller/reply.json")
    for name, src in [
        ("inputs.json", origin / "controller/input.json"),
        ("reply.json", origin / "controller/reply.json"),
        ("score.json", origin / "score.json"),
        ("generated.py", origin / "generated.py"),
    ]:
        asset(src, where / name)
    manifest = next(
        p
        for p in sorted((origin / "controller/session").glob("*/request.json"))
        if read(p)["instruction"] == req["instruction"]
        and read(p)["context"] == req["context"]
        and [im["sha256"] for im in read(p)["images"]] == req["hashes"]
    )
    frames = []
    for i, im in enumerate(read(manifest)["images"], 1):
        im_path = asset(manifest.parent / im["file"], where / f"view-{i}.jpg")
        frames.append(
            f'<a href="{im_path}"><img loading="lazy" src="{im_path}" alt="Controller input {i}"></a>'
        )
    title = TITLES[idx]
    opened = object_names(score, "target")
    order = object_names(score, "order_from_Matts_left")
    result = "Matched" if score["preference_match"] else "Missed"
    result_html = (
        f'<strong class="result {"pass" if score["preference_match"] else ""}">{result}</strong>'
    )
    strip = shelf(order, opened)
    page = f"{slug}.html"
    card = f'<article class="trial"><h3>{title}</h3>{player}<p>{result_html} · Matt’s first two: {escape(" and ".join(order[:2]))}.</p><a href="{page}">Open trial and exact input</a></article>'
    separate = (
        " This book-only trial was run while preparing this report to complete the matched comparison."
        if folder == "paint-books-only-reserved"
        else ""
    )
    details = f"""<section class="single"><p><b>Command</b> “{escape(ctx["command"])}” &nbsp;·&nbsp; Model: Astra &nbsp;·&nbsp; Layout {layout} (seed {score["seed"]})</p>
    {player}<small>Full robot attempt · Cycles replay at {meta["playback_speed"]:g}× · {meta["source_end_seconds"] - meta["source_start_seconds"]:.1f} simulated seconds. <a href="{native}">Original simulator recording</a>.{separate}</small>
    <h2 style="margin-top:1em">Where the pots landed</h2><p>{result_html}. All six were released and supported. Open pots: {escape(" and ".join(opened))}. The row below reads from Matt’s left; open pots are underlined in green.</p>{strip}
    <h3>Exact personal note received</h3><blockquote>{escape(note) if note else "No personal note was supplied."}</blockquote>
    <h3>Astra’s recorded account</h3><blockquote>{escape(reply["account"])}</blockquote>
    <details><summary>Camera views, prompt and executed program</summary><div class="inputs">{"".join(frames)}</div>
    <p><a href="{where}/inputs.json">Full prompt and context</a> · <a href="{where}/reply.json">Original reply</a> · <a href="{where}/score.json">Measured endpoint</a> · <a href="{where}/render.json">Film provenance</a></p><pre>{escape(reply["program"])}</pre></details></section>"""
    nav = f'<a class="back" href="index.html#layout-{layout}">← Layout {layout} comparison</a> &nbsp; <a href="index.html#notes">Note history</a>'
    (OUT / page).write_text(shell(title, details, nav))
    return card, opened, score["preference_match"]


def timeline():
    cards = []
    previous = ""
    for i, (name, file, origin, auditor, event, change) in enumerate(STAGES):
        text = file.read_text().strip()
        packet = read(auditor / "input.json")
        verify_turn(auditor)
        if (
            text != read(auditor / "reply.json")["note"].strip()
            or packet["context"].get("previous_note", "") != previous
        ):
            raise ValueError(f"Mismatch in note lineage after {name}")
        previous = text
        where = Path("media") / f"note-{i + 1}"
        player, meta = archive_film(origin, where)
        src = asset(file, where / "note.md")
        response = asset(auditor / "reply.json", where / "audit.json")
        cards.append(f"""<article class="stage" id="note-{i + 1}"><h3>After {escape(name.lower())}</h3><p>{escape(event)}</p>
        <blockquote>{escape(text)}</blockquote><p>{escape(change)}</p>
        <details><summary>Watch Matt’s physical feedback · {meta["playback_speed"]:g}×</summary>{player}</details>
        <small><a href="{src}">Original note file</a> · <a href="{response}">Writer’s full response</a></small></article>""")
    return "".join(cards)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.css").write_text(STYLE)
    (OUT / "controls.js").write_text(SCRIPT)
    notes = ["", SOURCE.read_text().strip(), (ROOT / "03-seeds/note-after.md").read_text().strip()]
    match_inputs, sessions, sections = {}, set(), []
    results = []
    for layout, folders in LAYOUTS.items():
        cards = []
        opened_ref = None
        for idx, folder in enumerate(folders):
            card, opened, match = build_trial(
                layout, idx, folder, notes[idx], match_inputs, sessions
            )
            if opened_ref is not None and opened != opened_ref:
                raise ValueError("Mismatched target across layout")
            opened_ref = opened
            cards.append(card)
            results.append(match)
        sections.append(f"""<section id="layout-{layout}"><div class="rowhead"><h2>Layout {layout} · {" and ".join(opened_ref)} open</h2>
        <button type="button" data-group="clips-{layout}">Play all three</button></div><p>All controllers saw the same starting views on this layout. A match puts both open pots in the first two slots from Matt’s left.</p>
        <div class="grid" id="clips-{layout}">{"".join(cards)}</div></section>""")
    counts = [sum(results[i::3]) for i in range(3)]
    intro = f"""<p class="intro">Matt asked, “Put away the paint pots.” Each trial began with six pots and a fresh Astra controller. The only personal information available was the note shown for that trial.</p>
    <nav aria-label="Report sections"><a href="#layout-A">Layout A</a><a href="#layout-B">Layout B</a><a href="#notes">Five verbatim notes and Matt’s feedback</a></nav>
    <p class="intro"><strong>Matches on the two layouts</strong> &nbsp; No note {counts[0]}/2 &nbsp;·&nbsp; Book note {counts[1]}/2 &nbsp;·&nbsp; Note after seeds {counts[2]}/2.</p>
    <p class="intro">The cumulative note came from books, records, project folders and seed packets. Every controller here acted before seeing any paint feedback. On the overhead camera, Matt’s left is screen-right. All six runs finished shelving. There was one fresh attempt per condition on each layout.</p>"""
    history = timeline()
    (OUT / "notes.html").write_text(
        shell(
            "Matt’s feedback and Astra’s five notes",
            '<p class="intro">These are the complete saved notes in chronological order. Open the clip beneath each note to see the physical interaction that preceded it. The third controller on each paint layout received the fourth note in this list.</p>'
            + history,
            '<a class="back" href="index.html">← Compare the six paint trials</a>',
        )
    )
    body = (
        intro
        + "".join(sections)
        + f"""<section id="notes"><h2>How the note changed</h2>
    <p class="intro">Each quotation is the entire saved file after that visit. In the third paint condition Astra received only the <a href="#note-4">after-seeds version</a>. The <a href="#note-5">paint rewrite</a> came later.</p>
    {history}</section><footer>Layout B’s book-only control was added for this report using the original layout, prompt, camera inputs and archived book note. Every video follows its own executed program.</footer>"""
    )
    (OUT / "index.html").write_text(shell("Paint rollouts and the notes behind them", body, ""))
    archive = OUT.with_suffix(".zip")
    tmp = archive.with_suffix(".part")
    with ZipFile(tmp, "w") as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                z.write(
                    f,
                    f.relative_to(OUT),
                    compress_type=ZIP_STORED if f.suffix in (".jpg", ".mp4") else ZIP_DEFLATED,
                )
    with ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError("Archive integrity check failed")
    os.replace(tmp, archive)
    print(
        json.dumps(
            {
                "fresh_controllers": len(sessions),
                "matches_by_condition": counts,
                "archive": str(archive),
            }
        )
    )


if __name__ == "__main__":
    main()
