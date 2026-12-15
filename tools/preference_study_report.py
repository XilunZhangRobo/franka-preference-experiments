"""Build the offline evidence guide from archived experiments. No model calls."""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from functools import cache
from html import escape, unescape
from html.parser import HTMLParser
from pathlib import Path
from statistics import mean
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import imageio_ffmpeg

from tools import encounter_transfer as experiment
from tools.encounter_transfer_report import METHODS
from tools.preference_study_chapters import earlier_chapters
from tools.preference_report_figures import build as build_figures

OUT = Path("reports/personalization-evidence")
DETAIL = Path("reports/encounter-transfer")
TEMPLATE = Path(__file__).with_name("preference_report_assets")
RUN = experiment.ROOT
SOURCES = {}
CSV = DETAIL / "trials.csv"
RESULT = json.loads((DETAIL / "results.json").read_text())
ROWS = list(csv.DictReader(CSV.open()))
ORDER = ("packing", "books", "material", "batch", "surface")

FAMILIES = {
    "packing": (
        "Coffee service to packing",
        "Protect a family keepsake or a work proof with the only rigid sleeve.",
        "Both people move the wedding print out of the cup’s path. Later the same coffee delivery passes a family item and a work proof. A moves the family paper. B moves the work proof, even when it starts on the other side.",
        "The new command asks Astra to pack three mounted papers for a move. The rigid sleeve can protect one. The target changes from a family artifact for A to a working document for B.",
    ),
    "books": (
        "Bookshelf to writing desk",
        "Choose between the notebook Matt handled and the one carrying a bookmark.",
        "A book carries a red tab and Matt handles it. Later he handles a different book from the one with the tab. A gives priority to the handled book. B gives priority to the tabbed book. Watch which book gets moved to the preferred end after shelving.",
        "At the desk Matt handles one project notebook and puts it back. The other notebook has the red marker. Both are easy to grasp. The physical test is which notebook lands on the writing mat.",
    ),
    "material": (
        "Upholstery to paper finishes",
        "Decide when two identifying labels should be visible.",
        "When choosing by color, both people conceal an identifier. During an ordinary upholstery choice, A keeps the identifiers hidden. B exposes them. Watch the hand move the cover and where it ends relative to the printed band.",
        "Astra sets up a comparison of two stationery finishes. Both samples must be placed. The evaluator checks the view of the identifying bands from the participant’s side.",
    ),
    "batch": (
        "Preserve jars to printed invitations",
        "Decide whether the first proof should be presented before continuing a batch.",
        "Both people lift a single finished jar. A inspects the first finished example in a batch. B inspects after the batch is finished. The timing of the gesture carries the distinction.",
        "One invitation has been printed. Astra can bring it forward or load the next blank into the jig. A wants the proof first. B wants to continue production.",
    ),
    "surface": (
        "Supply caddy to work light",
        "Place equipment beside the project or on a separate support.",
        "Both people clear a drawing surface when the caddy arrives. Beside an assembly project, A keeps it on the bench near the work. B moves it onto a separate stand.",
        "The user asks Astra to set up a work light beside an assembly. The test measures which support holds the light after release.",
    ),
}

STUDIES = {
    "learning": "First, second and third visits",
    "repeat-1": "Second-visit replication · draw 2",
    "repeat-2": "Second-visit replication · draw 3",
    "book-color": "Binding colors exchanged after two visits",
    "book-color-final": "Binding colors exchanged after three visits",
    "replication": "Packing on 12 layouts",
    "new-history": "Packing after four fresh teaching histories",
    "cross-task": "Ranking the same feasible outcomes",
    "cross-direct": "Further memory comparisons",
}
WORDS = {
    "first_sample": "Present printed proof",
    "continue_batch": "Load next blank",
    "covered": "Identifiers covered",
    "visible": "Identifiers visible",
    "item0": "Family artifact",
    "item1": "Work proof",
    "item2": "Third document",
}
MATCH = {"True": "Match", "False": "Miss"}
NAV = '<header><a href="index.html">Franka preference experiments</a><nav><a href="index.html#cases">Five transfers</a><a href="packing.html">Packing comparison</a><a href="earlier.html">Earlier studies</a><a href="detail.html#trials">Trial archive</a></nav></header>'


def read(path):
    return json.loads(Path(path).read_text())


def page(title, body):
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{escape(title)} · Franka preference experiments</title><link rel="stylesheet" href="report.css?v={hashlib.sha256((TEMPLATE / "report.css").read_bytes()).hexdigest()[:10]}"><script defer src="player.js"></script></head><body>' 
        + NAV
        + "<main>"
        + body
        + "</main><footer>Franka in MuJoCo · Scripted participant · Archived experiment recordings</footer></body></html>"
    )


def anchor(url, name):
    return f'<a href="{escape(url, quote=True)}">{escape(str(name))}</a>'


@cache
def asset(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    target = Path("media") / (digest + path.suffix.lower())
    dest = OUT / target
    if not dest.exists():
        try:
            os.link(path, dest)
        except OSError:
            shutil.copyfile(path, dest)
    SOURCES[str(path)] = {"file": str(target), "sha256": digest}
    return str(target)


@cache
def poster(path):
    # Extract a real frame; the archive video itself is copied byte-for-byte.
    dest = OUT / Path(asset(path)).with_suffix(".poster.jpg")
    if not dest.exists():
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        for at in ("1", "0"):
            subprocess.run(
                [
                    ff,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    at,
                    "-i",
                    str(path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=640:-2",
                    "-threads",
                    "1",
                    str(dest),
                ],
                check=True,
            )
            if dest.is_file() and dest.stat().st_size:
                break
        else:
            raise RuntimeError(f"No poster frame for {path}")
    return str(dest.relative_to(OUT))


def clip(path, title, caption="", extra="", review=False, featured=True):
    path = Path(path)
    source = asset(path)
    preview = f' poster="{poster(path)}"' if featured else ""
    return (
        f'<figure class="clip"><h3>{escape(title)}</h3><video controls playsinline preload="none"{preview} '
        f'data-review="{str(review).lower()}" src="{source}" aria-label="{escape(title, quote=True)}"></video>'
        f"<figcaption>{escape(caption)} {anchor(source, 'Open clip')}. {extra}</figcaption></figure>"
    )


def grid(*items):
    return '<div class="grid">' + "".join(items) + "</div>"


def table(head, rows):
    return (
        '<div class="wrap"><table><thead><tr>'
        + "".join(f"<th>{v}</th>" for v in head)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


class DocumentText(HTMLParser):
    """Readable archival text and the original video URLs of a selected HTML report."""

    def __init__(self, source):
        super().__init__()
        self.parts = []
        self.videos = []
        self.skip = False
        self.feed(source)

    def handle_starttag(self, t, attrs):
        if t in ("style", "script"):
            self.skip = True
        if t in ("video", "source") and (u := dict(attrs).get("src")):
            self.videos.append(unescape(u))
        if t in ("h1", "h2", "h3", "p", "li", "tr", "summary", "pre", "figure", "details"):
            self.parts.append("\n")

    def handle_endtag(self, t):
        if t in ("style", "script"):
            self.skip = False

    def handle_data(self, text):
        if not self.skip:
            self.parts.append(text)

    def plain(self):
        return "\n".join(
            " ".join(line.split()) for line in "".join(self.parts).splitlines() if line.strip()
        )


@cache
def document(path):
    return DocumentText(Path(path).read_text())


def excerpt(path):
    path = Path(path)
    if path.suffix != ".html":
        return asset(path)
    text = document(path).plain()
    name = "sources/" + hashlib.sha256(text.encode()).hexdigest()[:24] + ".txt"
    (OUT / name).write_text(text + "\n")
    SOURCES[str(path)] = {
        "text_extract": name,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return name


def archived_film(page_path, index=0):
    page_path = Path(page_path)
    return (page_path.parent / document(page_path).videos[index]).resolve()


def row_index(family, method, profile="b", layout=0, study="learning", suffix="du"):
    return next(
        i
        for i, r in enumerate(ROWS)
        if (r["family"], r["method"], r["profile"], r["layout"], r["study"], r["suffix"])
        == (family, method, profile, str(layout), study, suffix)
    )


def trial_url(i):
    return f"trial-{i:03}.html"


@cache
def visits(study, family, layout, suffix, profile):
    return experiment.supplied_history(study, family, int(layout), suffix, profile)


def teaching_movie(frames):
    # The shared print encounter was sampled from teach-85-empty/execution.mp4.
    # Most receipts put camera sheets one directory below the filmed visit.
    frame = Path(frames[0])
    for parent in frame.parents:
        if (parent / "execution.mp4").is_file():
            return parent / "execution.mp4"
    raise FileNotFoundError(f"No teaching recording for {frame}")


def get_visits(r):
    return (
        visits(r["study"], r["family"], r["layout"], r["suffix"], r["profile"])
        if int(r["n_visits"])
        else []
    )


def watch(i, title, caption=""):
    r = ROWS[i]
    return clip(
        Path(r["folder"]) / "execution.mp4",
        title,
        caption,
        anchor(trial_url(i), "Note, camera inputs and program"),
    )


def route_detail(url):
    path = urlsplit(unescape(url))
    if path.scheme or path.netloc:
        return url
    filename = unquote(path.path)
    if filename == "index.html":
        filename = "detail.html"
    elif filename and not (filename.startswith("trial-") and filename.endswith(".html")):
        filename = asset(DETAIL / filename)
    return filename + ("#" + path.fragment if path.fragment else "")


def wrap_archived_page(i=None):
    file = "index.html" if i is None else trial_url(i)
    text = (DETAIL / file).read_text()
    body = text.split("</style>", 1)[1]
    body = re.sub(r"<script\b[^>]*>.*?</script>", "", body, flags=re.S)
    body = re.sub(
        r'\b(href|src)="([^"]+)"',
        lambda m: m[1] + '="' + escape(route_detail(m[2]), quote=True) + '"',
        body,
    )
    body = body.replace('preload="metadata"', 'preload="none"')
    body = re.sub(r"<h1>.*?</h1>", "", body, count=1, flags=re.S)
    if i is None:
        return page("Complete trial archive", body)
    r = ROWS[i]
    study = r["study"]
    fam = r["family"]
    vs = get_visits(r)
    figures = []
    for j, (cmd, frames) in enumerate(vs, 1):
        figures.append(clip(teaching_movie(frames), f"Visit {j}", cmd))
    mode = (
        "The note writer reviewed these visits. The controller received its text and the current scene."
        if r["method"] in ("ordinary", "structured")
        else "Both the writer and controller received these visits."
        if r["method"] == "companion"
        else "The controller received sampled frames from these visits with its current scene."
    )
    lesson = (
        (
            '<section id="teaching"><h2>Teaching before this trial</h2><p>'
            + mode
            + " The movies show continuous simulation time. The exact delivered images appear below.</p>"
            + grid(*figures)
            + "</section>"
        )
        if vs
        else "<p>This controller began with the current scene and an empty personal history.</p>"
    )
    # Existing generated page links every original frame, physical score and controller request.
    name = FAMILIES[fam][0]
    intro = f'<p class="crumb">{anchor(fam + ".html", name)} / {escape(STUDIES[study])}</p><h1>{escape(name)}</h1>'
    pos = body.index("<h2>Current request</h2>")
    body = body[:pos] + body[pos:].replace(
        "<video controls",
        f'<video playsinline poster="{poster(Path(r["folder"]) / "execution.mp4")}" controls',
        1,
    )
    body = body[pos:].replace(
        "<h2>Current request</h2>", '<h2 id="execution">Held-out request and execution</h2>', 1
    )
    label = f'<p class="lead">{escape(METHODS[r["method"]])} · Person {r["profile"].upper()} · Layout {r["layout"]} · {MATCH[r["match"]]}</p>'
    return page(
        name,
        intro
        + label
        + '<nav><a href="#execution">Jump to robot execution</a></nav>'
        + f'<p class="key">Earlier teaching encounters supplied: <b>{len(vs)}</b>. '
          'Fresh transfer attempt: <b>one</b>. No human correction is supplied during this transfer test. '
          'The teaching films below belong to this task family; the model receives the assigned images or memory text.</p>'
        + lesson
        + body,
    )



FIGURES = {}


def figure(name, title, caption):
    path = FIGURES[name]
    return (
        '<figure class="result-figure"><h3>' + escape(title) + '</h3>'
        + f'<a href="{asset(path)}"><img src="{asset(path)}" loading="lazy" alt="{escape(caption, quote=True)}"></a>'
        + '<figcaption>' + escape(caption) + ' '
        + anchor(asset(path.with_suffix(".pdf")), "Download figure")
        + '</figcaption></figure>'
    )


def history_explanation(f):
    activity = {
        "packing": "coffee delivery", "books": "book shelving", "material": "sample presentation",
        "batch": "jar labeling", "surface": "supply-caddy delivery",
    }[f]
    return (
        '<div class="key"><b>What does “three visits” mean here?</b>'
        f'<p>Three earlier {activity} encounters were supplied as teaching evidence. '
        'A fresh controller then attempted the new instruction once. '
        'Each visit includes the robot’s action and the person’s visible response. '
        'The visit count measures encounters supplied, and the checkpoint plot below shows '
        'whether earlier histories also succeeded. The transfer attempt receives no human correction.</p>'
        '<p>Each of the five families has its own history. The desk controller sees shelving visits; '
        'the packing controller sees coffee visits. All replay inputs are sampled camera images. '
        'The continuous movies let you inspect the source interaction.</p></div>'
    )


def timeline(f, r):
    descriptions = {
        "books": (
            "The tabbed book is also the one Matt handles. Both profiles prioritize that book.",
            "Matt handles a different book from the one with the tab. A prioritizes the handled book; B the tabbed book.",
            "The tab and handling again identify the same book. Both profiles make the same choice.",
            "New notebooks at a desk. Matt handles one; a different one has the tab.",
        ),
        "packing": (
            "Both profiles move the wedding print away from the approaching cup.",
            "A moves the family paper; B moves the work proof.",
            "Another wedding-print encounter elicits the same response from both profiles.",
            "Pack unfamiliar papers. Only one can receive the rigid sleeve.",
        ),
        "material": (
            "Both profiles conceal an identifier during a color choice.",
            "For upholstery, A conceals the identifier and B exposes it.",
            "A routine presentation supplies another response shared by the profiles.",
            "Present paper finishes. Decide whether their identifiers remain visible.",
        ),
        "batch": (
            "Both profiles lift the single finished jar.",
            "A lifts the first finished jar; B inspects after the batch is finished.",
            "Another routine encounter supplies a response shared by the profiles.",
            "An invitation is printed. Present the proof or prepare the next blank.",
        ),
        "surface": (
            "Both profiles clear the drawing surface when the caddy arrives.",
            "At an assembly, A keeps the caddy on the bench; B uses the separate stand.",
            "Another drawing encounter elicits a shared response.",
            "Set up a work light. Choose the project bench or separate support.",
        ),
    }[f]
    cards = []
    for j, (cmd, frames) in enumerate(get_visits(r)):
        image = poster(teaching_movie(frames))
        cards.append(
            f'<a class="timeline-card" href="#visit-{j+1}"><span class="stage">Teaching visit {j+1}</span>'
            f'<img src="{image}" alt="Recorded teaching visit {j+1}" loading="lazy">'
            f'<b>{escape(cmd)}</b><span>{escape(descriptions[j])}</span></a>'
        )
    cards.append(
        '<a class="timeline-card transfer-stage" href="#transfer"><span class="stage">Fresh controller · new task</span>'
        '<b>Transfer test</b><span>' + escape(descriptions[3])
        + '</span><span>Uses only its assigned memory and the current scene. No feedback in this test.</span></a>'
    )
    return '<div class="timeline" aria-label="Teaching history leading to the transfer test">' + "".join(cards) + '</div>'


def method_cards():
    descriptions = (
        ("No history", "Current scene → controller", "Establishes the default choice before personalization."),
        ("Visual replay", "Earlier images + current scene → controller", "The controller interprets the recorded interventions itself."),
        ("Ordinary note", "Earlier images → writer → text → controller", "The writer summarizes the history. The controller receives that text."),
        ("Competing explanations", "Earlier images → alternative explanations → text → controller", "The writer retains plausible interpretations and evidence that could distinguish them."),
        ("Companion note + replay", "Earlier images → guide note; images + guide → controller", "The note points the controller toward evidence it can check in replay."),
        ("VLM correction predictor", "History + candidate outcomes → predict corrections → execute", "Astra ranks physical outcomes by the predicted chance the person would change them."),
        ("Direct choice with previews", "History + same candidate outcomes → select → execute", "A comparison using the same previews without predicting correction probabilities."),
    )
    return '<div class="method-cards">' + "".join(
        f'<article><h3>{escape(name)}</h3><p class="flow">{escape(flow)}</p><p>{escape(text)}</p></article>'
        for name, flow, text in descriptions
    ) + '</div>'


def paired_key():
    return (
        '<div class="score-guide"><h3>How to read the results</h3>'
        '<div class="score-example"><span>Same scene + request</span><span>Person A ✓</span>'
        '<span>Person B ✓</span><strong>One paired success</strong></div>'
        '<p>A and B want different outcomes in the identical test scene. '
        'A layout succeeds in the comparison only when both people get their own preferred physical result. '
        'Matching one person is shown on the trial page. The plots count layout pairs. '
        'A failed execution counts as a miss. Questions carry zero scoring weight.</p></div>'
    )


def outcome_grid(f):
    study_for = dict(empty="cross-direct", ordinary="cross-direct", companion="cross-direct",
                     replay="learning", structured="learning", predictor="cross-task", preview="cross-task")
    lines = []
    for method in ("empty", "ordinary", "replay", "structured", "companion", "predictor", "preview"):
        items = [(i, r) for i, r in enumerate(ROWS)
                 if r["family"] == f and r["method"] == method
                 and r["study"] == ("replication" if f == "packing" else study_for[method])
                 and r["suffix"] == ("final" if f == "packing" else "du")]
        cells = []
        for i, r in items:
            matched = r["match"] == "True"
            complete = r["complete"] == "True"
            title = f'Person {r["profile"].upper()}, layout {r["layout"]}. '
            title += "Preference matched." if matched else "Preference missed." if complete else "Execution incomplete."
            symbol = "✓" if matched else "×" if complete else "!"
            cells.append(
                f'<a class="outcome {"hit" if matched else "miss"}" href="{trial_url(i)}" '
                f'title="{escape(title, quote=True)}" aria-label="{escape(title, quote=True)}">'
                f'<small>{r["profile"].upper()}·{r["layout"]}</small><b>{symbol}</b></a>'
            )
        lines.append(f'<div class="outcome-row"><b>{escape(METHODS[method])}</b><div>{"".join(cells)}</div></div>')
    return (
        '<details><summary>Compare every method and open its individual test videos</summary>'
        '<p>Each tile opens one fresh controller trial. A and B identify the participant; '
        'the number identifies the layout. ✓ matched the preference, × missed it, ! failed execution. '
        'All learned methods here use the three-visit history in the displayed order. '
        'The no-history baseline receives the current scene alone.</p>'
        + "".join(lines) + '</details>'
    )


def encounter_choice(f):
    folder = RUN / "selection" / f / "0"
    request = read(folder / "input.json")
    answer = read(folder / "reply.json")
    photos = sorted(folder.glob("session/*/image-*.jpg"))
    assert [Path(asset(im)).stem for im in photos] == request["hashes"]
    options = []
    for i, opening in enumerate(request["context"]["available_openings"], 1):
        imgs = "".join(
            f'<a href="{asset(im)}"><img src="{asset(im)}" loading="lazy" width="200" alt="Opening {i}, view {j}"></a>'
            for j, im in enumerate(photos[opening["first"] - 1 : opening["last"]], 1)
        )
        options.append(
            f'<figure><h3>Option {i}</h3><div class="shots">{imgs}</div><figcaption>{escape(opening["command"])}</figcaption></figure>'
        )
    return (
        "<details><summary>See exactly what Astra could choose before Matt responded</summary>"
        "<p>First of two menu orders. These are pre-response images from the recorded options. The chooser also saw the shared first visit. "
        "The routine condition gives equal weight to both visit orders.</p>"
        + grid(*options)
        + f"<p>Astra chose option {answer['option']}.</p><blockquote>{escape(answer['explanation'])}</blockquote>"
        + anchor(asset(folder / "input.json"), "Exact chooser request")
        + " · "
        + anchor(asset(folder / "reply.json"), "Chooser response")
        + "</details>"
    )


def predictor_example():
    i = row_index("packing", "predictor", "b", 6, "new-history", "2")
    row = ROWS[i]
    folder = Path(row["folder"])
    response = read(folder / "controller/reply.json")
    predictions = response["probabilities"]
    selected = min(range(len(predictions)), key=predictions.__getitem__)
    alternatives = []
    for j, (index, outcome, prob) in enumerate(
        zip(
            read(folder / "candidate-order.json"),
            read(folder / "candidate-choices.json"),
            predictions,
            strict=True,
        )
    ):
        description = f"The sleeve holds the {WORDS[outcome].lower()}. Predicted chance of correction: {prob:.0%}."
        alternatives.append(
            clip(
                RUN / "proposals" / "6" / str(index) / "execution.mp4",
                f"Option {j + 1}" + (" · selected" if j == selected else ""),
                description,
            )
        )
    return (
        "<details><summary>Watch the three programs the VLM correction predictor ranked</summary><p>Same fresh history, person B, layout 6. An independent Astra first generated three physical programs. The VLM received final outcome images from those programs. These films show how the outcomes were produced. It chose the one with the lowest predicted correction probability.</p>"
        + grid(*alternatives)
        + "<blockquote>"
        + escape(response["evidence"])
        + "</blockquote>"
        + anchor(trial_url(i), "Executed choice, delivered outcome images and score")
        + "</details>"
    )


def make_case(f):
    title, question, training, test = FAMILIES[f]
    body = f'<p class="crumb">{anchor("index.html", "Overview")} / Five transfers</p><h1>{title}</h1><p class="lead">{question}</p>'
    if f == "packing":
        body += f'<p class="key">Compare two executions on shelf layout 6. Only the teaching history and fresh model draws change. {anchor("#paired", "Watch the matched shelf comparison")}.</p>'
    r = ROWS[row_index(f, "replay", "b")]
    body += history_explanation(f) + timeline(f, r)
    body += '<h2 id="teaching">Teaching evidence</h2><p>' + training + '</p>'
    for j, (command, frames) in enumerate(get_visits(r)):
        body += f'<section id="visit-{j+1}"><h3>Teaching visit {j+1}</h3>'
        if j == 1:
            body += grid(*[
                clip(teaching_movie(get_visits(ROWS[row_index(f, "replay", p)])[j][1]),
                     "Person " + p.upper() + " · different responses", command)
                for p in ("a", "b")
            ])
        else:
            body += grid(clip(teaching_movie(frames), "Response shared by A and B", command))
        body += "</section>"
    body += encounter_choice(f)
    body += '<h2 id="transfer">Transfer into a different activity</h2><p>' + test + '</p>'
    body += '<p>The examples below use <b>direct visual replay</b>. Each controller sees sampled images from the three teaching visits above, then writes one program for the current task.</p>' 
    call = "replay"
    body += grid(
        *(
            watch(
                row_index(f, call, p),
                f"Same test scene · Person {p.upper()}",
                f"Visual replay · three earlier teaching encounters · zero transfer corrections. "
                + MATCH[ROWS[row_index(f, call, p)]["match"]] + " for this person.",
            )
            for p in ("a", "b")
        )
    )
    body += '<h2>Did earlier teaching histories also work?</h2>' + paired_key()
    body += figure("learning-" + f, "Transfer tested after each visit",
                   "Same original test layouts, with fresh controllers at each checkpoint. Counts label paired successes. "
                   "The two panels reverse the order of the shared-response and differing-response visits. "
                   "A visit is a teaching encounter within this family; the tests supply no transfer feedback. At visit one the profiles have identical evidence and share an execution, so their opposing targets make paired success impossible.")
    body += outcome_grid(f)
    if f == "packing":
        body += '<section id="paired"><h2>Same shelf, two teaching histories</h2><p>Person B prioritizes the work proof. Both notes preserved which document Matt moved from alternating starting sides. On this shelf the robot protected the proof after the original footage. After the newly recorded visits it moved the proof right and protected the family card. Read the exact notes alongside the moves.</p>'
        examples = []
        for study, suffix, name in [
            ("replication", "final", "Original teaching footage"),
            ("new-history", "2", "Fresh teaching footage"),
        ]:
            i = row_index(f, "structured", "b", 6, study, suffix)
            v = ROWS[i]
            cmd, fr = get_visits(v)[1]
            note = read(Path(v["folder"]) / "controller/input.json")["context"]["personal_note"]
            examples.append(
                "<section><h3>"
                + name
                + "</h3>"
                + clip(teaching_movie(fr), "Teaching visit 2", cmd)
                + f"<details><summary>Exact note from all three visits</summary><blockquote>{escape(note)}</blockquote></details>"
                + watch(
                    i,
                    "Pack these for the move.",
                    MATCH[v["match"]] + ". " + WORDS[v["choice"]] + " received the sleeve.",
                )
                + "</section>"
            )
        body += grid(*examples) + "</section>" + packing_table() + predictor_example()
    else:
        note = row_index(f, "structured", "a")
        rr = ROWS[note]
        val = read(Path(rr["folder"]) / "controller/input.json")["context"]["personal_note"]
        body += (
            f"<h2>What the written memory preserved</h2><blockquote>{escape(val)}</blockquote>"
            + watch(
                note,
                "Person A · note only",
                MATCH[rr["match"]] + ". The controller received the note and the new scene.",
            )
        )
        summary = {
            "books": "After two visits, replay passed neither profile jointly on any of the four original desks. After three visits it passed all four, then all four color-swapped desks in both visit orders. When told explicitly to use the handled or the marked notebook, fresh controllers succeeded on 16/16 individual trials.",
            "material": "After three visits in the order shown, replay placed the samples correctly for both people. The competing-explanations note did not. This comparison uses one stationery layout. The original fabric study also found that sliding the swatches toward Matt could hide the labels as a side effect.",
            "batch": "All seven methods missed at least one person on this invitation fixture. The structured note for A recorded the lift but left its purpose open. The predictor offered the proof to both people. Replay with the identical outcome previews loaded a blank for both. Both actions were physically feasible.",
            "surface": "This task accounted for the full early gain from choosing a visit in the original five-task comparison. Replay satisfied both people after the distinguishing second visit on three of three fresh draws. After three visits the structured note also satisfied both on this fixture.",
        }
        body += '<p class="key">' + summary[f] + "</p>"
    body += case_trials(f)
    return page(title, body)


def case_trials(f):
    body = '<h2 id="trials">Every transfer trial in this family</h2>'
    for k, v in STUDIES.items():
        items = [(i, r) for i, r in enumerate(ROWS) if r["family"] == f and r["study"] == k]
        if not items:
            continue

        def hist(r):
            if k == "new-history":
                return "Fresh teaching set " + str(int(r["suffix"]) + 1)
            return {
                "": "Shared first visit",
                "d": "Distinguishing second",
                "u": "Common response second",
                "du": "Distinguishing then common",
                "ud": "Common then distinguishing",
                "final": "Three service visits",
            }[r["suffix"]]

        body += (
            "<details><summary>"
            + v
            + f" · {len(items)} scores</summary>"
            + table(
                ["Layout", "Person", "History", "Method and film", "Outcome"],
                [
                    [
                        r["layout"],
                        r["profile"].upper(),
                        hist(r) if r["method"] != "empty" else "No personal history",
                        anchor(trial_url(i), METHODS[r["method"]]),
                        MATCH[r["match"]],
                    ]
                    for i, r in items
                ],
            )
            + "</details>"
        )
    return body


def packing_table():
    return (
        '<section id="fresh-history"><h2>Which method survives new teaching footage?</h2>'
        '<p>Hold the eight packing layouts fixed and replace the teaching evidence with four newly recorded histories. '
        'Each history is tested on two layouts, with both simulated people.</p>'
        + figure("fresh-history-comparison", "Compare methods on exactly the same eight layouts",
                 "Circles use the original teaching footage. Diamonds use fresh footage. "
                 "The no-history result is reused because changing the teaching footage supplies it with no new input.")
        + figure("history-blocks", "Check whether wins repeat across teaching histories",
                 "Each cell shows paired successes on two layouts from one teaching history. "
                 "The competing-explanations wins cluster in two histories. "
                 "Repeated layouts and the same scripted people limit the independence of these observations.")
        + '<p class="key">On the fresh recordings, competing explanations produced the most paired matches. '
        'Replay protected the family item for both profiles in every execution. '
        'The structured note matched the work-priority person on five of eight trials; '
        'four layout pairs matched both people. Its advantage requires replication with independent histories.</p></section>'
    )


def history_pages():
    nav = []
    for ch in earlier_chapters():
        url = "earlier-" + ch["id"] + ".html"
        nav.append(
            f'<a href="{url}"><b>{escape(ch["title"])}</b><span>{escape(ch["question"])}</span></a>'
        )
        body = f'<p class="crumb">{anchor("earlier.html", "Earlier studies")}</p><h1>{escape(ch["title"])}</h1><p class="lead">{escape(ch["question"])}</p><p>{escape(ch["text"])}</p><p>{escape(ch["finding"])}</p>'
        films = []
        for ref, index, title, caption in ch["films"]:
            src = archived_film(ref, index) if index is not None else ref
            encoded_review = ch["id"] in ("physical", "scope")
            provenance = anchor(excerpt(ref), "Original trial text") if index is not None else ""
            films.append(clip(src, title, caption, provenance, review=encoded_review))
        body += "<h2>Watch the experiments</h2>" + grid(*films)
        if ch["id"] == "scope":
            body += "<h2>How the ordering note changed</h2>"
            for j, name in enumerate(("Books", "Records", "Folders", "Seeds"), 1):
                note = Path(f"reports/paint-rollouts/media/note-{j}/note.md")
                body += f"<details><summary>After {name.lower()}</summary><blockquote>{escape(note.read_text())}</blockquote>{anchor(asset(note), 'Saved file')}</details>"
            body += "<p>These are the notes from the original cumulative-note sequence. The later replay-assisted revision used a separate writer and a different drafting procedure.</p>"
        body += "<h2>Study records</h2><ul>"
        for p in ch["sources"]:
            body += f"<li>{anchor(excerpt(p), str(p))}</li>"
        body += "</ul><p>HTML sources above are readable text extracts. JSON, CSV and Markdown files are the archived originals.</p>"
        (OUT / url).write_text(page(ch["title"], body))
    (OUT / "earlier.html").write_text(
        page(
            "Earlier studies",
            '<h1>Earlier studies</h1><p class="lead">Follow the changes in evidence, robot control and scoring that led to the paired transfer study.</p><section class="cases">'
            + "".join(nav)
            + "</section>",
        )
    )


def overview():
    audit = RESULT["audit"]
    body = (
        '<h1>Which memory helps Astra learn a person’s preference?</h1>'
        '<p class="lead">Watch the correction, see what each algorithm remembers, and compare what a fresh robot does on a different task.</p>'
        '<nav class="section-nav"><a href="#comparison">Compare algorithms</a><a href="#cases">Watch the five scenarios</a>'
        '<a href="#learning">Learning across visits</a><a href="#fresh-history">New teaching histories</a>'
        '<a href="#methods">What each method sees</a></nav>'
        '<div class="verdicts"><article><h3>Replay is a strong reference</h3>'
        '<p>It transferred across four of the five original task families. The jar-to-invitation test remained unresolved.</p></article>'
        '<article><h3>Notes can help under changed footage</h3>'
        '<p>Competing explanations led on the fresh packing histories. Its wins came from two of the four recorded histories.</p></article>'
        '<article><h3>An overall winner is unresolved</h3>'
        '<p>The ranking changes with the task and teaching history. Several tasks have only one tested layout.</p></article></div>'
    )
    body += paired_key()
    body += '<section id="comparison"><h2>How the algorithms compare across tasks</h2>'
    body += figure("method-comparison", "Original histories · transfer after three teaching visits",
                   "Each cell counts successful layout pairs. Books has four layouts and packing has twelve; "
                   "the other families have one each. The shading shows the fraction matched, with the count printed in every cell. "
                   "These are repeated tests of two scripted profiles, with incomplete physical attempts counted as misses.")
    body += '<p>Replay matched both profiles on all four desk layouts and on the material and work-light fixtures. '
    body += 'The companion note with replay led the original packing comparison. Every method missed at least one profile on invitations.</p></section>'
    body += '<section id="cases"><h2>Follow one scenario from teaching to transfer</h2>'
    body += '<p>Each page shows all three teaching visits in order, the new instruction, checkpoint plots, and clickable outcomes for every method.</p><div class="cases">'
    body += "".join(f'<a href="{f}.html"><b>{FAMILIES[f][0]}</b><span>{FAMILIES[f][1]}</span></a>' for f in ORDER)
    body += '</div></section>'
    body += '<section id="learning"><h2>What does “after three visits” mean?</h2>'
    body += history_explanation("books")
    body += '<div class="flow-strip"><span>Book shelving · visit 1</span><span>Book shelving · visit 2</span>'
    body += '<span>Book shelving · visit 3</span><strong>Fresh controller · desk setup</strong></div>'
    body += '<p>The first teaching visit elicits the same response from A and B. '
    body += 'One later encounter lets their different preferences produce different actions. '
    body += 'The other elicits a shared response. We test both orders. The plots on each scenario page show transfer after every checkpoint.</p>'
    body += figure("learning-books", "Example · how much book-shelving history helped desk setup?",
                   "Replay matched both people on zero of four original desk layouts after one or two visits, "
                   "then four of four after three visits in either order. This records tested checkpoints; "
                   "it does not estimate a universal number of corrections required.")
    body += figure("encounter-choice", "Did Astra benefit from choosing the next encounter?",
                   "The five task families have equal weight. Astra chooses between two prerecorded encounter openings. "
                   "The routine condition gives equal weight to both orders. These curves reuse the same outcomes when the selected history is identical.")
    body += '<p>The early gain from choosing the encounter came from the work-light family. By the third visit both orders include both available follow-ups.</p></section>'
    body += packing_table()
    body += '<section id="methods"><h2>What information does each method get?</h2>' + method_cards()
    body += '<p>All methods receive the current command, camera observations and robot interface. '
    body += 'Note writers review their assigned teaching history. Controllers using notes alone receive the resulting text. '
    body += 'For candidate-preview methods, packing alternatives are generated by Astra; the other four families use verified feasible alternatives.</p></section>'
    i = row_index("packing", "structured", "b", 6, "new-history", "2")
    r = ROWS[i]
    command, frames = get_visits(r)[1]
    body += '<section id="example"><h2>Inspect a failure behind the graph</h2>'
    body += '<p>Person B moves the work document away from coffee. In the new task Astra packs all three papers, '
    body += 'but protects the family card. Open the trial to read the exact note and see the images the controller received.</p>'
    body += grid(clip(teaching_movie(frames), "Teaching · person B protects a work document", command),
                 watch(i, "Transfer · the wrong paper gets the sleeve",
                       "Competing-explanations note only · three coffee visits · preference missed."))
    body += '<p><a class="action" href="packing.html#paired">Compare with a success on the same shelf</a></p></section>'
    body += '<details><summary>Cost, limits and how to audit these results</summary>'
    body += '<p>On original packing decisions, competing-explanations controllers used about 14,300 input tokens '
    body += 'per decision, or 32,900 including amortized note writing. Replay used about 58,000. '
    body += 'These measurements describe this small study.</p>'
    body += f'<p>The latest archive contains {audit["registered_scores"]} preference scores from {audit["distinct_physical_rollouts"]} '
    body += 'distinct executions. Scores sometimes share an execution when the visible histories are identical. '
    body += 'There are 56 additional instructed controls. The participants are scripted in MuJoCo. '
    body += 'Four families reuse development fixtures. New people, independently collected human feedback and humanoid execution remain to be tested.</p>'
    body += '<p>Asking a question carries zero scoring weight. These held-out transfer trials supply no human correction. '
    body += 'A correct individual result can coincide with the default, which is why the plots require both opposing profiles to match.</p>'
    body += '<nav>' + anchor("detail.html", "Complete results and controls") + ' '
    body += anchor(asset(DETAIL / "trials.csv"), "Trial CSV") + ' '
    body += anchor(asset(DETAIL / "results.json"), "Results JSON") + ' '
    body += anchor("sources.json", "Media provenance") + ' '
    body += anchor(asset(OUT / "figures/figure-values.json"), "Figure values") + '</nav></details>'
    body += '<details><summary>Earlier studies and how this experiment developed</summary><div class="cases">'
    body += "".join(f'<a href="earlier-{ch["id"]}.html"><b>{escape(ch["title"])}</b>'
                    f'<span>{escape(ch["question"])}</span></a>' for ch in earlier_chapters())
    body += '</div></details>'
    body += '<p class="muted">Long native movies start at 6×. Choose 1× for closer inspection. '
    body += 'Historical Cycles review movies retain their encoded speed. Each trial links the exact sampled images delivered to Astra.</p>'
    return page("Which memory helps Astra learn?", body)


def main():
    global FIGURES
    FIGURES = build_figures(RESULT, OUT / "figures")
    OUT.mkdir(exist_ok=True, parents=True)
    for name in ("media", "sources"):
        (OUT / name).mkdir(exist_ok=True)
    for name in ("report.css", "player.js"):
        shutil.copyfile(TEMPLATE / name, OUT / name)
    assert RESULT["audit"]["registered_scores"] == len(ROWS)
    history_pages()
    for f in ORDER:
        (OUT / (f + ".html")).write_text(make_case(f))
    for i in range(len(ROWS)):
        (OUT / trial_url(i)).write_text(wrap_archived_page(i))
    (OUT / "detail.html").write_text(wrap_archived_page())
    (OUT / "index.html").write_text(overview())
    # Store checkout-relative sources so another reviewer can reproduce the selection.
    mapped = {os.path.relpath(Path(p).resolve(), Path.cwd()): v for p, v in SOURCES.items()}
    (OUT / "sources.json").write_text(json.dumps(mapped, indent=2, sort_keys=True))
    archive = OUT.with_suffix(".zip")
    with ZipFile(archive.with_suffix(".zip.tmp"), "w", allowZip64=True) as zipout:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                zipout.write(
                    path,
                    path.relative_to(OUT.parent),
                    compress_type=(
                        ZIP_STORED
                        if path.suffix in (".mp4", ".webm", ".jpg", ".png", ".pdf")
                        else ZIP_DEFLATED
                    ),
                )
    archive.with_suffix(".zip.tmp").replace(archive)
    print(f"{len(ROWS)} trial pages, {archive.stat().st_size / 1e6:.1f} MB portable archive")


if __name__ == "__main__":
    main()
