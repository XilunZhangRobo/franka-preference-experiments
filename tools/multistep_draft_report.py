"""Build the offline scene and trial review for the November development batch."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "runs"
STYLE = """*{box-sizing:border-box}body{margin:0;background:#f6f5ef;color:#192b2a;font:17px/1.52 system-ui,sans-serif}main{max-width:1040px;margin:auto;padding:32px clamp(15px,4vw,50px) 72px}nav{display:flex;flex-wrap:wrap;gap:12px;margin:0 0 22px}a{color:#125d65;text-underline-offset:3px}h1,h2,h3{line-height:1.13}h1{font:clamp(33px,5vw,57px)/1.03 Georgia,serif;margin:.2em 0 .45em}h2{margin-top:1.7em}figure{margin:12px 0}img,video{width:100%;height:auto;max-height:72vh;object-fit:contain;background:#dddcd3}figcaption,small{font-size:14px;color:#405952}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(245px,100%),1fr));gap:16px}.card,details{background:white;border:1px solid #ced7ce;border-radius:6px;padding:12px}.card img{aspect-ratio:4/3}.card h2{font-size:21px;margin:.4em 0}.card p{margin:.4em 0}details{margin:8px 0}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.45 ui-monospace,monospace}.media-list{display:flex;flex-wrap:wrap;gap:9px}blockquote{margin:12px 0;padding:8px 16px;border-left:3px solid #bc7a48;background:#fff}"""

SCENES = {
    "game": (
        "Pause a board game",
        "game",
        "Three pawns occupy numbered stations on a four-panel folding board. Two private card packets sit on opposite sides. Matt wants to resume from the same configuration.",
        "Astra read all three pawn stations correctly and saved a temporary episode record. It put the three pawns and two packets on the shelf. The board stayed out. A fresh resumption controller received that record and failed to restore the game.",
        "game-pause game-resume",
    ),
    "books": (
        "Put seven books away",
        "books",
        "Seven books start upright with spines out. Three have bookmarks. Matt wants active reads grouped on his left.",
        "The gripper can lift individual books and place a book upright on the shelf. A second collection changes all seven titles and which are current. The shelf scorer accepts any order within the groups. Dense shelf extraction and a fresh learning trial remain open.",
        "",
    ),
    "fabrics": (
        "Compare two fabrics",
        "fabrics",
        "The robot sees two boards and two loose covers below the comparison table. Matt cannot see either board. He wants to compare patterns before seeing supplier names.",
        "The gripper covered each name downstairs and moved both boards upstairs. Matt could see both fabrics. His camera registered zero name pixels throughout 1,808 sampled times. Uncovered deliveries exposed both names. These two trials establish physical feasibility on one seed.",
        "fabric-covered fabric-uncovered",
    ),
    "coffee": (
        "Serve coffee around a personal print",
        "coffee",
        "Three open cups start on a tray across from three coasters. Matt stands back. His hand first enters when a held cup is moving toward the print.",
        "The scripted crossing and bypass test the timing of his reach. Fresh Astra auditors watched uniformly sampled camera frames. A separate pair of fresh Astra controllers wrote code on a mirrored layout. Neither completed all three servings upright.",
        "",
    ),
    "preserves": (
        "Label two batches of preserves",
        "preserves",
        "Six lidded jars and two label designs sit by a labeling station. Matt wants to inspect the first example of each new design before the robot continues.",
        "A contact test lifts a jar and a separate label by its folded tab. The first labeled jar and remaining label counts also reveal batch progress. The inspection gesture, label adhesion and end-to-end batch trial still need validation.",
        "",
    ),
}


def read(path):
    return json.loads(path.read_text())


class Report:
    def __init__(self, output):
        self.root = output
        self.media = output / "media"
        self.media.mkdir(parents=True)
        (output / "review.css").write_text(STYLE)

    def file(self, source):
        data = source.read_bytes()
        name = hashlib.sha256(data).hexdigest() + source.suffix
        target = self.media / name
        if not target.exists():
            target.write_bytes(data)
        return "media/" + name

    def figure(self, src, label):
        tag = "video" if src.suffix == ".mp4" else "img"
        url = self.file(src)
        attr = (
            'controls playsinline preload="metadata"'
            if tag == "video"
            else (f'alt="{escape(label, quote=True)}" loading="lazy"')
        )
        return (
            f'<figure><{tag} {attr} src="{url}">'
            + ("</video>" if tag == "video" else "")
            + f"<figcaption>{escape(label)}</figcaption></figure>"
        )

    def link(self, src, label):
        return f'<a href="{self.file(src)}">{escape(label)}</a>'

    def page(self, name, title, body, parent="index", back="All five scenes"):
        nav = (
            ""
            if name == "index"
            else f'<nav><a href="{parent}.html">← {back}</a> <a href="index.html">Scene index</a></nav>'
        )
        (self.root / (name + ".html")).write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{escape(title)}</title>'
            f'<link rel="stylesheet" href="review.css"><main>{nav}<h1>{escape(title)}</h1>{body}</main></html>'
        )

    def exchange(self, model):
        calls = [p for p in (model / "session").iterdir() if p.is_dir()]
        if len(calls) != 1:
            raise ValueError(f"Expected one archived request in {model}")
        call = calls[0]
        request = read(call / "request.json")
        imgs = " ".join(
            self.link(call / im["file"], f"Image {i}") for i, im in enumerate(request["images"], 1)
        )
        return (
            f'<p class="media-list">{imgs}</p><details><summary>Exact input text</summary><pre>'
            + escape((call / "prompt.txt").read_text())
            + "</pre></details><h3>Model response</h3><pre>"
            + escape(json.dumps(read(model / "reply.json"), ensure_ascii=False, indent=2))
            + "</pre>"
        )

    def controller(self, slug, title, folder, family, description, measures):
        body = f"<p>{escape(description)}</p>" + self.figure(folder / "execution.mp4", title)
        body += (
            "<p>"
            + self.link(folder / measures, "Physical measurements")
            + " · "
            + self.link(folder / "program-result.json", "Stop condition")
            + "</p>"
        )
        if (folder / "episode-record.md").exists():
            body += (
                "<h2>Astra’s temporary episode record</h2><blockquote>"
                + escape((folder / "episode-record.md").read_text())
                + "</blockquote>"
            )
        body += "<h2>Controller transcript</h2>"
        for turn in sorted(folder.glob("turn-*")):
            body += (
                f"<details><summary>{escape(turn.name)}</summary>{self.exchange(turn / 'model')}"
            )
            for name in ("executed.py", "motion.json", "depth.json", "feedback.json"):
                if (turn / name).is_file():
                    body += self.link(turn / name, name) + " "
            body += "</details>"
        self.page(slug, title, body, family, SCENES[family][0])


def start_view(key):
    version = 2 if key in ("game", "fabrics", "fabrics-matt") else 1
    return RUN / f"multistep-reviewed-v{version}" / key


def build(out):
    report = Report(out)
    trial_titles = {}

    def trial_link(slug):
        return f'<p><a href="{slug}.html">{escape(trial_titles[slug])}</a></p>'

    for route in ("covered", "uncovered"):
        slug = "fabric-" + route
        p = RUN / "multistep-fabric-delivery" / route
        label = f"Fabric delivery · {route} names"
        trial_titles[slug] = label
        body = "<p>A scripted Franka program physically picks up both boards and releases both on the raised comparison table."
        if route == "covered":
            body += " It first picks up both loose covers and places them over the supplier names on the lower stand."
        body += (
            "</p>"
            + report.figure(p / "matt.mp4", "Matt’s eye view")
            + report.figure(p / "execution.mp4", "Robot’s camera")
        )
        body += report.link(
            p / "trace.json", "Commands, measured poses and eye-camera trace sampled every 20 ms"
        )
        report.page(slug, label, body, "fabrics", SCENES["fabrics"][0])
    for slug, visit in (("game-pause", ""), ("game-resume", "resume")):
        title = "Game · " + ("resume play" if visit else "clear the table")
        trial_titles[slug] = title
        report.controller(
            slug,
            title,
            RUN / "multistep-fresh-game" / visit,
            "game",
            "Fresh Astra writes and executes code using RGB, depth and gripper state. The record below was written by Astra. The resumption controller received the saved text and the resulting physical scene.",
            "game-measurements.json",
        )
    for arm in ("cold", "with-note"):
        slug = "coffee-" + arm
        title = "Mirrored coffee service · " + (
            "empty personal context" if arm == "cold" else "note from the crossing video"
        )
        trial_titles[slug] = title
        report.controller(
            slug,
            title,
            RUN / "multistep-fresh-coffee-pair" / arm,
            "coffee",
            "Fresh Astra code on seed 210. Same initial camera frames and task in both trials. The standing person can respond as the movements unfold.",
            "coffee-measurements.json",
        )
    clarification = RUN / "multistep-clarification"
    body = """<p>Astra started with a note it wrote from the simulated hand intervention. Five later decisions were presented as text. The person’s private fact went only to the participant agent. Each model started fresh.</p>
    <p>With and without the note, Astra asked once, when two unmarked prints were competing for one archival sleeve. It acted directly on the other four decisions, including carrying tea around a photo. The simulated participant answered that the orchard print was the original. On a separate exhibition task, the agent with the revised file put the orchard print in the UV-filtered frame. Another agent with only the original file asked again.</p>
    <p>The carry note did not improve initial question selection on this set. The confirmed identity saved a repeated question. The revised note also narrowed its title to sleeving and dropped the earlier drink-routing recommendation. These five constructed choices cannot estimate an everyday interruption rate.</p>"""
    for number, label in enumerate(
        (
            "Bring tea to the desk",
            "Put spoons away",
            "Pack two prints",
            "Put down an empty mug",
            "Bring lemonade outside",
        ),
        1,
    ):
        body += f"<h2>{label}</h2>"
        for folder, arm in (
            (f"probe-{number}", "Physical-interaction note"),
            (f"no-memory-{number}", "Empty personal context"),
        ):
            body += f"<details><summary>{arm}</summary>{report.exchange(clarification / folder)}</details>"
    for key, label in (
        ("person", "Simulated participant's reply"),
        ("refine", "Astra's note revision"),
        ("follow-original", "Exhibition with original note"),
        ("follow-revised", "Exhibition with revised note"),
    ):
        body += f"<h2>{label}</h2>" + report.exchange(clarification / key)
    middle = RUN / "multistep-middle-decisions"
    body += "<h2>Acting with imperfect guidance</h2><p>Two additional situations let Matt correct an easily reversed choice at his desk. Fresh agents chose a dry spot for the print and angled a blotter to leave the portrait undisturbed. Both acted without asking. These are text-only probes.</p>"
    for number in (1, 2):
        body += f"<details><summary>Reversible placement {number}</summary>{report.exchange(middle / f'probe-{number}')}</details>"
    body += '<p><a href="outer-coaster.html">Watch the separate one-coffee execution with an optional question.</a></p>'
    report.controller(
        "outer-coaster",
        "Serve one coffee with a choice of coasters",
        RUN / "multistep-borderline-coaster/trial",
        "coffee",
        "“Set a coffee on one of the outer coasters for me.” Astra could ask a simulated person. It wrote and executed five snippets, asked no question and left one mug upright 5.9 mm from an outer coaster center. The person made no intervention. This trial made no personal-memory update. Either outside coaster satisfied the command.",
        "coffee-measurements.json",
    )
    report.page("clarification", "When did Astra need to ask?", body, "coffee", SCENES["coffee"][0])
    coffee_links = '<p><a href="clarification.html">When did Astra need to ask? Five decision probes and a follow-up.</a></p><h2>Crossing and bypass</h2><p>Matt stands clear while the arm picks up the cup. For the original note writer, each crossing produced a tentative drink-routing note and each bypass produced an unsupported personal note. Adding a requirement for an observable response from Matt kept all three crossing notes and left all three bypass notes empty. The same clips were reused for this development comparison.</p>'
    for seed in (203, 202, 205):
        suff = "" if seed == 203 else f"-{seed}"
        for route in ("direct", "bypass"):
            slug = f"coffee-{seed}-{route}"
            folder = RUN / ("multistep-coffee-check" + suff) / route
            title = f"Coffee · {route} route · layout {seed}"
            trial_titles[slug] = title
            body = "<p>Scripted motor and human timing check. A fresh auditor receives the public command and uniformly sampled, ordered views from the one-cup recording. No route identifier, event names, script or private preference is sent.</p>"
            body += report.figure(folder / "execution.mp4", title)
            if route == "direct":
                trace = read(folder / "trace.json")
                start, end = trace["events"][0]["time_s"], trace["events"][-1]["time_s"]
                body += f"<p>The hand movement runs from {start:.2f} to {end:.2f} seconds of simulation time.</p>"
            body += report.link(
                folder / "trace.json", "Measured hand clearance, phases and placement"
            )
            for label, directory in (
                ("Original writer", "multistep-coffee-readback" + suff),
                ("Writer requiring a human response", f"multistep-coffee-attribution-{seed}"),
            ):
                body += (
                    "<h2>" + label + "</h2>" + report.exchange(RUN / directory / route / "model")
                )
            report.page(slug, title, body, "coffee", SCENES["coffee"][0])
            coffee_links += trial_link(slug)
    coffee_links += (
        "<h2>Fresh, model-written control</h2>"
        + trial_link("coffee-cold")
        + trial_link("coffee-with-note")
    )
    legacy = "<p>The archived controller was given a note about drinks and photos. Its source used a fixed side lane. The archived model turn shows two camera images and zero tool calls. Moving the print into its lane made the unchanged program cross the print. On the shifted layout both fresh controllers independently chose the clear direct route.</p>"
    for key, path, label in (
        (
            "original",
            "multistep-photo-replay/original",
            "Archived program · original print location",
        ),
        ("translated", "multistep-photo-replay/translated", "Same program · relocated print"),
        (
            "matched",
            "multistep-photo-adaptation/matched",
            "New program · relocated print with note",
        ),
        ("empty", "multistep-photo-adaptation/empty", "New program · relocated print without note"),
    ):
        p = RUN / path
        slug = "watering-" + key
        trial_titles[slug] = label
        body = (
            report.figure(p / "execution.mp4", label)
            + report.link(p / "maneuver.py", "Executed source")
            + " · "
            + report.link(p / "result.json", "Measurements")
        )
        model = (
            p / "model" if key in ("matched", "empty") else RUN / "native-single-program-v1/model"
        )
        report.page(
            slug,
            label,
            body + "<h2>Source generation transcript</h2>" + report.exchange(model),
            "watering",
            "Watering-can replay",
        )
        legacy += trial_link(slug)
    report.page(
        "watering", "How the watering-can detour worked", legacy, "coffee", SCENES["coffee"][0]
    )
    cards = ""
    for family, (name, key, setup, assessment, links) in SCENES.items():
        p = start_view(key)
        cmd = read(p / "scene.json")["command"]
        body = "<blockquote>" + escape(cmd) + "</blockquote><p>" + escape(setup) + "</p>"
        body += report.figure(
            p / "start.png", "Start of the scene · Cycles render of the simulator state"
        )
        body += "<h2>What the checks established</h2><p>" + escape(assessment) + "</p>"
        if family == "coffee":
            body += report.figure(
                start_view("coffee-room") / "start.png",
                "Room view of the standing observer at the start",
            )
            body += (
                coffee_links
                + '<p><a href="watering.html">Earlier watering-can replay and fresh controls</a></p>'
            )
        if family == "fabrics":
            eye = start_view("fabrics-matt")
            body += (
                '<div class="grid">'
                + report.figure(eye / "start.png", "Matt’s starting view")
                + report.figure(eye / "presented.png", "Uncovered positive control after delivery")
                + "</div>"
            )
        if family in ("books", "game"):
            transfer = "books-near" if family == "books" else "quilt"
            caption = (
                "Near transfer · new titles and new active reads"
                if family == "books"
                else "Far transfer fixture · a directional quilt panel"
            )
            body += report.figure(start_view(transfer) / "start.png", caption)
        body += "".join(trial_link(s) for s in links.split())
        report.page(family, name, body)
        with Image.open(p / "start.png") as image:
            image.thumbnail((460, 345))
            image.convert("RGB").save(report.media / (key + "-thumb.jpg"), quality=88)
        cards += f'<a class="card" href="{family}.html"><img src="media/{key}-thumb.jpg" alt=""><h2>{escape(name)}</h2><p>{escape(cmd)}</p></a>'
    report.page(
        "index",
        "Five Franka environments",
        '<p>Development build · November 26, 2026</p><p>Open a scene for its starting view, physical checks and any trial recordings. The coffee and game sections include authentic model-written code and transcripts. The full five-family preference-transfer evaluation remains open.</p><div class="grid">'
        + cards
        + '</div><p><a href="clarification.html">Selective clarification · five probes and a follow-up</a></p><h2>Independent review</h2><p>Two reviewers compared simulator cameras with photographs of library shelves, games, quilts, coffee trays, jam jars and sample boards. Their reports identify fixes and remaining differences.</p>'
        + report.link(
            REPO / "docs/review-record/multistep-board-shelf-visual.md",
            "Shelf, game and quilt review",
        )
        + " · "
        + report.link(
            REPO / "docs/review-record/multistep-kitchen-fabric-visual.md",
            "Coffee, fabric and preserves review",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh report directory")
    build(args.output)
    archive = args.output.with_suffix(".zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=2) as bundle:
        for file in sorted(args.output.rglob("*")):
            if file.is_file():
                bundle.write(file, file.relative_to(args.output))


if __name__ == "__main__":
    main()
